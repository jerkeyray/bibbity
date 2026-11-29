"""M2 prove-it: how much accuracy each precision choice costs.

    uv run --project tools python tools/precision_study.py models/Qwen3.5-0.8B          # all parts
    uv run --project tools python tools/precision_study.py models/Qwen3.5-0.8B --part ops

Part bf16  HF in bf16 vs the fp32 golden dumps: how far the last logits move, and where greedy
           decoding first diverges. Calibrates what to expect from M10 (bf16 weights).
Part ops   Our NumPy reference in float64 is the "true" answer. Run it fully in float32, then
           float64 with just one op group in float32: which ops cost the most accuracy.
Part rope  float64 vs float32 RoPE angles (how HF computes them) against the HF golden logits:
           does the angle precision matter at the positions we test?
Part state The DeltaNet state stored in bf16 instead of fp32 (half the per-token state traffic):
           how far do the logits drift, and does the error grow with position? (M4 prove-it)

Prints markdown tables, ready for temp_docs/logs.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import reference as ref

PROMPT_NAMES = ["short_chat", "code", "long_context"]


def tokens(name: str) -> np.ndarray:
    return np.load(ref.GOLDEN / name / "tokens.npy").astype(np.int64)


def golden_logits(name: str) -> np.ndarray:
    return np.load(ref.GOLDEN / name / "logits.npy")[-1].astype(np.float64)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """KL(p || q) of the next-token distributions, in nats."""
    lp, lq = log_softmax(p_logits), log_softmax(q_logits)
    return float((np.exp(lp) * (lp - lq)).sum())


def until_eos(seq: list[int]) -> list[int]:
    return seq[: seq.index(ref.EOS) + 1] if ref.EOS in seq else seq


# ---------------------------------------------------------------------------

def part_bf16(model_dir: Path, n_greedy: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText

    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager")
    model.eval()

    print("\n### bf16 vs fp32 (HF, last-position logits; greedy vs golden fp32 greedy)\n")
    print("| prompt | tokens | max abs logit diff | rel | KL(fp32‖bf16) nats | top-1 same | greedy: first divergence |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name in PROMPT_NAMES:
        ids = tokens(name)
        x = torch.tensor([ids.tolist()], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids=x, use_cache=False).logits[0, -1].float().numpy().astype(np.float64)
            gen = model.generate(input_ids=x, max_new_tokens=n_greedy, do_sample=False, pad_token_id=248044)
        g32 = golden_logits(name)
        diff = float(np.abs(logits - g32).max())
        ours = until_eos(gen[0, len(ids):].tolist())
        theirs = until_eos(np.load(ref.GOLDEN / name / "greedy.npy").tolist())
        n = min(len(ours), len(theirs))
        first = next((i for i in range(n) if ours[i] != theirs[i]), None)
        div = f"token {first}" if first is not None else (f"none in {n}" if len(ours) == len(theirs) else f"none in {n} (lengths differ)")
        print(f"| {name} | {len(ids)} | {diff:.3f} | {diff / np.abs(g32).max():.2e} | {kl(g32, logits):.2e} | "
              f"{'yes' if np.argmax(logits) == np.argmax(g32) else 'NO'} | {div} |")


def part_ops(model_dir: Path, names: list[str]) -> None:
    cfg = ref.Config.load(model_dir)
    w = ref.Weights(model_dir)
    print("\n### float32 error by op group (vs our own float64 reference; last-position logits)\n")
    configs = [("all float32", ref.Precision.uniform(np.float32))]
    for g in ref.GROUPS:
        p = ref.Precision.uniform(np.float64)
        p.dtypes[g] = np.float32
        configs.append((f"only {g} in float32", p))

    header = "| run | " + " | ".join(f"{n} max abs err" for n in names) + " |"
    print(header)
    print("| --- |" + " --- |" * len(names))
    truth = {n: ref.forward(w, cfg, tokens(n), ref.Precision.uniform(np.float64), keep=False)[0] for n in names}
    for label, p in configs:
        errs = []
        for n in names:
            logits, _ = ref.forward(w, cfg, tokens(n), p, keep=False)
            errs.append(float(np.abs(logits.astype(np.float64) - truth[n]).max()))
        print(f"| {label} | " + " | ".join(f"{e:.2e}" for e in errs) + " |")
    print("\n(max |logit| is about 20, so 1e-4 here is about 5e-6 relative)")


def part_rope(model_dir: Path) -> None:
    cfg = ref.Config.load(model_dir)
    w = ref.Weights(model_dir)
    print("\n### RoPE angle precision (our float32 reference vs HF golden logits)\n")
    print("| prompt | tokens | float64 angles: max abs err | float32 angles (HF's way): max abs err |")
    print("| --- | --- | --- | --- |")
    for name in PROMPT_NAMES:
        ids, g = tokens(name), golden_logits(name)
        row = []
        for like_hf in (False, True):
            p = ref.Precision.uniform(np.float32)
            p.rope_like_hf = like_hf
            logits, _ = ref.forward(w, cfg, ids, p, keep=False)
            row.append(float(np.abs(logits.astype(np.float64) - g).max()))
        print(f"| {name} | {len(ids)} | {row[0]:.2e} | {row[1]:.2e} |")


def part_state(model_dir: Path, names: list[str]) -> None:
    cfg = ref.Config.load(model_dir)
    w = ref.Weights(model_dir)
    print("\n### DeltaNet state in bf16 vs fp32 (both runs float32 otherwise)\n")
    print("| prompt | tokens | last-logit max abs diff | KL(fp32‖bf16) nats | top-1 same | final_norm max err by position (8 buckets) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name in names:
        ids = tokens(name)
        runs = []
        for bf16 in (False, True):
            p = ref.Precision.uniform(np.float32)
            p.state_bf16 = bf16
            logits, saved = ref.forward(w, cfg, ids, p)
            runs.append((logits.astype(np.float64), saved["final_norm"].astype(np.float64)))
        (l32, h32), (l16, h16) = runs
        T = len(ids)
        per_pos = np.abs(h16 - h32).max(-1)
        buckets = " ".join(f"{per_pos[b * T // 8:(b + 1) * T // 8].max():.1e}" for b in range(8))
        print(f"| {name} | {T} | {np.abs(l16 - l32).max():.3f} | {kl(l32, l16):.2e} | "
              f"{'yes' if np.argmax(l16) == np.argmax(l32) else 'NO'} | {buckets} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--part", choices=["bf16", "ops", "rope", "state", "all"], default="all")
    ap.add_argument("--greedy", type=int, default=32)
    ap.add_argument("--ops-prompts", nargs="+", default=PROMPT_NAMES)
    args = ap.parse_args()
    if args.part in ("bf16", "all"):
        part_bf16(args.model_dir, args.greedy)
    if args.part in ("ops", "all"):
        part_ops(args.model_dir, args.ops_prompts)
    if args.part in ("rope", "all"):
        part_rope(args.model_dir)
    if args.part in ("state", "all"):
        part_state(args.model_dir, ["short_chat", "long_context", "long_4k"])


if __name__ == "__main__":
    main()
