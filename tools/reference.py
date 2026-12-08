"""Qwen3.5-0.8B text model in plain NumPy: the reference the C++ engine is checked against.

No torch, no transformers: the weights are read straight from the safetensors file and every
op is written out. DeltaNet runs in its recurrent form, token by token, which is what the
engine will do (HF runs the mathematically equal chunked form for prompts).

    uv run --project tools python tools/reference.py models/Qwen3.5-0.8B --prompt short_chat
    uv run --project tools python tools/reference.py models/Qwen3.5-0.8B --prompt code --greedy 8
    uv run --project tools python tools/reference.py models/Qwen3.5-0.8B --all --dtype float64

--check (on by default) compares every intermediate with golden/<prompt>/ from golden_dump.py.

Precision: every op belongs to a group (matmul, norm, attention, deltanet, rope, conv, act).
`Precision` maps each group to a dtype, so one run can be float64 except one group in
float32: that's how precision_study.py measures which ops cost the most accuracy.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "golden"
PROMPTS = ROOT / "tools" / "prompts"
EOS = 248046  # <|im_end|>

GROUPS = ("matmul", "norm", "attention", "deltanet", "rope", "conv", "act")


# ---------------------------------------------------------------------------
# Weights: safetensors read by hand
# ---------------------------------------------------------------------------

class Weights:
    """A safetensors file is: 8-byte little-endian header length, a JSON header mapping each
    tensor name to {dtype, shape, data_offsets}, then the raw bytes. The C++ loader reads
    it the same way. The file is memory-mapped, so nothing is read until it's used."""

    def __init__(self, model_dir: Path):
        files = sorted(model_dir.glob("*.safetensors"))
        if len(files) != 1:
            raise SystemExit(f"expected one .safetensors file in {model_dir}, found {len(files)}")
        path = files[0]
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.data_start = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name: str, dtype=np.float32) -> np.ndarray:
        info = self.header[name]
        begin, end = info["data_offsets"]
        raw = self.mm[self.data_start + begin : self.data_start + end]
        if info["dtype"] == "BF16":
            # bf16 is the top 16 bits of a float32. Shift into place and reinterpret: exact.
            bits = raw.view(np.uint16).astype(np.uint32) << 16
            arr = bits.view(np.float32)
        elif info["dtype"] == "F32":
            arr = raw.view(np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {info['dtype']}")
        return arr.reshape(info["shape"]).astype(dtype)


# ---------------------------------------------------------------------------
# Config and precision
# ---------------------------------------------------------------------------

@dataclass
class Config:
    layers: int
    hidden: int
    eps: float
    layer_types: list[str]
    # attention
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    # DeltaNet
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int

    @staticmethod
    def load(model_dir: Path) -> "Config":
        c = json.loads((model_dir / "config.json").read_text())
        t = c.get("text_config", c)
        rp = t["rope_parameters"]
        return Config(
            layers=t["num_hidden_layers"], hidden=t["hidden_size"], eps=t["rms_norm_eps"],
            layer_types=list(t["layer_types"]),
            n_heads=t["num_attention_heads"], n_kv_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"], rotary_dim=int(t["head_dim"] * rp.get("partial_rotary_factor", 1.0)),
            rope_theta=float(rp["rope_theta"]),
            lin_k_heads=t["linear_num_key_heads"], lin_v_heads=t["linear_num_value_heads"],
            lin_k_dim=t["linear_key_head_dim"], lin_v_dim=t["linear_value_head_dim"],
            conv_kernel=t["linear_conv_kernel_dim"],
        )


@dataclass
class Precision:
    """dtype per op group. Each op casts its inputs to its group's dtype and computes there."""
    dtypes: dict[str, type] = field(default_factory=lambda: {g: np.float32 for g in GROUPS})
    rope_like_hf: bool = False  # True: compute RoPE angles in float32 like HF, else in float64
    state_bf16: bool = False    # True: round the DeltaNet state to bf16 after every update

    @staticmethod
    def uniform(dtype) -> "Precision":
        return Precision({g: dtype for g in GROUPS})

    def __getitem__(self, group: str):
        return self.dtypes[group]


# ---------------------------------------------------------------------------
# Ops (the same formulas as src/ops, in NumPy)
# ---------------------------------------------------------------------------

def linear(x, w, p: Precision):
    """x [T, in] @ w.T, w is nn.Linear's [out, in]."""
    dt = p["matmul"]
    return x.astype(dt) @ w.astype(dt).T


def rmsnorm_1p(x, w, eps, p: Precision):
    """x / sqrt(mean(x^2) + eps) * (1 + w): zero-centered weights."""
    dt = p["norm"]
    x = x.astype(dt)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + dt(eps)) * (dt(1) + w.astype(dt))


def rmsnorm_gated(x, w, gate, eps, p: Precision):
    """w * rmsnorm(x) * silu(gate): DeltaNet output norm, plain w."""
    dt = p["norm"]
    x = x.astype(dt)
    normed = x / np.sqrt((x * x).mean(-1, keepdims=True) + dt(eps))
    return w.astype(dt) * normed * silu(gate.astype(dt), p)


def l2norm(x, eps, p: Precision):
    dt = p["norm"]
    x = x.astype(dt)
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + dt(eps))


def sigmoid(x, p: Precision):
    dt = p["act"]
    x = x.astype(dt)
    e = np.exp(-np.abs(x))  # exp of a value <= 0: never overflows
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e)).astype(dt)


def silu(x, p: Precision):
    x = x.astype(p["act"])
    return x * sigmoid(x, p)


def softplus(x, p: Precision):
    """log(1 + e^x) without overflow: max(x, 0) + log1p(e^-|x|)."""
    dt = p["act"]
    x = x.astype(dt)
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))


def rope(x, positions, rotary_dim, theta, p: Precision):
    """Rotate-half RoPE on the first rotary_dim dims of x [T, heads, head_dim]."""
    dt = p["rope"]
    half = rotary_dim // 2
    if p.rope_like_hf:
        # HF: inv_freq and angles in float32, then cos/sin of the float32 angle.
        inv_freq = (1.0 / (np.float32(theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)))).astype(np.float32)
        ang = positions.astype(np.float32)[:, None] * inv_freq[None, :]
        cos, sin = np.cos(ang).astype(dt), np.sin(ang).astype(dt)
    else:
        inv_freq = theta ** (-np.arange(half, dtype=np.float64) * 2.0 / rotary_dim)
        ang = positions.astype(np.float64)[:, None] * inv_freq[None, :]
        cos, sin = np.cos(ang).astype(dt), np.sin(ang).astype(dt)
    cos, sin = cos[:, None, :], sin[:, None, :]  # same angle for every head
    x = x.astype(dt).copy()
    x1, x2 = x[..., :half].copy(), x[..., half:rotary_dim].copy()
    x[..., :half] = x1 * cos - x2 * sin
    x[..., half:rotary_dim] = x2 * cos + x1 * sin
    return x


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 to the nearest bf16 (ties to even), returned as float32: what storing a
    tensor in bf16 and reading it back would give."""
    bits = x.astype(np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)


def conv1d_causal(x, w, p: Precision):
    """x [T, C], w [C, K]: out[t, c] = sum_k w[c, k] * x[t-(K-1)+k, c], zero-padded."""
    dt = p["conv"]
    x, w = x.astype(dt), w.astype(dt)
    T, K = x.shape[0], w.shape[1]
    xpad = np.concatenate([np.zeros((K - 1, x.shape[1]), dt), x], axis=0)
    out = np.zeros_like(x)
    for k in range(K):  # tap k looks back K-1-k steps
        out += xpad[k : k + T] * w[:, k]
    return out


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

def attention(x, W, pre, cfg: Config, positions, p: Precision):
    """Gated full attention. x [T, hidden] is the input_layernorm output."""
    T, H, KV, D = x.shape[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    qg = linear(x, W(pre + "q_proj.weight"), p).reshape(T, H, 2 * D)
    q, gate = qg[..., :D], qg[..., D:]  # per head: [q | gate], not a half/half split of 4096
    k = linear(x, W(pre + "k_proj.weight"), p).reshape(T, KV, D)
    v = linear(x, W(pre + "v_proj.weight"), p).reshape(T, KV, D)

    q = rmsnorm_1p(q, W(pre + "q_norm.weight"), cfg.eps, p)  # per head, over head_dim
    k = rmsnorm_1p(k, W(pre + "k_norm.weight"), cfg.eps, p)
    q = rope(q, positions, cfg.rotary_dim, cfg.rope_theta, p)
    k = rope(k, positions, cfg.rotary_dim, cfg.rope_theta, p)

    dt = p["attention"]
    group = H // KV  # query heads per KV head (4)
    q = q.astype(dt).transpose(1, 0, 2)                         # [H, T, D]
    k = np.repeat(k.astype(dt).transpose(1, 0, 2), group, 0)    # [H, T, D]: head i uses kv head i // 4
    v = np.repeat(v.astype(dt).transpose(1, 0, 2), group, 0)
    scores = (q @ k.transpose(0, 2, 1)) * dt(1.0 / np.sqrt(D))  # [H, T, T]
    future = np.triu(np.ones((T, T), dtype=bool), 1)            # token t can't see t' > t
    scores = np.where(future[None], -np.inf, scores)
    scores = scores - scores.max(-1, keepdims=True)             # max-subtracted softmax
    probs = np.exp(scores)
    probs = probs / probs.sum(-1, keepdims=True)
    o = (probs @ v).transpose(1, 0, 2).reshape(T, H * D)        # [T, 2048]

    o = o * sigmoid(gate.reshape(T, H * D), p)                  # output gate
    return linear(o, W(pre + "o_proj.weight"), p)


def deltanet(x, W, pre, cfg: Config, p: Precision):
    """Gated DeltaNet, recurrent form. x [T, hidden] is the input_layernorm output."""
    T = x.shape[0]
    HK, HV, DK, DV = cfg.lin_k_heads, cfg.lin_v_heads, cfg.lin_k_dim, cfg.lin_v_dim
    assert HK == HV, "Qwen3.5-0.8B has no grouped value heads"

    qkv = linear(x, W(pre + "in_proj_qkv.weight"), p)                         # [T, 6144]
    qkv = conv1d_causal(qkv, W(pre + "conv1d.weight")[:, 0, :], p)          # conv on joined q|k|v
    qkv = silu(qkv, p)
    q = qkv[:, : HK * DK].reshape(T, HK, DK)
    k = qkv[:, HK * DK : 2 * HK * DK].reshape(T, HK, DK)
    v = qkv[:, 2 * HK * DK :].reshape(T, HV, DV)
    z = linear(x, W(pre + "in_proj_z.weight"), p).reshape(T, HV, DV)        # output gate
    beta = sigmoid(linear(x, W(pre + "in_proj_b.weight"), p), p)            # [T, H] write strength
    a = linear(x, W(pre + "in_proj_a.weight"), p)
    # decay rate g < 0, so exp(g) in (0, 1): how much of the old state survives each step
    # A_log and dt_bias at the run's precision: loading them as float64 would silently
    # promote g (and the decay) to float64 even in a float32 run. HF computes this in fp32.
    act = p["act"]
    g = -np.exp(W(pre + "A_log", act)) * softplus(a.astype(act) + W(pre + "dt_bias", act), p)

    q = l2norm(q, 1e-6, p) / np.sqrt(DK)
    k = l2norm(k, 1e-6, p)

    dt = p["deltanet"]
    q, k, v, beta, decay = q.astype(dt), k.astype(dt), v.astype(dt), beta.astype(dt), np.exp(g).astype(dt)
    S = np.zeros((HV, DK, DV), dt)  # per head: a 128 x 128 memory, fixed size
    out = np.zeros((T, HV, DV), dt)
    for t in range(T):
        S = S * decay[t][:, None, None]                      # forget a little
        recall = np.einsum("hkv,hk->hv", S, k[t])            # what S currently returns for k_t
        delta = (v[t] - recall) * beta[t][:, None]           # correction toward v_t
        S = S + k[t][:, :, None] * delta[:, None, :]          # write: k_t ⊗ delta
        if p.state_bf16:
            S = round_bf16(S).astype(dt)                     # stored in bf16 between tokens
        out[t] = np.einsum("hkv,hk->hv", S, q[t])            # read with q_t

    o = rmsnorm_gated(out, W(pre + "norm.weight"), z, cfg.eps, p)          # per head over 128
    return linear(o.reshape(T, HV * DV), W(pre + "out_proj.weight"), p)


def mlp(x, W, pre, p: Precision):
    gate = linear(x, W(pre + "gate_proj.weight"), p)
    up = linear(x, W(pre + "up_proj.weight"), p)
    return linear(silu(gate, p) * up.astype(p["act"]), W(pre + "down_proj.weight"), p)


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------

def forward(weights: Weights, cfg: Config, ids: np.ndarray, p: Precision, keep: bool = True):
    """Returns (last-position logits [V], intermediates dict keyed like the golden dumps)."""
    W = lambda name, dtype=np.float32: weights.get("model.language_model." + name, dtype)
    acc = p["matmul"]  # the residual stream lives at matmul precision
    saved: dict[str, np.ndarray] = {}
    # Kept at the run's own precision (half the memory of float64: ~325 MB for the 634-token
    # prompt). Every op returns a new array, so nothing saved is modified later.
    save = (lambda k, a: saved.__setitem__(k, a)) if keep else (lambda k, a: None)

    table = W("embed_tokens.weight")
    h = table[ids].astype(acc)                                # [T, 1024]
    save("embed", h)
    positions = np.arange(len(ids), dtype=np.int64)
    for li in range(cfg.layers):
        pre = f"layers.{li}."
        tag = f"layer_{li:02d}"
        save(f"{tag}.in", h)
        x = rmsnorm_1p(h, W(pre + "input_layernorm.weight"), cfg.eps, p)
        save(f"{tag}.mixer_in", x)
        if cfg.layer_types[li] == "linear_attention":
            m = deltanet(x, W, pre + "linear_attn.", cfg, p)
        else:
            m = attention(x, W, pre + "self_attn.", cfg, positions, p)
        save(f"{tag}.mixer", m)
        h = h.astype(acc) + m.astype(acc)
        x = rmsnorm_1p(h, W(pre + "post_attention_layernorm.weight"), cfg.eps, p)
        save(f"{tag}.mlp_in", x)
        f = mlp(x, W, pre + "mlp.", p)
        save(f"{tag}.mlp", f)
        h = h.astype(acc) + f.astype(acc)
    save("final_in", h)  # the hidden before the final norm (one of the MTP block's candidates)
    hn = rmsnorm_1p(h, W("norm.weight"), cfg.eps, p)
    save("final_norm", hn)
    logits = linear(hn[-1:], table, p)[0]  # tied: the output layer is the embedding table
    save("logits", logits[None])
    return logits, saved


# ---------------------------------------------------------------------------
# MTP block: the checkpoint's multi-token-prediction head, used as a draft model
# ---------------------------------------------------------------------------

def mtp_input(weights: Weights, cfg: Config, hidden, next_ids, p: Precision,
              table=None, hidden_first: bool = False):
    """The MTP layer's input for each row: fc(concat(norm(embed(next token)), norm(hidden))).

    Row i pairs the main model's hidden state at position i with the token at i + 1; the
    block then predicts the token at i + 2. Embedding first is the trained order;
    hidden_first exists only to show what a wrong order does."""
    M = lambda name: weights.get("mtp." + name)
    if table is None:
        table = weights.get("model.language_model.embed_tokens.weight")
    e = rmsnorm_1p(table[next_ids], M("pre_fc_norm_embedding.weight"), cfg.eps, p)
    h = rmsnorm_1p(hidden, M("pre_fc_norm_hidden.weight"), cfg.eps, p)
    x = np.concatenate([h, e] if hidden_first else [e, h], axis=-1)
    return linear(x, M("fc.weight"), p)


def mtp_layer(weights: Weights, cfg: Config, x, positions, p: Precision):
    """The MTP decoder layer (gated attention + MLP, residuals as in the main layers) and its
    final norm, over rows that attend causally to each other. Returns the normed output:
    both the lm_head input and the hidden that a second draft step chains from."""
    W = lambda name, dtype=np.float32: weights.get("mtp." + name, dtype)
    acc = p["matmul"]
    pre = "layers.0."
    a = rmsnorm_1p(x, W(pre + "input_layernorm.weight"), cfg.eps, p)
    h = x.astype(acc) + attention(a, W, pre + "self_attn.", cfg, positions, p).astype(acc)
    f = mlp(rmsnorm_1p(h, W(pre + "post_attention_layernorm.weight"), cfg.eps, p), W,
            pre + "mlp.", p)
    h = h + f.astype(acc)
    return rmsnorm_1p(h, W("norm.weight"), cfg.eps, p)


def greedy(weights, cfg, ids, n, p: Precision) -> list[int]:
    """n greedy tokens, recomputing the whole sequence each step (no cache: simple, slow)."""
    ids = list(ids)
    out = []
    for _ in range(n):
        logits, _ = forward(weights, cfg, np.array(ids), p, keep=False)
        nxt = int(np.argmax(logits))
        out.append(nxt)
        ids.append(nxt)
        if nxt == EOS:
            break
    return out


# ---------------------------------------------------------------------------
# Check against golden dumps
# ---------------------------------------------------------------------------

def compare(saved: dict[str, np.ndarray], gdir: Path) -> tuple[float, list[str]]:
    """Per stage: max |ours - HF| and that relative to max |HF|. Returns worst rel and lines."""
    lines, worst = [], 0.0
    keys = ["embed"] + [k for k in saved if k.startswith("layer_")] + ["final_norm", "logits"]
    for key in keys:
        if not (gdir / f"{key}.npy").exists():
            continue  # long prompts save only some layers (see golden_dump.py)
        ref = np.load(gdir / f"{key}.npy").astype(np.float64)
        ours = saved[key].astype(np.float64)
        if ours.shape != ref.shape:
            raise SystemExit(f"{key}: shape {ours.shape} vs golden {ref.shape}")
        err = float(np.abs(ours - ref).max())
        scale = float(np.abs(ref).max()) or 1.0
        rel = err / scale
        worst = max(worst, rel)
        lines.append(f"  {key:22s} max|err| {err:10.3e}   rel {rel:9.2e}   (max|ref| {scale:9.3e})")
    return worst, lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--prompt", default="short_chat", help="golden prompt name (tools/prompts/<name>.txt)")
    ap.add_argument("--all", action="store_true", help="every golden prompt")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--rope-like-hf", action="store_true", help="float32 RoPE angles, as HF computes them")
    ap.add_argument("--greedy", type=int, default=0, help="also generate N greedy tokens and compare")
    ap.add_argument("--verbose", action="store_true", help="print every stage, not just a summary")
    ap.add_argument("--tol", type=float, default=1e-3, help="pass if every stage's rel error is below this")
    args = ap.parse_args()

    cfg = Config.load(args.model_dir)
    weights = Weights(args.model_dir)
    p = Precision.uniform(np.float64 if args.dtype == "float64" else np.float32)
    p.rope_like_hf = args.rope_like_hf
    prompts = sorted(f.stem for f in PROMPTS.glob("*.txt")) if args.all else [args.prompt]

    ok = True
    for name in prompts:
        gdir = GOLDEN / name
        ids = np.load(gdir / "tokens.npy").astype(np.int64)
        t0 = time.perf_counter()
        logits, saved = forward(weights, cfg, ids, p)
        dt = time.perf_counter() - t0
        worst, lines = compare(saved, gdir)
        ref_logits = np.load(gdir / "logits.npy")[-1]
        top_ours, top_ref = int(np.argmax(logits)), int(np.argmax(ref_logits))
        passed = worst < args.tol and top_ours == top_ref
        ok &= passed
        print(f"{name}: {len(ids)} tokens, {dt:.1f}s, {args.dtype}  worst rel err {worst:.2e}  "
              f"next token {top_ours} (HF {top_ref})  {'PASS' if passed else 'FAIL'}")
        if args.verbose:
            print("\n".join(lines))
        else:
            print("\n".join(lines[-3:]))  # last layer's mlp, final norm, logits
        if args.greedy and len(ids) > 2048:
            # greedy() recomputes the whole sequence per token (~18 s each at 4K tokens):
            # the C++ E2E.Long4k test covers greedy at this length instead.
            print(f"  greedy skipped: {len(ids)} tokens (the C++ E2E.Long4k test covers it)")
        elif args.greedy:
            ours = greedy(weights, cfg, ids, args.greedy, p)
            ref = list(np.load(gdir / "greedy.npy"))[: len(ours)]
            cut = ref.index(EOS) + 1 if EOS in ref else len(ref)  # compare up to the first <|im_end|>
            same = ours[:cut] == ref[:cut]
            ok &= same
            print(f"  greedy {len(ours)} tokens: {'identical to HF' if same else 'DIFFERENT'}  {ours}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
