"""Chat with bibbity in the terminal.

    uv run --project tools python tools/chat.py models/Qwen3.5-0.8B
    uv run --project tools python tools/chat.py models/Qwen3.5-0.8B --sample --system "Be brief."

The C++ engine runs as a worker process (`bibbity chat-worker`) that keeps the model and the
conversation's state in memory; this script does what needs the tokenizer: it renders the
conversation with Qwen's chat template (thinking off), sends the token ids, and prints the reply
as tokens stream back.

Each turn sends the whole conversation. The worker resumes from what it has already computed
(its prefix cache) and prefills only the rest. Qwen's template drops the empty thinking tags
from earlier replies, so a previous reply comes back as slightly different tokens than the ones
the model generated: the worker resumes just before it, at a checkpoint saved where the
assistant's turn starts, and recomputes it.

Commands: /reset (new conversation), /system <text>, /stats, /quit. Ctrl-C quits.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

IM_END = "<|im_end|>"
ASSISTANT_HEADER = "<|im_start|>assistant\n"


def render(tok, messages: list[dict]) -> list[int]:
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tok.encode(text, add_special_tokens=False)


def header_end(ids: list[int], header: list[int]) -> int:
    """Index just past the last occurrence of the assistant header in ids (0 if none)."""
    n = len(header)
    for i in range(len(ids) - n, -1, -1):
        if ids[i : i + n] == header:
            return i + n
    return 0


class Worker:
    def __init__(self, binary: Path, model_dir: Path, ctx: int, sample: bool, seed: int):
        cmd = [str(binary), "chat-worker", str(model_dir), "--ctx", str(ctx)]
        if sample:
            cmd += ["--sample", "--seed", str(seed)]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        line = self.readline()
        if not line.startswith("READY"):
            raise SystemExit(f"worker failed to start: {line!r}")

    def readline(self) -> str:
        line = self.proc.stdout.readline()
        if not line:
            raise SystemExit("worker exited")
        return line.rstrip("\n")

    def send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.send("QUIT")
            self.proc.wait(timeout=5)


def dim(text: str) -> str:
    return f"\033[2m{text}\033[0m" if sys.stdout.isatty() else text


def reply(tok, worker: Worker, ids: list[int], hint: int, max_new: int, eos: int) -> tuple[str, dict]:
    """Send one turn, print the reply as it streams, return its text and the worker's stats."""
    worker.send(f"TURN {max_new} {eos} {hint} {len(ids)} " + " ".join(map(str, ids)))
    generated: list[int] = []
    shown = ""
    while True:
        line = worker.readline()
        if line.startswith("T "):
            token = int(line[2:])
            if token == eos:
                continue
            generated.append(token)
            text = tok.decode(generated)
            # A multi-byte character split across tokens decodes as U+FFFD until its last
            # token arrives: hold it back instead of printing a broken character.
            if text.endswith("�"):
                continue
            print(text[len(shown) :], end="", flush=True)
            shown = text
        elif line.startswith("END "):
            f = line.split()
            stats = {
                "reason": f[1], "tokens": int(f[2]), "prefilled": int(f[3]), "reused": int(f[4]),
                "prefill_ms": float(f[5]), "decode_ms": float(f[6]),
                "drafted": int(f[7]), "accepted": int(f[8]),
            }
            text = tok.decode(generated)
            print(text[len(shown) :], flush=True)
            return text, stats
        elif line.startswith("ERR "):
            raise RuntimeError(line[4:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--binary", type=Path, default=Path("build/release/bibbity"))
    ap.add_argument("--ctx", type=int, default=8192, help="max conversation length in tokens")
    ap.add_argument("--max-new", type=int, default=1024, help="max tokens per reply")
    ap.add_argument("--sample", action="store_true", help="Qwen's recommended sampling instead of greedy")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--system", help="system prompt")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    header = tok.encode(ASSISTANT_HEADER, add_special_tokens=False)
    eos = tok.convert_tokens_to_ids(IM_END)
    worker = Worker(args.binary, args.model_dir, args.ctx, args.sample, args.seed)

    system = args.system
    messages: list[dict] = [{"role": "system", "content": system}] if system else []
    totals = {"turns": 0, "tokens": 0, "decode_ms": 0.0, "prefilled": 0, "reused": 0}
    print(dim(f"bibbity chat · {'sampling' if args.sample else 'greedy'} · /reset /system /stats /quit"))
    try:
        while True:
            try:
                user = input("you> ").strip()
            except EOFError:
                break
            if not user:
                continue
            if user == "/quit":
                break
            if user == "/reset" or user.startswith("/system"):
                if user.startswith("/system"):
                    system = user[len("/system") :].strip() or None
                messages = [{"role": "system", "content": system}] if system else []
                worker.send("RESET")
                worker.readline()
                print(dim("(new conversation)"))
                continue
            if user == "/stats":
                tps = totals["tokens"] / (totals["decode_ms"] / 1e3) if totals["decode_ms"] else 0
                print(dim(f"{totals['turns']} turns · {totals['tokens']} tokens at {tps:.1f} tok/s · "
                          f"prefilled {totals['prefilled']} · reused {totals['reused']}"))
                continue

            ids = render(tok, messages + [{"role": "user", "content": user}])
            if len(ids) + args.max_new > args.ctx:
                print(dim(f"(the conversation is {len(ids)} tokens; with a {args.max_new}-token reply it "
                          f"won't fit in --ctx {args.ctx}. /reset to start over)"))
                continue
            print("bibbity> ", end="", flush=True)
            text, s = reply(tok, worker, ids, header_end(ids, header), args.max_new, eos)
            messages += [{"role": "user", "content": user}, {"role": "assistant", "content": text}]
            tps = s["tokens"] / (s["decode_ms"] / 1e3) if s["decode_ms"] else 0
            spec = f" · {s['accepted']}/{s['drafted']} drafts" if s["drafted"] else ""
            print(dim(f"{s['tokens']} tokens · {tps:.1f} tok/s · prefilled {s['prefilled']} "
                      f"· reused {s['reused']}{spec}"))
            totals["turns"] += 1
            for key in ("tokens", "decode_ms", "prefilled", "reused"):
                totals[key] += s[key]
    except KeyboardInterrupt:
        print()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
