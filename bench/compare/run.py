"""Run paired, fixed-history CPU trials from the repository root."""
import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from subprocess import PIPE, Popen

import numpy as np

ROOT = Path("build/compare")
MODEL = Path("models/Qwen3.5-0.8B")
STEPS = 128
PROMPTS = (64, 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=["bf16", "pure", "q4"])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.rounds, args.threads) < 1:
        parser.error("rounds and threads must be positive")
    ids = np.load("golden/long_4k/tokens.npy").ravel().astype("<i4")
    capacity = max(PROMPTS) + STEPS
    if len(ids) < capacity:
        raise ValueError("short fixture")
    gguf = ROOT / ("base.gguf" if args.format == "bf16" else args.format + ".gguf")
    workers = {}
    previous = {}
    with ExitStack() as stack:
        for name, path in [("bib", MODEL), ("llama", gguf)]:
            env = os.environ.copy()
            env.pop("COMPARE_INT4", None)
            if args.format != "bf16" and name == "bib":
                env["COMPARE_INT4"] = "1"
            log = stack.enter_context((ROOT / f"{name}-{args.format}.log").open("w"))
            cmd = [ROOT / name, path, str(args.threads), str(capacity)]
            proc = stack.enter_context(Popen(cmd, stdin=PIPE, stdout=PIPE, stderr=log,
                                             text=True, env=env))
            if proc.stdout.readline().strip() != "248320":
                raise RuntimeError(f"{name} startup failed, see {log.name}")
            workers[name] = proc
        for i in range(args.rounds + 1):
            for j, prompt in enumerate(PROMPTS):
                tokens = ids[:prompt + STEPS]
                for name in (list(workers) if (i + j) % 2 else list(reversed(workers))):
                    proc = workers[name]
                    print(prompt, STEPS, *tokens, file=proc.stdin, flush=True)
                    values = list(map(int, proc.stdout.readline().split()))
                    if len(values) != STEPS + 3 or min(values[:2]) <= 0:
                        raise RuntimeError(f"invalid result from {name}")
                    picks = values[2:]
                    if previous.setdefault((name, prompt), picks) != picks:
                        raise RuntimeError(f"{name} predictions changed on repeat at {prompt}")
                    print(json.dumps(dict(engine=name, format=args.format, threads=args.threads,
                                          trial=i, prompt=prompt, steps=STEPS,
                                          ids_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
                                          prefill_ns=values[0], decode_ns=values[1], picks=picks)),
                          flush=True)


if __name__ == "__main__":
    main()
