#!/usr/bin/env python3
"""Run from the repo root with caffeinate -i python3 scripts/sustained_decode.py > windows.csv."""

import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


def measure(threads, policy, classes):
    env = dict(os.environ, BIBBITY_CPU_CLASSES=classes, BIBBITY_THREADS=str(threads),
               BIBBITY_GEMV_SCHEDULE=policy, BIBBITY_TASKS_PER_THREAD="4", BIBBITY_SPIN_US="50")
    result = subprocess.run(
        ["build/release/bibbity", "profile-decode", "models/Qwen3.5-0.8B",
         "--ctx", "64", "--seconds", "30"],
        env=env, capture_output=True, text=True,
    )
    if result.returncode or f"GEMV schedule {policy}" not in result.stderr.splitlines():
        raise RuntimeError(result.stderr)
    windows = [list(map(float, line.strip("|").split("|")))
               for line in result.stdout.splitlines()[2:]]
    if len(windows) != 6 or any(len(row) != 4 for row in windows):
        raise RuntimeError(result.stdout)
    return windows


def main():
    classes = subprocess.check_output(
        [sys.executable, Path(__file__).with_name("cpu_classes.py")], text=True).strip()
    writer = csv.writer(sys.stdout)
    writer.writerow(["round", "busy", "threads", "policy", "elapsed_s", "tok_s", "ms", "p95_ms"])
    # Every configuration occupies each position once per load condition.
    configs = [(8, "baseline"), (8, "guided"), (8, "weighted"), (9, "baseline"), (9, "guided")]
    for i in range(len(configs)):
        for busy in (i % 2, 1 - i % 2):
            worker = None
            try:
                if busy:
                    worker = subprocess.Popen([sys.executable, "-c", "while True: pass"])
                for threads, policy in configs[i:] + configs[:i]:
                    time.sleep(1)
                    rows = measure(threads, policy, classes)
                    if worker and worker.poll() is not None:
                        raise RuntimeError("Competing process exited")
                    for row in rows:
                        writer.writerow([i + 1, busy, threads, policy, *row])
                    sys.stdout.flush()
                    print(i + 1, busy, threads, policy, median(r[1] for r in rows[1:]),
                          file=sys.stderr, flush=True)
            finally:
                if worker:
                    worker.terminate()
                    worker.wait()


if __name__ == "__main__":
    main()
