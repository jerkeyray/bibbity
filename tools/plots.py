"""Draws the charts in README.md and docs/notes from measured results.

Every number below was measured on the M5 by the engine's benchmarks and
experiments (bibbity bench-decode, the prefix-cache sweeps, the paired
speculative-decoding bench). Each chart is written twice, for GitHub's light
and dark themes; the markdown picks one with <picture>.

    uv run --project tools python tools/plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"

# Categorical slots in a fixed order, stepped per theme (checked for
# colour-vision deficiency separation against each surface).
THEMES = {
    "light": {
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
        "text": "#1f2328",
        "muted": "#59636e",
        "grid": "#d1d9e0",
    },
    "dark": {
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
        "text": "#e6edf3",
        "muted": "#9198a1",
        "grid": "#30363d",
    },
}


def style(ax, t, ygrid=True):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=10)
    if ygrid:
        ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def figure(t, w=8.0, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    style(ax, t)
    return fig, ax


def title(fig, ax, t, main, sub):
    ax.set_title(main, loc="left", color=t["text"], fontsize=13, pad=26, fontweight="bold")
    ax.text(0, 1.04, sub, transform=ax.transAxes, color=t["muted"], fontsize=10)


def save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{theme}.svg", transparent=True, metadata={"Date": None})
    plt.close(fig)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=10, labelcolor=t["text"], **kw)
    return leg


# --- Decode speed against context length ------------------------------------
# bench-decode, 10 threads, bf16, best of 3 with old and new binaries
# interleaved; before/after the grouped, blocked, threaded attention.
CTX = [64, 2048, 8192, 16384]
DECODE_BEFORE = [60.6, 43.2, 26.8, 16.6]
DECODE_NOW = [60.0, 58.8, 52.4, 45.4]


def decode_vs_context(theme, t):
    fig, ax = figure(t)
    x = np.arange(len(CTX))
    ax.plot(x, DECODE_BEFORE, color=t["series"][1], lw=2, marker="o", ms=7,
            label="naive attention (one pass per query head)")
    ax.plot(x, DECODE_NOW, color=t["series"][0], lw=2, marker="o", ms=7,
            label="grouped, blocked, threaded attention")
    for i, (b, n) in enumerate(zip(DECODE_BEFORE, DECODE_NOW)):
        ax.annotate(f"{n:.0f}", (i, n), textcoords="offset points", xytext=(0, 8),
                    ha="center", color=t["text"], fontsize=10)
        if i > 0:
            ax.annotate(f"{b:.0f}", (i, b), textcoords="offset points", xytext=(0, -16),
                        ha="center", color=t["muted"], fontsize=10)
    ax.set_xticks(x, ["64", "2K", "8K", "16K"])
    ax.set_xlabel("tokens already in context", color=t["muted"], fontsize=10)
    ax.set_ylim(0, 75)
    ax.set_ylabel("decode tok/s", color=t["muted"], fontsize=10)
    legend(ax, t, loc="lower left")
    title(fig, ax, t, "Decode barely slows with context",
          "best of 3 per point; 18 of 24 layers keep a fixed-size state, only 6 attention layers grow")
    save(fig, "decode-vs-context", theme)


# --- Decode speed, one optimization at a time --------------------------------
# bench-decode at context 64, 10 threads except the first bar (1 thread).
# Weights read per token: 3.0 GB in fp32, 1.5 GB in bf16. Ceiling: 129 GB/s
# measured all-core read bandwidth.
STEPS = [
    ("naive loops\nfp32, 1 thread", 3.3, 3.0),
    ("NEON GEMV\n+ thread pool", 30.8, 3.0),
    ("bf16 weights\nfrom the mmap", 47.8, 1.5),
    ("faster conv,\nexp, attention dot", 59.5, 1.5),
    ("grouped\nattention", 60.0, 1.5),
]


def decode_history(theme, t):
    fig, ax = figure(t, h=3.8)
    x = np.arange(len(STEPS))
    vals = [s[1] for s in STEPS]
    ax.bar(x, vals, width=0.45, color=t["series"][0])
    for i, (_, tok, gb) in enumerate(STEPS):
        pct = tok * gb / 129 * 100
        ax.annotate(f"{tok:g} tok/s", (i, tok), textcoords="offset points", xytext=(0, 14),
                    ha="center", color=t["text"], fontsize=10)
        ax.annotate(f"{pct:.0f}% of bandwidth", (i, tok), textcoords="offset points",
                    xytext=(0, 3), ha="center", color=t["muted"], fontsize=8.5)
    ax.set_xticks(x, [s[0] for s in STEPS], fontsize=9)
    ax.set_ylim(0, 75)
    ax.set_ylabel("decode tok/s, context 64", color=t["muted"], fontsize=10)
    title(fig, ax, t, "Decode, one change at a time",
          "% = bytes of weights read per second over the measured 129 GB/s")
    save(fig, "decode-history", theme)


# --- Prefix cache: eviction under a memory budget ----------------------------
# Metadata-only simulation, exact token counts. 48 interleaved requests
# (chats, shared system prompts, few-shot, one-offs), mean of 3 seeds.
# End + branch checkpoint placement; 20.2 MB per checkpoint.
BUDGET = [1, 2, 4, 8, 16]
EVICT = {
    "LRU": [[89, 79, 64, 45, 37], [92, 85, 70, 51, 36], [91, 79, 74, 50, 37]],
    "LFU": [[95, 78, 54, 41, 35], [94, 80, 54, 49, 34], [94, 76, 68, 48, 36]],
    "utility": [[86, 66, 49, 38, 34], [82, 73, 49, 39, 33], [86, 72, 50, 39, 34]],
}
UNLIMITED = 32  # 51 checkpoints, ~1 GB


def prefix_eviction(theme, t):
    fig, ax = figure(t)
    x = np.arange(len(BUDGET))
    colors = {"LRU": t["series"][1], "LFU": t["series"][3], "utility": t["series"][0]}
    labels = {"utility": "utility: tokens saved × uses ÷ age"}
    for name in ("LRU", "LFU", "utility"):
        mean = np.mean(EVICT[name], axis=0)
        ax.plot(x, mean, color=colors[name], lw=2, marker="o", ms=7,
                label=labels.get(name, name), zorder=3 if name == "utility" else 2)
    ax.axhline(UNLIMITED, color=t["muted"], lw=1)
    ax.text(len(BUDGET) - 1, UNLIMITED - 6, "unlimited cache (51 checkpoints, ~1 GB): 32%",
            ha="right", color=t["muted"], fontsize=9)
    ax.set_xticks(x, [f"{b}\n{b * 20.2:.0f} MB" for b in BUDGET])
    ax.set_xlabel("checkpoints kept", color=t["muted"], fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of prompt tokens computed", color=t["muted"], fontsize=10)
    legend(ax, t, loc="upper right")
    title(fig, ax, t, "Eviction under a memory budget (lower is better)",
          "48 mixed requests, mean of 3 orderings; no cache = 100%")
    save(fig, "prefix-eviction", theme)


# --- Prefix cache: where to put checkpoints ----------------------------------
# Prompt tokens saved per MB the cache stores (KV plus checkpoints), per placement
# policy, 12 requests (shared-system, few-shot) or 6 turns (multi-turn).
PLACEMENT = ["every 64", "every 128", "every 256", "every 512", "branch only", "end + branch"]
SAVED_PER_MB = {
    "shared system prompt": [7.4, 12.3, 9.3, 0.0, 61.7, 15.5],
    "few-shot template": [18.1, 23.3, 24.7, 18.7, 169.7, 33.2],
    "multi-turn chat": [7.3, 13.6, 22.3, 33.0, 25.0, 33.3],
}


def prefix_placement(theme, t):
    fig, ax = figure(t, h=3.8)
    x = np.arange(len(PLACEMENT))
    w = 0.26
    for i, (name, vals) in enumerate(SAVED_PER_MB.items()):
        bars = ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=t["series"][i], label=name)
        for b, v in zip(bars, vals):
            if v >= 60 or v == 0:
                ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 3), ha="center",
                            color=t["text"], fontsize=9)
    ax.set_xticks(x, PLACEMENT)
    ax.set_ylim(0, 190)
    ax.set_ylabel("tokens saved per MB stored", color=t["muted"], fontsize=10)
    legend(ax, t, loc="upper left")
    title(fig, ax, t, "Where to checkpoint DeltaNet state (higher is better)",
          "MB stored = KV + checkpoints; a fixed grid misses the point where requests branch")
    save(fig, "prefix-placement", theme)


# --- Speculative decoding: speedup per prompt --------------------------------
# Median of 3 paired runs (greedy timed right before each speculative run),
# replay rollback, output identical to greedy in every run.
PROMPTS = ["edit", "long-document\nquestion", "code", "chat", "story", "opinion"]
SPEC = {
    "prompt lookup": [2.10, 1.12, 1.14, 0.97, 0.96, 1.02],
    "MTP, full vocabulary": [1.48, 1.25, 1.17, 1.17, 1.19, 1.17],
    "MTP, first 32K ids": [1.56, 1.43, 1.41, 1.32, 1.36, 1.30],
    "both, cost model picks": [2.17, 1.41, 1.44, 1.33, 1.34, 1.28],
}


def spec_speedup(theme, t):
    fig, ax = figure(t, w=8.6, h=4.2)
    x = np.arange(len(PROMPTS))
    w = 0.2
    for i, (name, vals) in enumerate(SPEC.items()):
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w - 0.03, color=t["series"][i], label=name)
        if i == 3:
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.2f}×", (b.get_x() + b.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 3), ha="center",
                            color=t["text"], fontsize=8.5)
    ax.axhline(1.0, color=t["text"], lw=1)
    ax.set_xticks(x, PROMPTS)
    ax.set_ylim(0, 2.5)
    ax.set_ylabel("speedup over greedy (1.0 = greedy)", color=t["muted"], fontsize=10)
    legend(ax, t, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
           handlelength=1.2, columnspacing=1.2)
    title(fig, ax, t, "Speculative decoding, output identical to greedy",
          "drafts verified in one pass; rejected tokens rolled back by replaying the delta rule")
    save(fig, "spec-speedup", theme)


# --- KV cache against DeltaNet state -----------------------------------------
# fp32: 6 attention layers × 2 KV heads × 256 dims × K and V = 24 KiB per
# token; 18 DeltaNet layers × (16 heads × 128 × 128 + conv) = 20.2 MB, fixed.
def state_vs_kv(theme, t):
    fig, ax = figure(t, h=3.4)
    tokens = np.linspace(0, 4096, 200)
    kv = tokens * 24 * 1024 / 1e6
    ax.plot(tokens, kv, color=t["series"][0], lw=2, label="attention KV cache (6 layers)")
    ax.plot(tokens, np.full_like(tokens, 20.2), color=t["series"][1], lw=2,
            label="DeltaNet state (18 layers)")
    cross = 20.2e6 / (24 * 1024)
    ax.plot([cross], [20.2], "o", color=t["text"], ms=6)
    ax.annotate(f"equal at ~{round(cross, -1):.0f} tokens", (cross, 20.2), textcoords="offset points",
                xytext=(10, -16), color=t["text"], fontsize=10)
    ax.set_xlim(0, 4096)
    ax.set_ylim(0, 110)
    ax.set_xlabel("tokens in context", color=t["muted"], fontsize=10)
    ax.set_ylabel("MB, fp32", color=t["muted"], fontsize=10)
    legend(ax, t, loc="upper left")
    title(fig, ax, t, "Memory per sequence",
          "the recurrent state is fixed; the KV cache grows 24 KiB per token")
    save(fig, "state-vs-kv", theme)


# --- Read bandwidth against thread count -------------------------------------
# bandwidth_bench, 16 independent sums per thread, 1 GiB buffer.
THREADS = [1, 2, 4, 6, 10]
GBPS = [69, 82, 82, 119, 129]  # 64 / 76 / 76 / 111 / 121 GiB/s


def bandwidth_threads(theme, t):
    fig, ax = figure(t, h=3.3)
    x = np.arange(len(THREADS))
    bars = ax.bar(x, GBPS, width=0.45, color=t["series"][0])
    for b, v in zip(bars, GBPS):
        ax.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 3), ha="center", color=t["text"], fontsize=10)
    ax.axhline(153, color=t["muted"], lw=1)
    ax.text(len(THREADS) - 0.6, 157, "Apple spec: 153 GB/s", ha="right", color=t["muted"], fontsize=9)
    ax.set_xticks(x, [str(n) for n in THREADS])
    ax.set_xlabel("threads (4 P cores, then E cores)", color=t["muted"], fontsize=10)
    ax.set_ylim(0, 170)
    ax.set_ylabel("read bandwidth, GB/s", color=t["muted"], fontsize=10)
    title(fig, ax, t, "Full bandwidth needs both core clusters",
          "the P cluster stops at ~82 GB/s; E cores add outstanding loads")
    save(fig, "bandwidth-threads", theme)


CHARTS = [decode_vs_context, decode_history, prefix_eviction, prefix_placement,
          spec_speedup, state_vs_kv, bandwidth_threads]

if __name__ == "__main__":
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["svg.hashsalt"] = "bibbity"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
    for theme, t in THEMES.items():
        for chart in CHARTS:
            chart(theme, t)
    print(f"wrote {len(CHARTS) * len(THEMES)} files to {OUT}")
