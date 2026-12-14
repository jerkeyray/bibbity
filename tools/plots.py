"""Draws the charts in README.md and docs from measured results.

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

# Stable series order across themes.
THEMES = {
    "light": {
        "series": ["#08695e", "#a74419", "#295daf", "#6753a1"],
        "text": "#1f2328",
        "muted": "#59636e",
        "grid": "#d1d9e0",
    },
    "dark": {
        "series": ["#5ce0c0", "#ffa572", "#8abaff", "#c6afff"],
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
        ax.yaxis.grid(True, color=t["grid"], linewidth=0.6, linestyle=(0, (3, 4)))
    ax.set_axisbelow(True)


def figure(t, w=8.0, h=3.6):
    fig, ax = plt.subplots(figsize=(w + 0.8, h + 0.4))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    style(ax, t)
    return fig, ax


def title(fig, ax, t, main, sub):
    ax.set_title(main, loc="left", color=t["text"], fontsize=15, pad=29, fontweight="bold")
    ax.text(0, 1.04, sub, transform=ax.transAxes, color=t["muted"], fontsize=10)


def save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.4)
    path = OUT / f"{name}-{theme}.svg"
    fig.savefig(path, transparent=True, metadata={"Date": None, "Title": fig.axes[0].get_title(loc="left")})
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
    plt.close(fig)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=10, labelcolor=t["text"], **kw)
    return leg


# --- Decode speed against context length ------------------------------------
# bench-decode, 10 threads, bf16, best of 3 with old and new binaries
# interleaved; before/after the grouped, blocked, threaded attention.
CTX = [64, 2048, 8192, 16384]
DECODE_BEFORE = [60.6, 43.2, 26.8, 16.6]
DECODE_GROUPED = [60.0, 58.8, 52.4, 45.4]


def decode_vs_context(theme, t):
    fig, ax = figure(t)
    x = np.arange(len(CTX))
    ax.plot(x, DECODE_BEFORE, color=t["series"][1], lw=2, marker="o", ms=7,
            label="naive attention (one pass per query head)")
    ax.plot(x, DECODE_GROUPED, color=t["series"][0], lw=2, marker="o", ms=7,
            label="grouped, blocked, threaded attention")
    for i, (b, n) in enumerate(zip(DECODE_BEFORE, DECODE_GROUPED)):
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
    title(fig, ax, t, "Grouped attention recovers 28.8 tokens/s at 16K",
          "Historical kernel comparison  ·  10 threads  ·  best of three 8-step runs")
    save(fig, "decode-vs-context", theme)


# Median of the last five windows in each 30-second run. Columns are runs.
SUSTAINED = {
    "10 threads  /  2 ms": [[56.9, 61.1, 63.3], [52.7, 60.5, 59.1], [50.2, 53.6, 53.2], [44.1, 46.5, 46.2]],
    "8 threads  /  50 µs": [[65.3, 63.3, 66.5], [62.7, 63.1, 62.9], [54.2, 55.0, 54.8], [44.8, 46.8, 46.6]],
}


def sustained_decode(theme, t):
    fig, ax = figure(t, h=3.8)
    x = np.arange(len(CTX))
    for i, (name, runs) in enumerate(SUSTAINED.items()):
        color = t["series"][1 - i]
        centers = x + (i - 0.5) * 0.32
        for j, (pos, values) in enumerate(zip(centers, runs)):
            mid = np.median(values)
            ax.vlines(pos, min(values), max(values), lw=2, color=color)
            ax.scatter([pos] * 3, values, marker="os"[i], color=color, s=36, zorder=3,
                       label=name if j == 0 else None)
            ax.annotate(f"{mid:.1f}", (pos, max(values)), xytext=(0, 9),
                        textcoords="offset points", ha="center", color=color, weight="bold")
    ax.set_xticks(x, ["64", "2,048", "8,192", "16,384"])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(39, 73)
    ax.set_ylabel("Decode tokens/s", color=t["muted"])
    ax.set_xlabel("Starting context (tokens)", color=t["muted"], labelpad=7)
    legend(ax, t, loc="upper right", ncol=2, handletextpad=0.3, columnspacing=1)
    title(fig, ax, t, "Sustained decode on the Apple M5",
          "Three 30-second runs per setting  ·  points show individual runs  ·  labels show medians")
    save(fig, "sustained-decode", theme)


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
    title(fig, ax, t, "How decode reached 60 tokens/s",
          "Historical short runs  ·  percentages use weight reads only, relative to 129 GB/s")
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
    fig, ax = figure(t, h=3.9)
    x = np.arange(len(BUDGET))
    for name, index, marker in [("LRU", 1, "s"), ("LFU", 3, "^"), ("utility", 0, "o")]:
        mean = np.mean(EVICT[name], axis=0)
        ax.plot(x, mean, color=t["series"][index], lw=2.8 if name == "utility" else 1.6,
                marker=marker, ms=7, label=name, zorder=3)
    value = np.mean(EVICT["utility"], axis=0)[3]
    ax.annotate(f"{value:.1f}%", (3, value), xytext=(-16, -13), textcoords="offset points",
                color=t["series"][0], weight="bold", ha="right")
    ax.axhline(UNLIMITED, color=t["muted"], lw=1, ls="--")
    ax.text(0, UNLIMITED - 5, "Unlimited checkpoints   32%", color=t["muted"], fontsize=10)
    ax.set_xticks(x, [f"{b}\n{b * 20.2:.0f} MB" for b in BUDGET])
    ax.set_xlabel("Checkpoint budget (excludes KV)", color=t["muted"], labelpad=7)
    ax.set_ylim(20, 100)
    ax.set_ylabel("Prompt tokens computed (%)", color=t["muted"])
    legend(ax, t, loc="upper right", ncol=3)
    title(fig, ax, t, "Utility eviction saves the most prompt work",
          "48 requests  ·  mean of three orderings  ·  lower is better")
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
          "Storage includes KV and checkpoints  ·  12 requests or six chat turns")
    save(fig, "prefix-placement", theme)


# --- Speculative decoding: speedup per prompt --------------------------------
# Median of 3 paired runs (greedy timed right before each speculative run),
# replay rollback, output identical to greedy in every run.
# Lookup and combined drafting adapt up to seven tokens. Both MTP rows use k=1.
PROMPTS = ["Edit", "Code", "Chat"]
SPEC = {
    "Prompt lookup": [2.12, 1.11, 1.00],
    "MTP, full vocab": [1.50, 1.22, 1.20],
    "MTP, first 32K IDs": [1.77, 1.53, 1.42],
    "Cost model": [2.34, 1.48, 1.35],
}


def spec_speedup(theme, t):
    fig, ax = figure(t, h=3.1)
    ax.axis("off")
    ax.set_xlim(-1.2, len(PROMPTS))
    ax.set_ylim(len(SPEC), -0.87)
    for col, prompt in enumerate(PROMPTS):
        ax.text(col + 0.5, -0.34, prompt, color=t["muted"], ha="center", va="center")
    for row, (label, values) in enumerate(SPEC.items()):
        weight = "bold" if row == len(SPEC) - 1 else "normal"
        ax.text(-0.12, row + 0.5, label, color=t["text"], va="center", ha="right", weight=weight)
        for col, v in enumerate(values):
            color = t["series"][0 if v >= 1 else 1]
            intensity = min(0.42, 0.07 + abs(v - 1) * 0.47)
            ax.add_patch(plt.Rectangle((col + 0.02, row + 0.03), 0.96, 0.94,
                                       facecolor=color, alpha=intensity))
            ax.text(col + 0.5, row + 0.5, f"{v:.2f}×", color=t["text"],
                    ha="center", va="center", fontsize=11, weight=weight)
    title(fig, ax, t, "Speculative decoding by prompt",
          "8 threads  ·  median of three paired runs  ·  1.00× is greedy  ·  all outputs matched")
    save(fig, "spec-speedup", theme)


def spin_contention(theme, t):
    # Each pair is the median of three runs before and during a competing busy loop.
    configs = ["10 threads   /   2 ms", "8 threads   /   2 ms",
               "10 threads   /   50 µs", "8 threads   /   50 µs"]
    base = np.array([43.0, 53.1, 56.3, 57.1])
    loaded = np.array([35.8, 50.4, 55.6, 55.2])
    fig, ax = figure(t, h=3.1)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=t["grid"], ls="--", lw=0.6)
    y = np.arange(len(configs))
    ax.hlines(y, loaded, base, colors=t["muted"], linewidth=2)
    for vals, index, marker, name, dx, align in [
        (loaded, 1, "s", "One busy loop", -9, "right"),
        (base, 0, "o", "Background load", 9, "left"),
    ]:
        ax.scatter(vals, y, color=t["series"][index], s=55, marker=marker, label=name, zorder=3)
        for i, val in enumerate(vals):
            ax.annotate(f"{val:.1f}", (val, i), xytext=(dx, 0), textcoords="offset points",
                        color=t["series"][index], ha=align, va="center", weight="bold")
    ax.set_yticks(y, configs)
    ax.set_xlim(32, 61)
    ax.set_ylim(3.6, -1.1)
    ax.set_xlabel("Decode tokens/s", color=t["muted"])
    legend(ax, t, loc="upper left", ncol=2)
    title(fig, ax, t, "Shorter spins reduce the cost of competing work",
          "64-token context  ·  median of three runs  ·  one extra CPU-bound process")
    save(fig, "spin-contention", theme)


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
          "18 recurrent layers stay fixed  ·  six attention layers add 24 KiB per token")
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
          "1 GiB sequential read  ·  16 independent sums per thread")
    save(fig, "bandwidth-threads", theme)


# --- Experiment log ----------------------------------------------------------
def read_chains(theme, t):
    # notes/machine.md. Four sums were recorded to the nearest GiB/s.
    fig, ax = figure(t, h=3.1)
    x = np.arange(4)
    for offset, values, name, color in [
        (-0.17, [7.94, 27, 59, 96], "64 KiB · L1", t["series"][0]),
        (0.17, [7.81, 27, 56, 64], "1 GiB · RAM", t["series"][2]),
    ]:
        ax.bar(x + offset, values, width=0.3, label=name, color=color)
        for pos, value in zip(x + offset, values):
            ax.text(pos, value + 2, f"{value:g}", ha="center", color=color, fontsize=10)
    ax.set_xticks(x, ["1 sum", "4 sums", "8 sums", "16 sums"])
    ax.set_ylim(0, 110)
    legend(ax, t, loc="upper left", ncol=2)
    title(fig, ax, t, "At 16 sums, L1 pulled 32 GiB/s ahead",
          "Single-thread read throughput in GiB/s  ·  Higher is faster")
    save(fig, "read-chains", theme)


def paired_points(theme, t, name, main, sub, rows, series, limits, ticks, fmt):
    fig, ax = figure(t, h=0.52 * len(rows) + 1.35)
    y = np.arange(len(rows))[::-1]
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.6, linestyle=(0, (3, 4)))
    ax.set_yticks(y, [row[0] for row in rows])
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.set_ylim(-0.6, len(rows))
    for pos, (_, a, b) in zip(y, rows):
        ax.plot([a, b], [pos, pos], color=t["grid"], lw=4, solid_capstyle="round")
    for i, (label, marker, color) in enumerate(zip(series, ["s", "o"], t["series"][1::-1])):
        values = [row[i + 1] for row in rows]
        ax.scatter(values, y, label=label, marker=marker, color=color, s=58, zorder=3)
        for pos, row, value in zip(y, rows, values):
            left = value < row[2 - i]
            ax.annotate(format(value, fmt), (value, pos), xytext=(-9 if left else 9, 0),
                        textcoords="offset points", va="center", ha="right" if left else "left",
                        color=color, fontsize=10, fontweight="bold")
    legend(ax, t, loc="upper left", ncol=2, borderaxespad=0, handletextpad=0.2)
    title(fig, ax, t, main, sub)
    save(fig, name, theme)


def draft_choice(theme, t):
    # notes/speculative-decoding.md, same pool for both policies.
    paired_points(theme, t, "draft-choice", "Adaptive drafting won on the edit",
                  "Speedup over greedy decode  ·  8 threads  ·  32K draft vocabulary",
                  [("Chat", 1.35, 1.42), ("Code", 1.48, 1.53), ("Edit", 2.34, 1.77)],
                  ["Adaptive lookup + MTP", "One MTP token"], (1, 2.55),
                  np.arange(1, 2.51, 0.25), ".2f")


def guided_decode(theme, t):
    # notes/decode-accounting.md, sustained five-round sweep.
    paired_points(theme, t, "guided-decode", "Guided scheduling raised all four medians",
                  "Median tokens/s  ·  Five runs per setting  ·  Added load is one busy CPU loop",
                  [("8 threads · no load", 67.7, 69.7), ("8 threads · loaded", 66.3, 69.3),
                   ("9 threads · no load", 69.9, 72.6), ("9 threads · loaded", 68.0, 70.0)],
                  ["Fixed claims", "Guided claims"], (65, 74), range(65, 75), ".1f")


CHARTS = [read_chains, draft_choice, guided_decode, sustained_decode, spin_contention,
          decode_vs_context, decode_history, prefix_eviction, prefix_placement, spec_speedup, state_vs_kv, bandwidth_threads]

if __name__ == "__main__":
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["svg.hashsalt"] = "bibbity"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
    for theme, t in THEMES.items():
        for chart in CHARTS:
            chart(theme, t)
    print(f"wrote {len(CHARTS) * len(THEMES)} files to {OUT}")
