"""Generate NumPy reference fixtures for the M1 ops as a C++ header.

    uv run --project tools python tools/make_op_fixtures.py          # writes tests/unit/op_fixtures.h

Inputs are float32 (what the engine stores). Expected outputs are computed in float64 from
those exact float32 inputs, then rounded to float32. So the reference is as accurate as a
float32 answer can be, and a test's tolerance measures only the C++ op's own rounding error.

The formulas follow transformers' modeling_qwen3_5.py (see temp_docs/model-notes.md):
  rmsnorm_1p   x * rsqrt(mean(x^2) + eps) * (1 + w)       layer norms, q/k norms, final norm
  rmsnorm      x * rsqrt(mean(x^2) + eps) * w             DeltaNet output norm (plain w)
  l2norm       x * rsqrt(sum(x^2) + eps)                  DeltaNet q/k (eps on the sum)
  rope         rotate-half on the first rotary_dim dims, inv_freq[i] = theta^(-2i/rotary_dim)
  conv1d       causal depthwise: out[t,c] = sum_k w[c,k] * x[t-(K-1)+k, c], zero-padded

Output is a header (not .npy files) so the tests need no file reader and no Python to build.
Fixed seed: rerunning gives a byte-identical header.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "unit" / "op_fixtures.h"

rng = np.random.default_rng(1234)


def randn(*shape: int, scale: float = 1.0) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def f64(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float64)


def f32(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    # float64 reference; the stable form matters in float32, not here
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Cases: name -> dict of arrays (float32 or int) and scalars
# ---------------------------------------------------------------------------

cases: dict[str, dict[str, object]] = {}

# Elementwise. Includes large magnitudes: sigmoid/silu must not overflow exp() there.
x_elem = np.concatenate([randn(30, scale=3.0), np.array([0.0, -0.0, 20.0, -20.0, 80.0, -80.0, 100.0, -100.0], np.float32)])
y_elem = randn(x_elem.size, scale=2.0)
cases["add"] = {"a": x_elem, "b": y_elem, "out": f32(f64(x_elem) + f64(y_elem))}
cases["mul"] = {"a": x_elem, "b": y_elem, "out": f32(f64(x_elem) * f64(y_elem))}
cases["sigmoid"] = {"x": x_elem, "out": f32(sigmoid(f64(x_elem)))}
cases["silu"] = {"x": x_elem, "out": f32(f64(x_elem) * sigmoid(f64(x_elem)))}

# Softmax over the last dim. Row 2 has huge values: exp(1000) overflows float32, so only a
# max-subtracted softmax gets it right. Row 3 is constant: uniform output.
sm = randn(4, 9, scale=2.0)
sm[2] = np.float32(1000.0) + randn(9)
sm[3] = np.float32(5.0)
sm_ref = np.exp(f64(sm) - f64(sm).max(-1, keepdims=True))
cases["softmax"] = {"rows": 4, "dim": 9, "x": sm, "out": f32(sm_ref / sm_ref.sum(-1, keepdims=True))}

# Norms over the last dim.
eps = 1e-6
xn = randn(3, 16, scale=2.0)
w_zero_centered = randn(16, scale=0.1)  # stored like Qwen3.5's (1+w) weights: near 0
w_plain = (1.0 + randn(16, scale=0.1)).astype(np.float32)
inv_rms = 1.0 / np.sqrt((f64(xn) ** 2).mean(-1, keepdims=True) + eps)
cases["rmsnorm_1p"] = {"rows": 3, "dim": 16, "eps": eps, "x": xn, "w": w_zero_centered,
                       "out": f32(f64(xn) * inv_rms * (1.0 + f64(w_zero_centered)))}
cases["rmsnorm"] = {"rows": 3, "dim": 16, "eps": eps, "x": xn, "w": w_plain,
                    "out": f32(f64(xn) * inv_rms * f64(w_plain))}
xl = randn(3, 16, scale=2.0)
cases["l2norm"] = {"rows": 3, "dim": 16, "eps": eps, "x": xl,
                   "out": f32(f64(xl) / np.sqrt((f64(xl) ** 2).sum(-1, keepdims=True) + eps))}

# matvec: y = W x, W [N, K] (nn.Linear's [out, in] layout). matmul: out = X W^T.
N, K, M = 7, 37, 5
W = randn(N, K)
xv = randn(K)
X = randn(M, K)
cases["matvec"] = {"n": N, "k": K, "w": W, "x": xv, "out": f32(f64(W) @ f64(xv))}
cases["matmul"] = {"m": M, "n": N, "k": K, "x": X, "w": W, "out": f32(f64(X) @ f64(W).T)}

# Embedding: rows of the table picked by id (repeats allowed).
V, H = 11, 16
table = randn(V, H)
ids = np.array([3, 0, 10, 3, 7], dtype=np.int32)
cases["embedding"] = {"vocab": V, "hidden": H, "n_ids": ids.size, "table": table, "ids": ids, "out": table[ids]}

# Partial RoPE on [T, heads, head_dim]: first rotary_dim dims rotated, rest pass through.
T, NH, HD, RD, THETA = 5, 3, 12, 8, 1e7
xr = randn(T, NH, HD)
pos = np.array([0, 1, 5, 100, 4096], dtype=np.int64)
half = RD // 2
inv_freq = THETA ** (-np.arange(half, dtype=np.float64) * 2.0 / RD)  # [half]
ang = pos[:, None].astype(np.float64) * inv_freq[None, :]  # [T, half]
cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]  # broadcast over heads
x1, x2 = f64(xr[..., :half]), f64(xr[..., half:RD])
rope_out = f64(xr).copy()
rope_out[..., :half] = x1 * cos - x2 * sin
rope_out[..., half:RD] = x2 * cos + x1 * sin
cases["rope"] = {"seq": T, "heads": NH, "head_dim": HD, "rotary_dim": RD, "theta": THETA,
                 "x": xr, "positions": pos, "out": f32(rope_out)}

# Causal depthwise conv1d on [T, C] with weight [C, Kc]: each channel has its own kernel,
# and output t only sees inputs t-(Kc-1)..t (earlier ones are zero padding).
Tc, C, Kc = 9, 6, 4
xc = randn(Tc, C)
wc = randn(C, Kc)
xpad = np.concatenate([np.zeros((Kc - 1, C)), f64(xc)], axis=0)
conv_out = np.zeros((Tc, C))
for t in range(Tc):
    conv_out[t] = (xpad[t : t + Kc].T * f64(wc)).sum(-1)
cases["conv1d"] = {"seq": Tc, "channels": C, "kernel": Kc, "x": xc, "w": wc, "out": f32(conv_out)}


# ---------------------------------------------------------------------------
# Emit C++
# ---------------------------------------------------------------------------

def cpp_float(v: float) -> str:
    return f"{float(v):.9e}f"  # 9 significant digits round-trip any float32 exactly


def emit_array(name: str, a: np.ndarray) -> str:
    flat = a.reshape(-1)
    if a.dtype == np.float32:
        ctype, items = "float", [cpp_float(v) for v in flat]
    elif a.dtype == np.int32:
        ctype, items = "std::int32_t", [str(int(v)) for v in flat]
    elif a.dtype == np.int64:
        ctype, items = "std::int64_t", [str(int(v)) for v in flat]
    else:
        raise TypeError(f"{name}: unsupported dtype {a.dtype}")
    lines = [", ".join(items[i : i + 6]) for i in range(0, len(items), 6)]
    body = ",\n    ".join(lines)
    return f"inline constexpr {ctype} {name}[] = {{\n    {body}}};  // shape {list(a.shape)}"


def emit_scalar(name: str, v: object) -> str:
    if isinstance(v, float):
        return f"inline constexpr double {name} = {float(v)!r};"
    return f"inline constexpr std::int64_t {name} = {int(v)};"


parts = [
    "// Generated by tools/make_op_fixtures.py. Do not edit: rerun the script.",
    "// Inputs are float32; expected outputs were computed in float64 from them.",
    "#pragma once",
    "",
    "#include <cstdint>",
    "",
    "namespace bibbity::fixtures {",
]
for case, fields in cases.items():
    parts.append("")
    parts.append(f"namespace {case} {{")
    for key, val in fields.items():
        if isinstance(val, np.ndarray):
            if val.dtype == np.float64:
                val = val.astype(np.float32)
            parts.append(emit_array(key, val))
        else:
            parts.append(emit_scalar(key, val))
    parts.append(f"}}  // namespace {case}")
parts += ["", "}  // namespace bibbity::fixtures", ""]

OUT.write_text("\n".join(parts))
print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} cases")
