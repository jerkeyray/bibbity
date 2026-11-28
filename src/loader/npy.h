#pragma once

// Minimal reader for NumPy .npy files: the golden dumps from tools/golden_dump.py.
//
// Format: "\x93NUMPY", version (major, minor), header length (u16 for v1, u32 for v2/v3),
// an ASCII Python-dict header like {'descr': '<f4', 'fortran_order': False, 'shape': (24, 1024), },
// then the raw array bytes in C (row-major) order.
//
// Only what the dumps use: little-endian float32 ('<f4') and int32 ('<i4'), C order.

#include <cstdint>
#include <string>
#include <vector>

#include "runtime/result.h"
#include "runtime/tensor.h"

namespace bibbity {

// A float32 array as a Tensor (rank 1..4).
Result<Tensor> load_npy_f32(const std::string& path);

// An int32 array, flattened (token ids).
Result<std::vector<std::int32_t>> load_npy_i32(const std::string& path);

}  // namespace bibbity
