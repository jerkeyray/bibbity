#pragma once

// Safetensors reader over a memory-mapped file.
//
// File layout:
//   [8 bytes]  N, little-endian u64: header length
//   [N bytes]  JSON: {"name": {"dtype": "BF16", "shape": [..], "data_offsets": [begin, end]}, ...}
//   [rest]     raw tensor bytes; offsets are relative to the start of this region
//
// The file is mmapped, not read: the OS pages bytes in only when they're touched, and the
// mapping is shared with the page cache, so a warm second load costs almost nothing.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "runtime/result.h"
#include "runtime/tensor.h"

namespace bibbity {

// RAII read-only memory mapping of a whole file. Move-only: exactly one owner unmaps it.
class MappedFile {
  public:
    static Result<MappedFile> open(const std::string& path);

    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    std::span<const std::byte> bytes() const { return {data_, size_}; }

    // Hint that the whole file will be read soon (MADV_WILLNEED): the kernel starts reading
    // it in ahead of the first touch. About 2x faster from a cold page cache.
    void advise_willneed() const;

  private:
    MappedFile(const std::byte* data, std::size_t size) : data_(data), size_(size) {}
    void unmap() noexcept;

    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
};

enum class DType { BF16, F32, Other };

struct TensorInfo {
    std::string name;
    DType dtype = DType::Other;
    std::string dtype_name;           // as written in the header, for error messages
    std::vector<std::int64_t> shape;  // any rank, as stored
    std::int64_t numel = 0;
    std::span<const std::byte> data;  // into the mapping
};

class Safetensors {
  public:
    // Map the file and validate the whole header: every offset in bounds, every size equal
    // to numel * dtype size. Nothing is read beyond the header yet.
    static Result<Safetensors> open(const std::string& path);

    const TensorInfo* find(std::string_view name) const;
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const MappedFile& file() const { return file_; }

    // Copy tensor `name` into a new owned fp32 Tensor. The stored shape must equal
    // `expected`; the result gets `as_shape` if given (same element count), e.g. to drop
    // conv1d's size-1 middle dim. bf16 widens exactly (16-bit shift); f32 copies.
    Result<Tensor> load_fp32(std::string_view name, std::span<const std::int64_t> expected,
                             std::span<const std::int64_t> as_shape = {}) const;

  private:
    MappedFile file_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
};

// "[6144, 1, 4]", for messages.
std::string shape_string(std::span<const std::int64_t> shape);

// Widen bf16 to fp32: the bf16 bits are the top half of the float32. Exact.
void bf16_to_fp32(const std::byte* src, std::int64_t n, float* dst);

}  // namespace bibbity
