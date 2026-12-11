#include "loader/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

#include "loader/json.h"

namespace bibbity {

// The format is little-endian, and so is every Apple Silicon Mac. Reading the u64 header
// length and the tensor bytes directly is only correct on a little-endian host.
static_assert(std::endian::native == std::endian::little,
              "safetensors reader assumes little-endian");

// ---------------------------------------------------------------------------
// MappedFile
// ---------------------------------------------------------------------------

Result<MappedFile> MappedFile::open(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return err("cannot open ", path, ": ", std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const std::string msg = std::strerror(errno);
        ::close(fd);
        return err("cannot stat ", path, ": ", msg);
    }
    const auto size = static_cast<std::size_t>(st.st_size);
    if (size == 0) {
        ::close(fd);
        return err(path, " is empty");
    }
    // PROT_READ + MAP_PRIVATE: read-only view backed by the page cache.
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    const std::string msg = p == MAP_FAILED ? std::strerror(errno) : "";
    ::close(fd);  // the mapping stays valid after the descriptor is closed
    if (p == MAP_FAILED) {
        return err("cannot mmap ", path, ": ", msg);
    }
    return MappedFile(static_cast<const std::byte*>(p), size);
}

void MappedFile::unmap() noexcept {
    if (data_ != nullptr) {
        ::munmap(const_cast<std::byte*>(data_), size_);
        data_ = nullptr;
        size_ = 0;
    }
}

MappedFile::~MappedFile() {
    unmap();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        unmap();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void MappedFile::advise_willneed() const {
    if (data_ != nullptr) {
        ::madvise(const_cast<std::byte*>(data_), size_, MADV_WILLNEED);
    }
}

// ---------------------------------------------------------------------------
// Header parsing
// ---------------------------------------------------------------------------

std::string shape_string(std::span<const std::int64_t> shape) {
    std::string s = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        s += (i ? ", " : "") + std::to_string(shape[i]);
    }
    return s + "]";
}

namespace {

std::int64_t dtype_size(DType d) {
    switch (d) {
        case DType::BF16:
            return 2;
        case DType::F32:
            return 4;
        case DType::Other:
            return 0;
    }
    return 0;
}

DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F32") return DType::F32;
    return DType::Other;  // allowed in the file (we may never load it); load_fp32 rejects it
}

// Real headers are tens of KB. A huge claimed length means a corrupt or hostile file.
constexpr std::uint64_t kMaxHeaderBytes = 100u << 20;

}  // namespace

Result<Safetensors> Safetensors::open(const std::string& path) {
    Result<MappedFile> mapped = MappedFile::open(path);
    if (!mapped) {
        return Error{mapped.error()};
    }
    Safetensors st;
    st.file_ = std::move(mapped).value();
    const std::span<const std::byte> all = st.file_.bytes();

    if (all.size() < 8) {
        return err(path, ": too small to be a safetensors file");
    }
    std::uint64_t header_len = 0;
    std::memcpy(&header_len, all.data(), 8);
    if (header_len == 0 || header_len > kMaxHeaderBytes || header_len > all.size() - 8) {
        return err(path, ": bad header length ", std::to_string(header_len));
    }
    const auto header = std::string_view(reinterpret_cast<const char*>(all.data()) + 8, header_len);
    const std::span<const std::byte> data = all.subspan(8 + header_len);

    Result<json::Value> doc = json::parse(header);
    if (!doc) {
        return err(path, ": header: ", doc.error());
    }
    if (!doc.value().is_object()) {
        return err(path, ": header is not a JSON object");
    }

    for (const json::Member& m : doc.value().as_object()) {
        if (m.key == "__metadata__") {
            continue;  // free-form string map, not a tensor
        }
        auto bad = [&](const char* what) { return err(path, ": tensor ", m.key, ": ", what); };
        const json::Value& e = m.value;
        const json::Value* dtype = e.find("dtype");
        const json::Value* shape = e.find("shape");
        const json::Value* offs = e.find("data_offsets");
        if (dtype == nullptr || !dtype->is_string() || shape == nullptr || !shape->is_array() ||
            offs == nullptr || !offs->is_array() || offs->as_array().size() != 2) {
            return bad("needs dtype, shape and data_offsets [begin, end]");
        }

        TensorInfo info;
        info.name = m.key;
        info.dtype_name = dtype->as_string();
        info.dtype = parse_dtype(info.dtype_name);
        info.numel = 1;
        for (const json::Value& d : shape->as_array()) {
            if (!d.is_integer() || d.as_int64() < 0) {
                return bad("shape entries must be non-negative integers");
            }
            const std::int64_t dim = d.as_int64();
            if (__builtin_mul_overflow(info.numel, dim, &info.numel)) {
                return bad("shape is too large");
            }
            info.shape.push_back(dim);
        }
        const json::Value& b = offs->as_array()[0];
        const json::Value& en = offs->as_array()[1];
        if (!b.is_integer() || !en.is_integer() || b.as_int64() < 0 ||
            en.as_int64() < b.as_int64() ||
            static_cast<std::uint64_t>(en.as_int64()) > data.size()) {
            return bad("data_offsets out of bounds");
        }
        const std::int64_t nbytes = en.as_int64() - b.as_int64();
        if (info.dtype != DType::Other) {
            std::int64_t expected_bytes = 0;
            if (__builtin_mul_overflow(info.numel, dtype_size(info.dtype), &expected_bytes)) {
                return bad("byte length is too large");
            }
            if (nbytes != expected_bytes) return bad("byte length doesn't match shape and dtype");
        }
        info.data =
            data.subspan(static_cast<std::size_t>(b.as_int64()), static_cast<std::size_t>(nbytes));

        if (!st.index_.emplace(info.name, st.tensors_.size()).second) {
            return bad("appears twice in the header");
        }
        st.tensors_.push_back(std::move(info));
    }
    return st;
}

const TensorInfo* Safetensors::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

void bf16_to_fp32(const std::byte* src, std::int64_t n, float* dst) {
    for (std::int64_t i = 0; i < n; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);  // memcpy: the source is only 2-byte aligned
        dst[i] = std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
    }
}

Result<Tensor> Safetensors::load_fp32(std::string_view name, std::span<const std::int64_t> expected,
                                      std::span<const std::int64_t> as_shape) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) {
        return err("missing tensor ", std::string(name));
    }
    if (!std::equal(info->shape.begin(), info->shape.end(), expected.begin(), expected.end())) {
        return err("tensor ", info->name, " has shape ", shape_string(info->shape), ", expected ",
                   shape_string(expected));
    }
    const std::span<const std::int64_t> out_shape = as_shape.empty() ? expected : as_shape;
    std::int64_t out_numel = 1;
    for (std::int64_t d : out_shape) {
        if (__builtin_mul_overflow(out_numel, d, &out_numel)) {
            return err("tensor ", info->name, ": output shape is too large");
        }
    }
    BIBBITY_CHECK(out_numel == info->numel, "load_fp32: as_shape must keep the element count");
    if (out_shape.size() > static_cast<std::size_t>(kMaxRank) || info->numel == 0) {
        return err("tensor ", info->name, ": unsupported rank or empty");
    }

    if (info->dtype == DType::Other) {
        return err("tensor ", info->name, ": unsupported dtype ", info->dtype_name);
    }
    Tensor t(out_shape);
    if (info->dtype == DType::BF16) {
        bf16_to_fp32(info->data.data(), info->numel, t.data());
    } else {
        std::memcpy(t.data(), info->data.data(), info->data.size());
    }
    return t;
}

}  // namespace bibbity
