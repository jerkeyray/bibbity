#include "loader/npy.h"

#include <cstring>
#include <string_view>

#include "loader/config.h"  // read_file

namespace bibbity {

namespace {

struct NpyHeader {
    std::string descr;
    bool fortran_order = false;
    std::vector<std::int64_t> shape;
    std::size_t data_offset = 0;
};

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

// The text after "'key':" in the header dict.
std::string_view after_key(std::string_view dict, std::string_view key) {
    const std::string needle = "'" + std::string(key) + "':";
    const auto pos = dict.find(needle);
    return pos == std::string_view::npos ? std::string_view()
                                         : trim(dict.substr(pos + needle.size()));
}

Result<NpyHeader> parse_header(const std::string& bytes, const std::string& path) {
    if (bytes.size() < 10 || std::memcmp(bytes.data(), "\x93NUMPY", 6) != 0) {
        return err(path, ": not a .npy file");
    }
    const auto major = static_cast<unsigned char>(bytes[6]);
    std::size_t len = 0;
    std::size_t start = 0;
    if (major == 1) {
        len = static_cast<unsigned char>(bytes[8]) |
              (static_cast<std::size_t>(static_cast<unsigned char>(bytes[9])) << 8);
        start = 10;
    } else if (major == 2 || major == 3) {
        if (bytes.size() < 12) return err(path, ": truncated .npy header");
        std::uint32_t l = 0;
        std::memcpy(&l, bytes.data() + 8, 4);
        len = l;
        start = 12;
    } else {
        return err(path, ": unsupported .npy version ", std::to_string(major));
    }
    if (start + len > bytes.size()) {
        return err(path, ": truncated .npy header");
    }
    const std::string_view dict(bytes.data() + start, len);
    NpyHeader h;
    h.data_offset = start + len;

    std::string_view d = after_key(dict, "descr");
    if (d.size() < 2 || d.front() != '\'') return err(path, ": no descr in .npy header");
    h.descr = std::string(d.substr(1, d.find('\'', 1) - 1));

    h.fortran_order = after_key(dict, "fortran_order").starts_with("True");

    std::string_view s = after_key(dict, "shape");
    if (s.empty() || s.front() != '(') return err(path, ": no shape in .npy header");
    s = s.substr(1, s.find(')') - 1);  // "24, 1024" or "10," or ""
    while (!(s = trim(s)).empty()) {
        std::int64_t v = 0;
        std::size_t i = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            if (__builtin_mul_overflow(v, 10, &v) ||
                __builtin_add_overflow(v, s[i] - '0', &v)) {
                return err(path, ": shape dimension is too large");
            }
            ++i;
        }
        if (i == 0) return err(path, ": bad shape in .npy header");
        h.shape.push_back(v);
        s.remove_prefix(i);
        s = trim(s);
        if (!s.empty() && s.front() == ',') s.remove_prefix(1);
    }
    return h;
}

// Read, parse and size-check; returns the header and the file bytes.
Result<NpyHeader> open_npy(const std::string& path, const char* want_descr, std::string& bytes) {
    Result<std::string> file = read_file(path);
    if (!file) return Error{file.error()};
    bytes = std::move(file).value();
    Result<NpyHeader> h = parse_header(bytes, path);
    if (!h) return h;
    if (h.value().descr != want_descr) {
        return err(path, ": dtype ", h.value().descr, ", expected ", want_descr);
    }
    if (h.value().fortran_order) {
        return err(path, ": Fortran-order arrays are not supported");
    }
    std::int64_t n = 1;
    for (std::int64_t d : h.value().shape) {
        if (__builtin_mul_overflow(n, d, &n)) return err(path, ": shape is too large");
    }
    std::size_t data_size = 0;
    if (__builtin_mul_overflow(n, 4, &data_size)) {
        return err(path, ": data size is too large");
    }
    if (bytes.size() - h.value().data_offset != data_size) {
        return err(path, ": data size doesn't match shape");
    }
    return h;
}

}  // namespace

Result<Tensor> load_npy_f32(const std::string& path) {
    std::string bytes;
    Result<NpyHeader> h = open_npy(path, "<f4", bytes);
    if (!h) return Error{h.error()};
    const auto& shape = h.value().shape;
    if (shape.empty() || shape.size() > static_cast<std::size_t>(kMaxRank)) {
        return err(path, ": rank must be 1..4");
    }
    for (std::int64_t d : shape) {
        if (d <= 0) return err(path, ": empty arrays are not supported");
    }
    Tensor t{std::span<const std::int64_t>(shape)};
    std::memcpy(t.data(), bytes.data() + h.value().data_offset,
                static_cast<std::size_t>(t.numel()) * 4);
    return t;
}

Result<std::vector<std::int32_t>> load_npy_i32(const std::string& path) {
    std::string bytes;
    Result<NpyHeader> h = open_npy(path, "<i4", bytes);
    if (!h) return Error{h.error()};
    std::vector<std::int32_t> out((bytes.size() - h.value().data_offset) / 4);
    std::memcpy(out.data(), bytes.data() + h.value().data_offset, out.size() * 4);
    return out;
}

}  // namespace bibbity
