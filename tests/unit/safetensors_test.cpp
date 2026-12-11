#include "loader/safetensors.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "test_paths.h"

namespace bibbity {
namespace {

namespace fs = std::filesystem;

// Writes a safetensors file: 8-byte header length, header JSON, then `data`.
class TempSafetensors {
  public:
    TempSafetensors(const std::string& header, const std::vector<std::uint8_t>& data,
                    std::uint64_t claimed_len = 0) {
        path_ = (fs::temp_directory_path() /
                 ("bibbity_st_" + std::to_string(reinterpret_cast<std::uintptr_t>(this)) +
                  ".safetensors"))
                    .string();
        std::ofstream f(path_, std::ios::binary);
        const std::uint64_t n = claimed_len != 0 ? claimed_len : header.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        f.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    ~TempSafetensors() { fs::remove(path_); }
    const std::string& path() const { return path_; }

  private:
    std::string path_;
};

std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out;
    for (float v : values) {
        const auto bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
        out.push_back(static_cast<std::uint8_t>(bits & 0xFF));
        out.push_back(static_cast<std::uint8_t>(bits >> 8));
    }
    return out;
}

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out(values.size() * 4);
    std::memcpy(out.data(), values.data(), out.size());
    return out;
}

// Two tensors: "w" bf16 [2, 3] at bytes 0..12, "b" f32 [3] at 12..24.
const std::vector<float> kW = {1.0f, -2.0f, 0.5f, 3.0f, 1.5f, -0.25f};  // exact in bf16
const std::vector<float> kB = {0.1f, 0.2f, 0.3f};
const std::string kHeader =
    R"({"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},)"
    R"("b":{"dtype":"F32","shape":[3],"data_offsets":[12,24]}})";

std::vector<std::uint8_t> two_tensor_data() {
    std::vector<std::uint8_t> d = bf16_bytes(kW);
    const std::vector<std::uint8_t> b = f32_bytes(kB);
    d.insert(d.end(), b.begin(), b.end());
    return d;
}

TEST(Safetensors, ReadsHeaderAndLoadsBothDtypes) {
    const TempSafetensors file(kHeader, two_tensor_data());
    Result<Safetensors> st = Safetensors::open(file.path());
    ASSERT_TRUE(st.ok()) << st.error();
    EXPECT_EQ(st.value().tensors().size(), 2u);  // __metadata__ is not a tensor

    const std::int64_t w_shape[] = {2, 3};
    Result<Tensor> w = st.value().load_fp32("w", w_shape);
    ASSERT_TRUE(w.ok()) << w.error();
    for (std::size_t i = 0; i < kW.size(); ++i) {
        EXPECT_EQ(w.value().data()[i], kW[i]);  // bf16 -> fp32 is exact
    }
    const std::int64_t b_shape[] = {3};
    Result<Tensor> b = st.value().load_fp32("b", b_shape);
    ASSERT_TRUE(b.ok()) << b.error();
    EXPECT_EQ(b.value().data()[2], 0.3f);
}

TEST(Safetensors, AsShapeReshapes) {
    const TempSafetensors file(kHeader, two_tensor_data());
    Result<Safetensors> st = Safetensors::open(file.path());
    ASSERT_TRUE(st.ok());
    const std::int64_t stored[] = {2, 3};
    const std::int64_t flat[] = {6};
    Result<Tensor> w = st.value().load_fp32("w", stored, flat);
    ASSERT_TRUE(w.ok()) << w.error();
    EXPECT_EQ(w.value().rank(), 1);
    EXPECT_EQ(w.value().shape(0), 6);
}

TEST(Safetensors, LoadErrorsNameTheTensor) {
    const TempSafetensors file(kHeader, two_tensor_data());
    Result<Safetensors> st = Safetensors::open(file.path());
    ASSERT_TRUE(st.ok());
    const std::int64_t wrong[] = {3, 2};
    const Result<Tensor> bad_shape = st.value().load_fp32("w", wrong);
    ASSERT_FALSE(bad_shape.ok());
    EXPECT_NE(bad_shape.error().find("tensor w has shape [2, 3], expected [3, 2]"),
              std::string::npos)
        << bad_shape.error();
    const Result<Tensor> missing = st.value().load_fp32("nope", wrong);
    ASSERT_FALSE(missing.ok());
    EXPECT_NE(missing.error().find("missing tensor nope"), std::string::npos);
}

// Each malformed file must give an error, never a crash or an out-of-bounds read.
TEST(Safetensors, RejectsMalformedFiles) {
    auto open_error = [](const std::string& header, const std::vector<std::uint8_t>& data,
                         std::uint64_t claimed = 0) {
        const TempSafetensors file(header, data, claimed);
        const Result<Safetensors> st = Safetensors::open(file.path());
        EXPECT_FALSE(st.ok()) << header;
        return st.ok() ? std::string() : st.error();
    };
    const auto data = two_tensor_data();
    EXPECT_NE(open_error(kHeader, data, 1u << 30).find("bad header length"), std::string::npos);
    EXPECT_NE(open_error("{not json", data).find("header"), std::string::npos);
    EXPECT_NE(open_error(R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,99]}})", data)
                  .find("out of bounds"),
              std::string::npos);
    EXPECT_NE(open_error(R"({"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,12]}})", data)
                  .find("doesn't match"),
              std::string::npos);
    EXPECT_NE(open_error(R"({"w":{"dtype":"BF16","shape":[2,3]}})", data).find("data_offsets"),
              std::string::npos);
    EXPECT_NE(open_error(R"({"w":{"dtype":"BF16","shape":[-1],"data_offsets":[0,0]}})", data)
                  .find("non-negative"),
              std::string::npos);
    EXPECT_NE(
        open_error(R"({"w":{"dtype":"BF16","shape":[4294967296,4294967296],"data_offsets":[0,0]}})",
                   data)
            .find("too large"),
        std::string::npos);
    EXPECT_NE(open_error(R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[12,0]}})", data)
                  .find("out of bounds"),
              std::string::npos);
}

TEST(Safetensors, MissingFileIsAnError) {
    const Result<Safetensors> st = Safetensors::open("/nonexistent/model.safetensors");
    ASSERT_FALSE(st.ok());
    EXPECT_NE(st.error().find("cannot open"), std::string::npos);
}

TEST(Safetensors, RejectsDimensionOutsideInt64) {
    const TempSafetensors file(
        R"({"w":{"dtype":"F32","shape":[9223372036854775808],"data_offsets":[0,0]}})", {});
    const Result<Safetensors> st = Safetensors::open(file.path());
    ASSERT_FALSE(st.ok());
    EXPECT_NE(st.error().find("shape entries"), std::string::npos);
}

TEST(Safetensors, RejectsByteCountOverflow) {
    const TempSafetensors file(
        R"({"w":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}})", {});
    const Result<Safetensors> st = Safetensors::open(file.path());
    ASSERT_FALSE(st.ok());
    EXPECT_NE(st.error().find("byte length is too large"), std::string::npos);
}

TEST(Safetensors, RejectsReshapeElementCountOverflow) {
    const TempSafetensors file(kHeader, two_tensor_data());
    const Result<Safetensors> st = Safetensors::open(file.path());
    ASSERT_TRUE(st.ok()) << st.error();
    const std::int64_t stored[] = {2, 3};
    const std::int64_t overflow[] = {4294967296, 4294967296};
    const auto result = st.value().load_fp32("w", stored, overflow);
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.error().find("output shape is too large"), std::string::npos);
}

TEST(Safetensors, MappedFileMoves) {
    const TempSafetensors file(kHeader, two_tensor_data());
    Result<MappedFile> a = MappedFile::open(file.path());
    ASSERT_TRUE(a.ok());
    const std::byte* p = a.value().bytes().data();
    MappedFile b = std::move(a).value();
    EXPECT_EQ(b.bytes().data(), p);  // same mapping, now owned by b
}

// The real checkpoint, when present: the header the Python reference reads.
TEST(Safetensors, RealCheckpoint) {
    const std::string dir = test::model_dir();
    BIBBITY_SKIP_UNLESS_EXISTS(dir);
    std::string path;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() == ".safetensors") {
            path = e.path().string();
        }
    }
    ASSERT_FALSE(path.empty()) << "no .safetensors file in " << dir;
    Result<Safetensors> st = Safetensors::open(path);
    ASSERT_TRUE(st.ok()) << st.error();
    EXPECT_EQ(st.value().tensors().size(), 488u);
    const TensorInfo* embed = st.value().find("model.language_model.embed_tokens.weight");
    ASSERT_NE(embed, nullptr);
    EXPECT_EQ(embed->dtype, DType::BF16);
    EXPECT_EQ(embed->shape, (std::vector<std::int64_t>{248320, 1024}));
    const TensorInfo* a_log = st.value().find("model.language_model.layers.0.linear_attn.A_log");
    ASSERT_NE(a_log, nullptr);
    EXPECT_EQ(a_log->dtype, DType::F32);  // the two F32 tensors per DeltaNet layer
}

}  // namespace
}  // namespace bibbity
