#include "loader/npy.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace bibbity {
namespace {

class TempNpy {
  public:
    explicit TempNpy(std::string_view shape) {
        path_ = (std::filesystem::temp_directory_path() /
                 ("bibbity_npy_" + std::to_string(::getpid()) + "_" +
                  std::to_string(reinterpret_cast<std::uintptr_t>(this)) + ".npy"))
                    .string();
        std::string header = "{'descr': '<i4', 'fortran_order': False, 'shape': (";
        header += shape;
        header += "), }";
        // Version 1 stores a little-endian 16-bit header length after the magic and version.
        header.append(63 - (10 + header.size()) % 64, ' ');
        header += '\n';
        const char len[] = {static_cast<char>(header.size() & 0xff),
                            static_cast<char>(header.size() >> 8)};
        std::ofstream f(path_, std::ios::binary);
        f.write("\x93NUMPY\x01\x00", 8);
        f.write(len, 2);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        f.write("\x2a\x00\x00\x00", 4);
    }
    ~TempNpy() { std::filesystem::remove(path_); }
    const std::string& path() const { return path_; }

  private:
    std::string path_;
};

TEST(Npy, LoadsOneInt32) {
    const TempNpy file("1,");
    const auto result = load_npy_i32(file.path());
    ASSERT_TRUE(result.ok()) << result.error();
    EXPECT_EQ(result.value(), (std::vector<std::int32_t>{42}));
}

TEST(Npy, RejectsDimensionOneAboveInt64Max) {
    const TempNpy file("9223372036854775808,");
    const auto result = load_npy_i32(file.path());
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.error().find("shape dimension is too large"), std::string::npos);
}

TEST(Npy, RejectsManyDigitDimension) {
    const TempNpy file("1000000000000000000000000000000,");
    const auto result = load_npy_i32(file.path());
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.error().find("shape dimension is too large"), std::string::npos);
}

TEST(Npy, RejectsElementCountOverflow) {
    const TempNpy file("4294967296, 4294967296");
    const auto result = load_npy_i32(file.path());
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.error().find("shape is too large"), std::string::npos);
}

TEST(Npy, RejectsByteCountOverflow) {
    // This shape's byte count would wrap to the four bytes of data in the file.
    const TempNpy file("4611686018427387905,");
    const auto result = load_npy_i32(file.path());
    ASSERT_FALSE(result.ok());
    EXPECT_NE(result.error().find("data size is too large"), std::string::npos);
}

}  // namespace
}  // namespace bibbity
