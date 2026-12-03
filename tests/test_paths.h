#pragma once

// Where tests find the model and golden dumps. Both are gitignored, so on a clean clone
// they're absent: tests that need them call skip_unless_present(), which skips with a
// clear message (a clean clone stays green), unless BIBBITY_REQUIRE_GOLDEN=1, which turns the skip
// into a failure (scripts/check_all.sh sets it, so local regressions can't hide as skips).

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace bibbity::test {

inline std::string model_dir() {
    if (const char* env = std::getenv("BIBBITY_MODEL_DIR")) {
        return env;
    }
    return std::string(BIBBITY_SOURCE_DIR) + "/models/Qwen3.5-0.8B";
}

inline std::string golden_dir() {
    return std::string(BIBBITY_SOURCE_DIR) + "/golden";
}

inline bool golden_required() {
    const char* env = std::getenv("BIBBITY_REQUIRE_GOLDEN");
    return env != nullptr && std::string(env) == "1";
}

// True if `path` exists. Otherwise skips the test (or fails it when golden is required).
#define BIBBITY_SKIP_UNLESS_EXISTS(path)                                                       \
    do {                                                                                       \
        if (!std::filesystem::exists(path)) {                                                  \
            if (::bibbity::test::golden_required()) {                                          \
                FAIL() << (path) << " is missing and BIBBITY_REQUIRE_GOLDEN=1";                \
            }                                                                                  \
            GTEST_SKIP() << (path) << " not found (gitignored; see docs/setup.md). Skipping."; \
        }                                                                                      \
    } while (0)

}  // namespace bibbity::test
