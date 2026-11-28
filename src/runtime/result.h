#pragma once

// Result<T>: either a value or an error message. For failures caused by the outside world
// (a missing file, a malformed header, a wrong shape in a checkpoint: FR-4), where the
// caller should print a clear message, not crash. Programmer bugs still use BIBBITY_CHECK.
//
//     Result<ModelConfig> cfg = load_config(path);
//     if (!cfg) { std::fprintf(stderr, "%s\n", cfg.error().c_str()); return 1; }
//     use(cfg.value());
//
// C++23 has std::expected for this; we're on C++20, so this is the small version.

#include <string>
#include <utility>
#include <variant>

#include "runtime/check.h"

namespace bibbity {

struct Error {
    std::string message;
};

// Build an Error from pieces: err("tensor ", name, " has shape ", s).
template <typename... Parts>
Error err(Parts&&... parts) {
    std::string msg;
    (msg += ... += std::string(std::forward<Parts>(parts)));
    return Error{std::move(msg)};
}

template <typename T>
class [[nodiscard]] Result {
  public:
    Result(T value) : v_(std::move(value)) {}  // NOLINT: implicit on purpose, `return value;`
    Result(Error e) : v_(std::move(e)) {}      // NOLINT: implicit on purpose, `return err(...);`

    explicit operator bool() const { return std::holds_alternative<T>(v_); }
    bool ok() const { return std::holds_alternative<T>(v_); }

    T& value() & {
        BIBBITY_CHECK(ok(), "Result::value() on an error");
        return std::get<T>(v_);
    }
    const T& value() const& {
        BIBBITY_CHECK(ok(), "Result::value() on an error");
        return std::get<T>(v_);
    }
    T&& value() && {
        BIBBITY_CHECK(ok(), "Result::value() on an error");
        return std::get<T>(std::move(v_));
    }

    const std::string& error() const {
        BIBBITY_CHECK(!ok(), "Result::error() on a value");
        return std::get<Error>(v_).message;
    }

  private:
    std::variant<T, Error> v_;
};

}  // namespace bibbity
