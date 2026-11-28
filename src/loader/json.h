#pragma once

// A small JSON parser (RFC 8259) for config.json and the safetensors header.
//
// Parses the whole document into a tree of Values. Objects keep their keys in file order;
// lookup is a linear scan, fine for the few hundred keys we read (callers that look up
// many names build their own index). Numbers are stored as double: every integer we read
// (shapes, byte offsets < 2 GB) is far below 2^53, so it's exact.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/result.h"

namespace bibbity::json {

struct Member;  // {key, value}, defined after Value

class Value {
  public:
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Value() = default;  // null
    static Value boolean(bool b);
    static Value number(double n);
    static Value string(std::string s);
    static Value array(std::vector<Value> items);
    static Value object(std::vector<Member> members);

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }
    bool is_bool() const { return kind_ == Kind::Bool; }
    bool is_number() const { return kind_ == Kind::Number; }
    bool is_string() const { return kind_ == Kind::String; }
    bool is_array() const { return kind_ == Kind::Array; }
    bool is_object() const { return kind_ == Kind::Object; }

    // Accessors abort if the kind is wrong: check is_*() first when the input is untrusted.
    bool as_bool() const;
    double as_number() const;
    const std::string& as_string() const;
    const std::vector<Value>& as_array() const;
    const std::vector<Member>& as_object() const;

    // True if this is a number with no fractional part that fits in int64.
    bool is_integer() const;
    std::int64_t as_int64() const;

    // Object lookup: the first member with this key, or nullptr (also if not an object).
    const Value* find(std::string_view key) const;

  private:
    Kind kind_ = Kind::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Value> array_;
    std::vector<Member> object_;  // vector allows an incomplete element type (C++17)
};

struct Member {
    std::string key;
    Value value;
};

// Parse a whole document. Anything after the top-level value other than whitespace is an
// error. Errors name the byte offset: "json: expected ':' at offset 1234".
Result<Value> parse(std::string_view text);

}  // namespace bibbity::json
