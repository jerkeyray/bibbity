#include "loader/json.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

#include "runtime/check.h"

namespace bibbity::json {

// ---------------------------------------------------------------------------
// Value
// ---------------------------------------------------------------------------

Value Value::boolean(bool b) {
    Value v;
    v.kind_ = Kind::Bool;
    v.bool_ = b;
    return v;
}

Value Value::number(double n) {
    Value v;
    v.kind_ = Kind::Number;
    v.number_ = n;
    return v;
}

Value Value::string(std::string s) {
    Value v;
    v.kind_ = Kind::String;
    v.string_ = std::move(s);
    return v;
}

Value Value::array(std::vector<Value> items) {
    Value v;
    v.kind_ = Kind::Array;
    v.array_ = std::move(items);
    return v;
}

Value Value::object(std::vector<Member> members) {
    Value v;
    v.kind_ = Kind::Object;
    v.object_ = std::move(members);
    return v;
}

bool Value::as_bool() const {
    BIBBITY_CHECK(is_bool(), "json: not a bool");
    return bool_;
}

double Value::as_number() const {
    BIBBITY_CHECK(is_number(), "json: not a number");
    return number_;
}

const std::string& Value::as_string() const {
    BIBBITY_CHECK(is_string(), "json: not a string");
    return string_;
}

const std::vector<Value>& Value::as_array() const {
    BIBBITY_CHECK(is_array(), "json: not an array");
    return array_;
}

const std::vector<Member>& Value::as_object() const {
    BIBBITY_CHECK(is_object(), "json: not an object");
    return object_;
}

bool Value::is_integer() const {
    // 2^63 is exactly representable as a double; anything >= it doesn't fit in int64.
    constexpr double kLimit = 9223372036854775808.0;
    return is_number() && std::trunc(number_) == number_ && number_ >= -kLimit && number_ < kLimit;
}

std::int64_t Value::as_int64() const {
    BIBBITY_CHECK(is_integer(), "json: not an integer");
    return static_cast<std::int64_t>(number_);
}

const Value* Value::find(std::string_view key) const {
    if (!is_object()) {
        return nullptr;
    }
    for (const Member& m : object_) {
        if (m.key == key) {
            return &m.value;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Parser: recursive descent, one function per grammar rule.
// ---------------------------------------------------------------------------

namespace {

// Nesting limit. Each level is a C++ stack frame, so an untrusted file of "[[[[[..." would
// otherwise overflow the stack. Real configs nest about 4 deep.
constexpr int kMaxDepth = 64;

class Parser {
  public:
    explicit Parser(std::string_view text) : text_(text) {}

    Result<Value> document() {
        skip_ws();
        Result<Value> v = value(0);
        if (!v) {
            return v;
        }
        skip_ws();
        if (pos_ != text_.size()) {
            return fail("unexpected data after the end of the document");
        }
        return v;
    }

  private:
    std::string_view text_;
    std::size_t pos_ = 0;

    Error fail(std::string_view what) const {
        return err("json: ", std::string(what), " at offset ", std::to_string(pos_));
    }

    bool at_end() const { return pos_ >= text_.size(); }
    char peek() const { return text_[pos_]; }

    void skip_ws() {
        while (!at_end()) {
            const char c = peek();
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                break;
            }
            ++pos_;
        }
    }

    // Consume `word` (true, false, null) if it's next.
    bool literal(std::string_view word) {
        if (text_.substr(pos_, word.size()) == word) {
            pos_ += word.size();
            return true;
        }
        return false;
    }

    Result<Value> value(int depth) {
        if (depth > kMaxDepth) {
            return fail("nesting too deep");
        }
        if (at_end()) {
            return fail("expected a value, got end of input");
        }
        switch (peek()) {
            case '{':
                return object(depth);
            case '[':
                return array(depth);
            case '"': {
                Result<std::string> s = string();
                if (!s) {
                    return Error{s.error()};
                }
                return Value::string(std::move(s).value());
            }
            case 't':
                if (literal("true")) {
                    return Value::boolean(true);
                }
                break;
            case 'f':
                if (literal("false")) {
                    return Value::boolean(false);
                }
                break;
            case 'n':
                if (literal("null")) {
                    return Value();
                }
                break;
            default:
                if (peek() == '-' || (peek() >= '0' && peek() <= '9')) {
                    return number();
                }
        }
        return fail("expected a value");
    }

    Result<Value> object(int depth) {
        ++pos_;  // '{'
        std::vector<Member> members;
        skip_ws();
        if (!at_end() && peek() == '}') {
            ++pos_;
            return Value::object(std::move(members));
        }
        while (true) {
            skip_ws();
            if (at_end() || peek() != '"') {
                return fail("expected a string key");
            }
            Result<std::string> key = string();
            if (!key) {
                return Error{key.error()};
            }
            skip_ws();
            if (at_end() || peek() != ':') {
                return fail("expected ':'");
            }
            ++pos_;
            skip_ws();
            Result<Value> v = value(depth + 1);
            if (!v) {
                return v;
            }
            members.push_back(Member{std::move(key).value(), std::move(v).value()});
            skip_ws();
            if (at_end()) {
                return fail("unterminated object");
            }
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                return Value::object(std::move(members));
            }
            return fail("expected ',' or '}'");
        }
    }

    Result<Value> array(int depth) {
        ++pos_;  // '['
        std::vector<Value> items;
        skip_ws();
        if (!at_end() && peek() == ']') {
            ++pos_;
            return Value::array(std::move(items));
        }
        while (true) {
            skip_ws();
            Result<Value> v = value(depth + 1);
            if (!v) {
                return v;
            }
            items.push_back(std::move(v).value());
            skip_ws();
            if (at_end()) {
                return fail("unterminated array");
            }
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                return Value::array(std::move(items));
            }
            return fail("expected ',' or ']'");
        }
    }

    // Check the exact JSON number grammar first, then convert. from_chars alone would also
    // accept things JSON forbids (leading '+', "01", ".5", "1.", hex, "inf").
    //   -? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?
    Result<Value> number() {
        const std::size_t start = pos_;
        auto digit = [&] { return !at_end() && peek() >= '0' && peek() <= '9'; };
        if (!at_end() && peek() == '-') {
            ++pos_;
        }
        if (!digit()) {
            return fail("expected a digit");
        }
        if (peek() == '0') {
            ++pos_;
            if (digit()) {
                return fail("leading zeros are not allowed");
            }
        } else {
            while (digit()) {
                ++pos_;
            }
        }
        if (!at_end() && peek() == '.') {
            ++pos_;
            if (!digit()) {
                return fail("expected a digit after '.'");
            }
            while (digit()) {
                ++pos_;
            }
        }
        if (!at_end() && (peek() == 'e' || peek() == 'E')) {
            ++pos_;
            if (!at_end() && (peek() == '+' || peek() == '-')) {
                ++pos_;
            }
            if (!digit()) {
                return fail("expected a digit in the exponent");
            }
            while (digit()) {
                ++pos_;
            }
        }
        double out = 0.0;
        const char* first = text_.data() + start;
        const char* last = text_.data() + pos_;
        // from_chars: locale-independent (strtod would read "1,5" in some locales).
        const auto [ptr, ec] = std::from_chars(first, last, out);
        if (ec == std::errc::result_out_of_range) {
            return fail("number out of range");
        }
        if (ec != std::errc() || ptr != last) {
            return fail("bad number");
        }
        return Value::number(out);
    }

    // Four hex digits after "\u".
    std::optional<std::uint32_t> hex4() {
        if (pos_ + 4 > text_.size()) {
            return std::nullopt;
        }
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                return std::nullopt;
            }
        }
        return v;
    }

    // Append a Unicode code point as UTF-8 (1 to 4 bytes).
    static void put_utf8(std::string& out, std::uint32_t cp) {
        auto byte = [&](std::uint32_t b) { out.push_back(static_cast<char>(b)); };
        if (cp < 0x80) {
            byte(cp);
        } else if (cp < 0x800) {
            byte(0xC0 | (cp >> 6));
            byte(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            byte(0xE0 | (cp >> 12));
            byte(0x80 | ((cp >> 6) & 0x3F));
            byte(0x80 | (cp & 0x3F));
        } else {
            byte(0xF0 | (cp >> 18));
            byte(0x80 | ((cp >> 12) & 0x3F));
            byte(0x80 | ((cp >> 6) & 0x3F));
            byte(0x80 | (cp & 0x3F));
        }
    }

    Result<std::string> string() {
        ++pos_;  // opening quote
        std::string out;
        while (true) {
            if (at_end()) {
                return fail("unterminated string");
            }
            const char c = text_[pos_++];
            if (c == '"') {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                return fail("raw control character in string");
            }
            if (c != '\\') {
                out.push_back(c);  // UTF-8 bytes pass through unchanged
                continue;
            }
            if (at_end()) {
                return fail("unterminated escape");
            }
            const char e = text_[pos_++];
            switch (e) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    std::optional<std::uint32_t> cp = hex4();
                    if (!cp) {
                        return fail("bad \\u escape");
                    }
                    // Code points above U+FFFF are written as a surrogate pair:
                    // 😀 = U+1F600. High surrogate first, then low.
                    if (*cp >= 0xD800 && *cp <= 0xDBFF) {
                        if (text_.substr(pos_, 2) != "\\u") {
                            return fail("high surrogate without a low surrogate");
                        }
                        pos_ += 2;
                        std::optional<std::uint32_t> lo = hex4();
                        if (!lo || *lo < 0xDC00 || *lo > 0xDFFF) {
                            return fail("bad low surrogate");
                        }
                        *cp = 0x10000 + ((*cp - 0xD800) << 10) + (*lo - 0xDC00);
                    } else if (*cp >= 0xDC00 && *cp <= 0xDFFF) {
                        return fail("low surrogate without a high surrogate");
                    }
                    put_utf8(out, *cp);
                    break;
                }
                default:
                    return fail("unknown escape");
            }
        }
    }
};

}  // namespace

Result<Value> parse(std::string_view text) {
    return Parser(text).document();
}

}  // namespace bibbity::json
