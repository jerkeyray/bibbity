#include "loader/json.h"

#include <gtest/gtest.h>

#include <string>

namespace bibbity::json {
namespace {

Value ok(std::string_view text) {
    Result<Value> r = parse(text);
    EXPECT_TRUE(r.ok()) << (r.ok() ? "" : r.error()) << "\n  input: " << text;
    return r.ok() ? std::move(r).value() : Value();
}

std::string error_of(std::string_view text) {
    Result<Value> r = parse(text);
    EXPECT_FALSE(r.ok()) << "expected a parse error for: " << text;
    return r.ok() ? "" : r.error();
}

TEST(Json, Literals) {
    EXPECT_TRUE(ok("null").is_null());
    EXPECT_TRUE(ok("true").as_bool());
    EXPECT_FALSE(ok("false").as_bool());
    EXPECT_TRUE(ok("  \n\t true \r\n").as_bool());  // surrounding whitespace is fine
}

TEST(Json, Numbers) {
    EXPECT_EQ(ok("0").as_number(), 0.0);
    EXPECT_EQ(ok("-0").as_number(), 0.0);
    EXPECT_EQ(ok("42").as_int64(), 42);
    EXPECT_EQ(ok("-17").as_int64(), -17);
    EXPECT_EQ(ok("3.25").as_number(), 3.25);
    EXPECT_EQ(ok("1e-06").as_number(), 1e-6);  // config.json writes rms_norm_eps like this
    EXPECT_EQ(ok("1E7").as_number(), 1e7);
    EXPECT_EQ(ok("2.5e+3").as_number(), 2500.0);
    EXPECT_EQ(ok("10000000").as_int64(), 10000000);      // rope_theta
    EXPECT_EQ(ok("1746882752").as_int64(), 1746882752);  // a safetensors byte offset
    EXPECT_TRUE(ok("3").is_integer());
    EXPECT_FALSE(ok("3.5").is_integer());
}

TEST(Json, RejectsNonJsonNumbers) {
    for (const char* bad :
         {"01", "+1", ".5", "1.", "1e", "1e+", "-", "0x10", "Infinity", "NaN", "--1"}) {
        error_of(bad);
    }
    EXPECT_NE(error_of("1e999").find("out of range"), std::string::npos);
}

TEST(Json, Strings) {
    EXPECT_EQ(ok(R"("hello")").as_string(), "hello");
    EXPECT_EQ(ok(R"("")").as_string(), "");
    EXPECT_EQ(ok(R"("a\"b\\c\/d")").as_string(), "a\"b\\c/d");
    EXPECT_EQ(ok(R"("\b\f\n\r\t")").as_string(), "\b\f\n\r\t");
    EXPECT_EQ(ok(R"("Aé")").as_string(), "A\xC3\xA9");            // A, é (2-byte UTF-8)
    EXPECT_EQ(ok(R"("€")").as_string(), "\xE2\x82\xAC");          // € (3 bytes)
    EXPECT_EQ(ok(R"("😀")").as_string(), "\xF0\x9F\x98\x80");     // 😀 via surrogates
    EXPECT_EQ(ok("\"caf\xC3\xA9\"").as_string(), "caf\xC3\xA9");  // raw UTF-8 passes through
}

TEST(Json, RejectsBadStrings) {
    error_of(R"("abc)");       // unterminated
    error_of("\"a\nb\"");      // raw newline inside a string
    error_of(R"("\x")");       // unknown escape
    error_of(R"("\u12")");     // short \u
    error_of(R"("\uD83D")");   // high surrogate alone
    error_of(R"("\uDE00")");   // low surrogate alone
    error_of(R"("\uD83DA")");  // high surrogate + non-surrogate
}

TEST(Json, ArraysAndObjects) {
    const Value v = ok(R"({"a": [1, 2, {"b": null}], "c": {}, "d": []})");
    ASSERT_TRUE(v.is_object());
    ASSERT_EQ(v.as_object().size(), 3u);
    EXPECT_EQ(v.as_object()[0].key, "a");  // file order kept
    const Value* a = v.find("a");
    ASSERT_NE(a, nullptr);
    ASSERT_EQ(a->as_array().size(), 3u);
    EXPECT_EQ(a->as_array()[1].as_int64(), 2);
    EXPECT_TRUE(a->as_array()[2].find("b")->is_null());
    EXPECT_TRUE(v.find("c")->as_object().empty());
    EXPECT_TRUE(v.find("d")->as_array().empty());
    EXPECT_EQ(v.find("missing"), nullptr);
    EXPECT_EQ(a->find("x"), nullptr);  // find on a non-object is just "not found"
}

TEST(Json, RejectsMalformedStructure) {
    for (const char* bad : {"", "{", "[", "[1,]", "[1 2]", R"({"a"})", R"({"a":})", R"({a:1})",
                            R"({"a":1,})", "tru", "nul", "[1] 2", "{} {}"}) {
        error_of(bad);
    }
}

TEST(Json, ErrorNamesTheOffset) {
    const std::string e = error_of(R"({"a": 1, "b" 2})");
    EXPECT_NE(e.find("expected ':'"), std::string::npos) << e;
    EXPECT_NE(e.find("offset 13"), std::string::npos) << e;
}

TEST(Json, NestingLimitStopsStackOverflow) {
    std::string deep(10000, '[');
    deep += std::string(10000, ']');
    EXPECT_NE(error_of(deep).find("nesting too deep"), std::string::npos);
    std::string fine(30, '[');
    fine += std::string(30, ']');
    ok(fine);
}

// A safetensors header entry, the shape the loader reads.
TEST(Json, SafetensorsHeaderEntry) {
    const Value v = ok(R"({"__metadata__":{"format":"pt"},
        "model.language_model.norm.weight":{"dtype":"BF16","shape":[1024],
            "data_offsets":[1504789184,1504791232]}})");
    const Value* t = v.find("model.language_model.norm.weight");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->find("dtype")->as_string(), "BF16");
    EXPECT_EQ(t->find("shape")->as_array()[0].as_int64(), 1024);
    EXPECT_EQ(t->find("data_offsets")->as_array()[1].as_int64(), 1504791232);
}

}  // namespace
}  // namespace bibbity::json
