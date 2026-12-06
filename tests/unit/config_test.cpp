#include "loader/config.h"

#include <gtest/gtest.h>

#include <string>

#include "test_paths.h"

namespace bibbity {
namespace {

// The real Qwen3.5-0.8B text config, trimmed to what the parser reads.
constexpr const char* kConfig = R"({
  "tie_word_embeddings": true,
  "text_config": {
    "hidden_size": 1024, "intermediate_size": 3584, "vocab_size": 248320,
    "num_hidden_layers": 4, "rms_norm_eps": 1e-06,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
    "linear_num_key_heads": 16, "linear_num_value_heads": 16,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25}
  }
})";

TEST(Config, ParsesEveryField) {
    Result<ModelConfig> r = parse_config(kConfig);
    ASSERT_TRUE(r.ok()) << r.error();
    const ModelConfig& c = r.value();
    EXPECT_EQ(c.hidden, 1024);
    EXPECT_EQ(c.intermediate, 3584);
    EXPECT_EQ(c.vocab, 248320);
    EXPECT_FLOAT_EQ(c.rms_eps, 1e-6f);
    ASSERT_EQ(c.n_layers(), 4);
    EXPECT_EQ(c.layers[0], LayerType::DeltaNet);
    EXPECT_EQ(c.layers[3], LayerType::Attention);
    EXPECT_EQ(c.n_heads, 8);
    EXPECT_EQ(c.n_kv_heads, 2);
    EXPECT_EQ(c.head_dim, 256);
    EXPECT_EQ(c.rotary_dim, 64);  // 256 * 0.25
    EXPECT_EQ(c.rope_theta, 1e7);
    EXPECT_EQ(c.lin_qkv_dim(), 6144);
    EXPECT_EQ(c.q_proj_rows(), 4096);
}

std::string with(std::string text, const std::string& from, const std::string& to) {
    const auto pos = text.find(from);
    EXPECT_NE(pos, std::string::npos) << from;
    return text.replace(pos, from.size(), to);
}

TEST(Config, MissingKeyIsNamed) {
    const Result<ModelConfig> r = parse_config(with(kConfig, R"("head_dim": 256,)", ""));
    ASSERT_FALSE(r.ok());
    EXPECT_NE(r.error().find("\"head_dim\""), std::string::npos) << r.error();
}

TEST(Config, RejectsBadValues) {
    EXPECT_FALSE(
        parse_config(with(kConfig, R"("num_hidden_layers": 4)", R"("num_hidden_layers": 5)")).ok());
    EXPECT_FALSE(parse_config(with(kConfig, R"("full_attention")", R"("mamba")")).ok());
    EXPECT_FALSE(parse_config(with(kConfig, R"("tie_word_embeddings": true)",
                                   R"("tie_word_embeddings": false)"))
                     .ok());
    EXPECT_FALSE(
        parse_config(with(kConfig, R"("hidden_size": 1024)", R"("hidden_size": "1024")")).ok());
    EXPECT_FALSE(parse_config(with(kConfig, "0.25", "0.3")).ok());  // 76.8 rotary dims
    EXPECT_FALSE(parse_config("{not json").ok());
}

// The real file, when it's there.
TEST(Config, RealModelConfig) {
    const std::string dir = test::model_dir();
    BIBBITY_SKIP_UNLESS_EXISTS(dir + "/config.json");
    const Result<ModelConfig> r = load_config(dir);
    ASSERT_TRUE(r.ok()) << r.error();
    EXPECT_EQ(r.value().n_layers(), 24);
    int attention = 0;
    for (LayerType t : r.value().layers) {
        attention += t == LayerType::Attention ? 1 : 0;
    }
    EXPECT_EQ(attention, 6);
    EXPECT_EQ(r.value().layers[3], LayerType::Attention);  // [3, 7, 11, 15, 19, 23]
    EXPECT_EQ(r.value().rotary_dim, 64);
}

TEST(Config, MissingFileIsAnError) {
    const Result<ModelConfig> r = load_config("/nonexistent/dir");
    ASSERT_FALSE(r.ok());
    EXPECT_NE(r.error().find("cannot open"), std::string::npos);
}

}  // namespace
}  // namespace bibbity
