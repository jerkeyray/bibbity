#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "op_fixtures.h"
#include "op_test_util.h"
#include "ops/ops.h"
#include "sample/rng.h"

namespace bibbity {
namespace {

namespace fx = fixtures;
using test::all_close;
using test::from_array;

// ---- embedding ----

TEST(OpsModel, EmbeddingCopiesRowsExactly) {
    namespace c = fx::embedding;
    const Tensor table = from_array(c::table, {c::vocab, c::hidden});
    Tensor out({c::n_ids, c::hidden});
    ops::embedding(table.view(), c::ids, out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, 0.0f, 0.0f));  // a copy: bit for bit
}

TEST(OpsModelDeathTest, EmbeddingRejectsBadIds) {
    const Tensor table({4, 8});
    Tensor out({1, 8});
    const std::int32_t too_big[] = {4};
    const std::int32_t negative[] = {-1};
    EXPECT_DEATH(ops::embedding(table.view(), too_big, out.view()), "token id out of range");
    EXPECT_DEATH(ops::embedding(table.view(), negative, out.view()), "token id out of range");
}

// ---- RoPE ----

TEST(OpsModel, RopeMatchesNumpy) {
    namespace c = fx::rope;
    Tensor x = from_array(c::x, {c::seq, c::heads, c::head_dim});
    ops::rope(x.view(), c::positions, c::rotary_dim, c::theta);
    // One rotation: a float multiply-add pair per output. A few ulps.
    EXPECT_TRUE(all_close(x.view(), c::out, 1e-6f, 1e-6f));
}

TEST(OpsModel, RopePositionZeroIsIdentity) {
    namespace c = fx::rope;
    Tensor x = from_array(c::x, {c::seq, c::heads, c::head_dim});
    const std::vector<std::int64_t> zeros(static_cast<std::size_t>(c::seq), 0);
    ops::rope(x.view(), zeros, c::rotary_dim, c::theta);
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_EQ(x.data()[i], c::x[i]);  // cos 0 = 1, sin 0 = 0: exact
    }
}

TEST(OpsModel, RopeLeavesPassThroughDimsAlone) {
    namespace c = fx::rope;
    Tensor x = from_array(c::x, {c::seq, c::heads, c::head_dim});
    ops::rope(x.view(), c::positions, c::rotary_dim, c::theta);
    for (std::int64_t row = 0; row < c::seq * c::heads; ++row) {
        for (std::int64_t d = c::rotary_dim; d < c::head_dim; ++d) {
            const std::int64_t i = row * c::head_dim + d;
            EXPECT_EQ(x.data()[i], c::x[i]) << "row " << row << " dim " << d;
        }
    }
}

// A rotation keeps length: x1² + x2² is the same before and after, for every pair.
TEST(OpsModel, RopePreservesPairLength) {
    namespace c = fx::rope;
    Tensor x = from_array(c::x, {c::seq, c::heads, c::head_dim});
    ops::rope(x.view(), c::positions, c::rotary_dim, c::theta);
    const std::int64_t half = c::rotary_dim / 2;
    for (std::int64_t row = 0; row < c::seq * c::heads; ++row) {
        for (std::int64_t i = 0; i < half; ++i) {
            const std::int64_t a = row * c::head_dim + i;
            const std::int64_t b = a + half;
            const double before = double(c::x[a]) * c::x[a] + double(c::x[b]) * c::x[b];
            const double after =
                double(x.data()[a]) * x.data()[a] + double(x.data()[b]) * x.data()[b];
            EXPECT_NEAR(after, before, 1e-5 * (1.0 + before));
        }
    }
}

// ---- causal depthwise conv1d ----

TEST(OpsModel, Conv1dMatchesNumpy) {
    namespace c = fx::conv1d;
    const Tensor x = from_array(c::x, {c::seq, c::channels});
    const Tensor w = from_array(c::w, {c::channels, c::kernel});
    Tensor out({c::seq, c::channels});
    ops::conv1d_causal(x.view(), w.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, 1e-6f, 1e-6f));
}

// Causal: changing the input at time t must not change any output before t.
TEST(OpsModel, Conv1dNeverLooksAhead) {
    namespace c = fx::conv1d;
    Tensor x = from_array(c::x, {c::seq, c::channels});
    const Tensor w = from_array(c::w, {c::channels, c::kernel});
    Tensor before({c::seq, c::channels});
    ops::conv1d_causal(x.view(), w.view(), before.view());

    const std::int64_t t_changed = 5;
    for (std::int64_t ch = 0; ch < c::channels; ++ch) {
        x.data()[t_changed * c::channels + ch] += 100.0f;
    }
    Tensor after({c::seq, c::channels});
    ops::conv1d_causal(x.view(), w.view(), after.view());
    for (std::int64_t i = 0; i < t_changed * c::channels; ++i) {
        EXPECT_EQ(after.data()[i], before.data()[i]) << "output " << i << " saw the future";
    }
    EXPECT_NE(after.data()[t_changed * c::channels], before.data()[t_changed * c::channels]);
}

// Depthwise: a 1 at tap K-1 (the current step) and 0 elsewhere passes x straight through.
TEST(OpsModel, Conv1dIdentityFilter) {
    namespace c = fx::conv1d;
    const Tensor x = from_array(c::x, {c::seq, c::channels});
    Tensor w = Tensor::zeros({c::channels, c::kernel});
    for (std::int64_t ch = 0; ch < c::channels; ++ch) {
        w.data()[ch * c::kernel + (c::kernel - 1)] = 1.0f;
    }
    Tensor out({c::seq, c::channels});
    ops::conv1d_causal(x.view(), w.view(), out.view());
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_EQ(out.data()[i], x.data()[i]);
    }
}

TEST(OpsModelDeathTest, Conv1dRejectsInPlace) {
    Tensor x({9, 6});
    const Tensor w({6, 4});
    EXPECT_DEATH(ops::conv1d_causal(x.view(), w.view(), x.view()), "must not overlap");
}


// The tail conv is the reference conv without its first K-1 rows: row t must equal row
// K-1+t of conv1d_causal bit for bit. 6150 channels leaves a scalar tail after the 4-wide
// loop; kernel 3 takes the scalar path entirely.
TEST(OpsModel, Conv1dTailEqualsReferenceRows) {
    Rng rng(31);
    for (const std::int64_t kernel : {4, 3}) {
        for (const std::int64_t seq : {1, 2, 7}) {
            SCOPED_TRACE(::testing::Message() << "kernel " << kernel << ", T " << seq);
            const std::int64_t channels = 6150;
            Tensor x({kernel - 1 + seq, channels});
            Tensor w({channels, kernel});
            for (std::int64_t i = 0; i < x.numel(); ++i) {
                x.data()[i] = static_cast<float>(rng.uniform() * 2 - 1);
            }
            for (std::int64_t i = 0; i < w.numel(); ++i) {
                w.data()[i] = static_cast<float>(rng.uniform() * 2 - 1);
            }
            Tensor full({kernel - 1 + seq, channels});
            ops::conv1d_causal(x.view(), w.view(), full.view());
            Tensor tail({seq, channels});
            ops::conv1d_causal_tail(x.view(), w.view(), tail.view());
            for (std::int64_t i = 0; i < tail.numel(); ++i) {
                ASSERT_EQ(std::memcmp(tail.data() + i, full.data() + (kernel - 1) * channels + i,
                                      sizeof(float)),
                          0)
                    << "element " << i;
            }
        }
    }
}

}  // namespace
}  // namespace bibbity
