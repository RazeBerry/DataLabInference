#pragma once

#include <arm_neon.h>

#include <algorithm>

// Index of the first maximum, bit-for-bit equivalent to:
//
//     int best = 0; float best_v = x[0];
//     for (int i = 1; i < n; ++i) if (x[i] > best_v) { best_v = x[i]; best = i; }
//
// Maxima are taken with compare-and-select rather than FMAX/FMAXNM: a NaN never compares greater, so it
// is skipped exactly as the loop skips it (FMAX propagates NaN, FMAXNM still propagates signalling NaN).
// Requires n >= 1 and strict IEEE comparisons (do not build with -ffast-math).
static inline int argmax_logits_neon(const float * x, int n) {
    constexpr int kLanes = 32;   // 8 registers: enough independent chains to hide compare+select latency
    constexpr int kBlock = 1024; // rescanned once at the end to turn the maximum into an index

    float best_v = x[0];
    if (best_v != best_v) return 0; // nothing compares greater than a leading NaN

    auto keep_greater = [](float32x4_t acc, float32x4_t v) { return vbslq_f32(vcgtq_f32(v, acc), v, acc); };

    int best_block = 0;
    for (int b = 0; b < n; b += kBlock) {
        const int end = std::min(b + kBlock, n);
        float32x4_t acc[8];
        for (auto & a : acc) a = vdupq_n_f32(best_v);

        int i = b;
        for (; i + kLanes <= end; i += kLanes) {
            const float32x4x4_t lo = vld1q_f32_x4(x + i);
            const float32x4x4_t hi = vld1q_f32_x4(x + i + 16);
            for (int k = 0; k < 4; ++k) {
                acc[k]     = keep_greater(acc[k], lo.val[k]);
                acc[k + 4] = keep_greater(acc[k + 4], hi.val[k]);
            }
        }
        for (int k = 1; k < 8; ++k) acc[0] = keep_greater(acc[0], acc[k]);
        // No lane can hold NaN here, so the across-vector maximum is exact.
        float block_v = vmaxvq_f32(acc[0]);
        for (; i < end; ++i) {
            if (x[i] > block_v) block_v = x[i];
        }

        if (block_v > best_v) {
            best_v = block_v;
            best_block = b;
        }
    }

    // best_v is present in best_block and in no earlier block, so the first match is the first maximum.
    int i = best_block;
    while (!(x[i] == best_v)) ++i;
    return i;
}
