// mainline/kernels/ivb-q6_K-cols.h: one Q6_K weight row against 1 to 4 Q8_K activation columns in one pass, for CPUs
// with AVX and no AVX2 (Ivy Bridge: noir's Xeon E5-2690 v2). FORK_GOALS.md, G3: the matmuls of a speculative verify
// step whose weights are Q6_K (the output head, 0.42 GB, and the experts' down projection in blocks 16 to 39).
//
// Why: llamafile takes no K-quant matmuls on x86, so llama.cpp multiplies a Q6_K matrix by 2 to 7 token columns with
// its single-token routine, ggml_vec_dot_q6_K_q8_K, once per column. The weights come from memory once (16 rows are
// reused from cache for each column), but the routine's work on the weights is repeated for every column: putting
// each 6-bit value together from its low 4 and high 2 bits and expanding the 16 scales of a 256-value block, about
// two thirds of its instructions.
//
// What this does: for each 128 values of a weight row, that work is done once, and each column then only loads its
// activation bytes, multiplies (pmaddubsw), applies the shared scales (pmaddwd) and adds.
//
// Exactness: column j's result is bit-identical to ggml_vec_dot_q6_K_q8_K's `#elif defined __AVX__` branch for that
// row and column. Its integer sums are the same integers (int32, no overflow: weights 0 to 63 times bytes, times 8-bit
// scales), and the float part is the same: per block one float scale product y.d * x.d, a multiply and an add into
// the same accumulator lanes, the same horizontal sum. bench/ivb/q6_K-cols-bench.cpp checks this.
//
// The includer defines IVB_FP16_TO_FP32(uint16_t) -> float (in llama.cpp: GGML_CPU_FP16_TO_FP32).
#pragma once

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#ifndef IVB_FP16_TO_FP32
#error "define IVB_FP16_TO_FP32 before including ivb-q6_K-cols.h"
#endif

#define IVB_Q6K_COLS_MAX 4
#define IVB_Q6K_INLINE static inline __attribute__((always_inline))

// llama.cpp's block_q6_K (210 bytes) and block_q8_K (292 bytes), QK_K = 256
typedef struct {
    uint8_t  ql[128];     // low 4 bits
    uint8_t  qh[64];      // high 2 bits
    int8_t   scales[16];  // one per 16 values
    uint16_t d;           // fp16 block scale
} ivb_block_q6_K;
typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];    // sums of qs in groups of 16
} ivb_block_q8_K;

IVB_Q6K_INLINE float ivb_q6k_hsum_float_8(const __m256 x) {   // llama.cpp's hsum_float_8, step for step
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// the byte shuffle that broadcasts scale i into 8 lanes, as llama.cpp's get_scale_shuffle(i)
IVB_Q6K_INLINE __m128i ivb_q6k_scale_shuffle(int i) {
    return _mm_set_epi8(2 * i + 1, 2 * i + 1, 2 * i + 1, 2 * i + 1, 2 * i + 1, 2 * i + 1, 2 * i + 1, 2 * i + 1,
                        2 * i, 2 * i, 2 * i, 2 * i, 2 * i, 2 * i, 2 * i, 2 * i);
}

// out[j] = dot(x, y[j]) for j < nc (nc: 1 to IVB_Q6K_COLS_MAX, a constant at the call). n: values (a multiple of 256).
IVB_Q6K_INLINE void ivb_q6_K_row_cols_impl(int n, const void * vx, const void * const * vy, float * out, const int nc) {
    const int nb = n / 256;
    const ivb_block_q6_K * x = (const ivb_block_q6_K *) vx;
    const ivb_block_q8_K * y[IVB_Q6K_COLS_MAX];
    __m256 acc[IVB_Q6K_COLS_MAX];
    for (int j = 0; j < nc; j++) {
        y[j]   = (const ivb_block_q8_K *) vy[j];
        acc[j] = _mm256_setzero_ps();
    }
    const __m128i m3  = _mm_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);

    for (int i = 0; i < nb; ++i) {
        const float dx = IVB_FP16_TO_FP32(x[i].d);
        const uint8_t * q4 = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const __m128i scales      = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scales, 8));

        __m128i sumi_0[IVB_Q6K_COLS_MAX], sumi_1[IVB_Q6K_COLS_MAX];
        for (int c = 0; c < nc; c++) {
            sumi_0[c] = _mm_setzero_si128();
            sumi_1[c] = _mm_setzero_si128();
        }

        for (int jj = 0; jj < 2; ++jj) {   // two halves of 128 values: the weights and scales once, for every column
            const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i *) qh); qh += 16;
            const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i *) qh); qh += 16;
            const __m128i q4h_0 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4);
            const __m128i q4h_1 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4);
            const __m128i q4h_2 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(12)), 2);
            const __m128i q4h_3 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(12)), 2);
            const __m128i q4h_4 = _mm_and_si128(q4bitsH_0, _mm_set1_epi8(48));
            const __m128i q4h_5 = _mm_and_si128(q4bitsH_1, _mm_set1_epi8(48));
            const __m128i q4h_6 = _mm_srli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(-64)), 2);
            const __m128i q4h_7 = _mm_srli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(-64)), 2);
            const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i *) q4); q4 += 16;
            const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i *) q4); q4 += 16;
            const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i *) q4); q4 += 16;
            const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i *) q4); q4 += 16;
            // a quarter at a time (4 x 16 bytes of weights and their 4 scale vectors), so that what the columns share
            // fits in the 16 vector registers next to the columns' own sums. Integer sums: the order does not matter.
            for (int h = 0; h < 2; h++) {
                const __m128i lo0 = h ? _mm_srli_epi16(q4bits1_0, 4) : q4bits1_0;
                const __m128i lo1 = h ? _mm_srli_epi16(q4bits1_1, 4) : q4bits1_1;
                const __m128i lo2 = h ? _mm_srli_epi16(q4bits2_0, 4) : q4bits2_0;
                const __m128i lo3 = h ? _mm_srli_epi16(q4bits2_1, 4) : q4bits2_1;
                __m128i w[4];
                w[0] = _mm_or_si128(_mm_and_si128(lo0, m15), h ? q4h_4 : q4h_0);
                w[1] = _mm_or_si128(_mm_and_si128(lo1, m15), h ? q4h_5 : q4h_1);
                w[2] = _mm_or_si128(_mm_and_si128(lo2, m15), h ? q4h_6 : q4h_2);
                w[3] = _mm_or_si128(_mm_and_si128(lo3, m15), h ? q4h_7 : q4h_3);
                __m128i sc[4];
                for (int k = 0; k < 2; k++) {
                    const __m128i s = _mm_shuffle_epi8(scales, ivb_q6k_scale_shuffle(4 * jj + 2 * h + k));
                    sc[2 * k]     = _mm_cvtepi8_epi16(s);
                    sc[2 * k + 1] = _mm_cvtepi8_epi16(_mm_bsrli_si128(s, 8));
                }
                for (int c = 0; c < nc; c++) {
                    const int8_t * q8 = y[c][i].qs + 128 * jj + 64 * h;
                    const __m128i p0 = _mm_madd_epi16(sc[0], _mm_maddubs_epi16(w[0], _mm_loadu_si128((const __m128i *) q8)));
                    const __m128i p1 = _mm_madd_epi16(sc[1], _mm_maddubs_epi16(w[1], _mm_loadu_si128((const __m128i *) (q8 + 16))));
                    const __m128i p2 = _mm_madd_epi16(sc[2], _mm_maddubs_epi16(w[2], _mm_loadu_si128((const __m128i *) (q8 + 32))));
                    const __m128i p3 = _mm_madd_epi16(sc[3], _mm_maddubs_epi16(w[3], _mm_loadu_si128((const __m128i *) (q8 + 48))));
                    sumi_0[c] = _mm_add_epi32(sumi_0[c], _mm_add_epi32(p0, p2));
                    sumi_1[c] = _mm_add_epi32(sumi_1[c], _mm_add_epi32(p1, p3));
                }
            }
        }

        for (int c = 0; c < nc; c++) {   // the -32 offset of every weight, through the activation's group sums
            const __m128i q8sums_0   = _mm_loadu_si128((const __m128i *) y[c][i].bsums);
            const __m128i q8sums_1   = _mm_loadu_si128((const __m128i *) y[c][i].bsums + 1);
            const __m128i q8sclsub_0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
            const __m128i q8sclsub_1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);
            const __m128i s0 = _mm_sub_epi32(sumi_0[c], q8sclsub_0);
            const __m128i s1 = _mm_sub_epi32(sumi_1[c], q8sclsub_1);
            const __m256i sumi = _mm256_insertf128_si256(_mm256_castsi128_si256(s0), s1, 1);
            const float d = y[c][i].d * dx;
            acc[c] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi)), acc[c]);
        }
    }
    for (int c = 0; c < nc; c++) {
        out[c] = ivb_q6k_hsum_float_8(acc[c]);
    }
}

// the entry point: nc is 1 to 4 at run time, each case compiled on its own
static inline void ivb_q6_K_row_cols(int n, const void * vx, const void * const * vy, float * out, int nc) {
    switch (nc) {
        case 1: ivb_q6_K_row_cols_impl(n, vx, vy, out, 1); break;
        case 2: ivb_q6_K_row_cols_impl(n, vx, vy, out, 2); break;
        case 3: ivb_q6_K_row_cols_impl(n, vx, vy, out, 3); break;
        case 4: ivb_q6_K_row_cols_impl(n, vx, vy, out, 4); break;
        default: break;
    }
}
