// mainline/kernels/ivb-q8_0-cols.h: one Q8_0 weight row against 1 to 4 quantized activation columns in one pass, for CPUs with AVX
// and no AVX2 (Ivy Bridge: noir's Xeon E5-2690 v2). FORK_GOALS.md, G3: the matmuls of a speculative verify step.
//
// Why: a verify step multiplies every weight matrix by 2 to 4 token columns. For Q8_0 weights llama.cpp hands that to
// llamafile's tinyBLAS_Q0_AVX, whose AVX-only tile (gemm<RM, RN>, 16 vector registers) recomputes |w| for every
// column, converts and scales every block's sums on its own, and for 3 columns makes two passes over the weights
// (a 4x2 tile for columns 0-1, then a 4x1 tile for column 2). On noir the weights stream from memory, so a second
// pass costs about as much as a token.
//
// What this does: one weight row at a time (one memory stream, the access pattern noir's prefetcher follows), all of
// its columns per pass. |w| is computed once per 16 bytes and shared by the columns; each column keeps the
// single-token routine's accumulator.
//
// Exactness: column j's result is bit-identical to llama.cpp's own single-token routine, ggml_vec_dot_q8_0_q8_0's
// `#elif defined(__AVX__)` branch, applied to that row and column (same accumulator lanes, same single-precision
// scale product, a multiply and an add, the same horizontal sum and scalar tail). So a verify step computes these
// matmuls exactly as plain decoding does. llamafile's tile does not: its sums differ in the last bits.
// bench/ivb/q8_0-cols-bench.cpp checks this, and measures it against both.
//
// Wired in by mainline/patches/0001-ivb-q8_0-cols.patch (ggml-cpu.c: mul_mat_one_chunk, and llamafile told to
// leave these matmuls alone), compiled only where __AVX__ and not __AVX2__. GGML_IVB=0 turns it off at run time.
//
// The includer defines IVB_FP16_TO_FP32(uint16_t) -> float (in llama.cpp: GGML_CPU_FP16_TO_FP32).
#pragma once

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#ifndef IVB_FP16_TO_FP32
#error "define IVB_FP16_TO_FP32 before including q8_0-cols.h"
#endif

#define IVB_COLS_MAX 4
#define IVB_COLS_INLINE static inline __attribute__((always_inline))

// llama.cpp's block_q8_0: an fp16 scale and 32 signed bytes, 34 bytes, no padding
typedef struct {
    uint16_t d;
    int8_t   qs[32];
} ivb_cols_block_q8_0;

IVB_COLS_INLINE float ivb_cols_hsum_float_8(const __m256 x) {   // the stock routine's hsum_float_8, step for step
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// out[j] = dot(x, y[j]) for j < nc (nc: 1 to IVB_COLS_MAX, a constant at the call). n: values (a multiple of 32).
IVB_COLS_INLINE void ivb_q8_0_row_cols_impl(int n, const void * vx, const void * const * vy, float * out, const int nc) {
    const int nb = n / 32;
    const ivb_cols_block_q8_0 * x = (const ivb_cols_block_q8_0 *) vx;
    const ivb_cols_block_q8_0 * y[IVB_COLS_MAX];
    __m256 acc[IVB_COLS_MAX];
    for (int j = 0; j < nc; j++) {
        y[j]   = (const ivb_cols_block_q8_0 *) vy[j];
        acc[j] = _mm256_setzero_ps();
    }
    const __m128i ones = _mm_set1_epi16(1);
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i w0 = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i w1 = _mm_loadu_si128((const __m128i *) x[ib].qs + 1);
        const __m128i w2 = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m128i w3 = _mm_loadu_si128((const __m128i *) x[ib + 1].qs + 1);
        const __m128i u0 = _mm_sign_epi8(w0, w0);   // |w|: once per row, for every column
        const __m128i u1 = _mm_sign_epi8(w1, w1);
        const __m128i u2 = _mm_sign_epi8(w2, w2);
        const __m128i u3 = _mm_sign_epi8(w3, w3);
        const float dx0 = IVB_FP16_TO_FP32(x[ib].d);
        const float dx1 = IVB_FP16_TO_FP32(x[ib + 1].d);
        for (int j = 0; j < nc; j++) {
            const ivb_cols_block_q8_0 * yj = y[j] + ib;
            const __m128i a0 = _mm_loadu_si128((const __m128i *) yj[0].qs);
            const __m128i a1 = _mm_loadu_si128((const __m128i *) yj[0].qs + 1);
            const __m128i a2 = _mm_loadu_si128((const __m128i *) yj[1].qs);
            const __m128i a3 = _mm_loadu_si128((const __m128i *) yj[1].qs + 1);
            const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(u0, _mm_sign_epi8(a0, w0)), ones);
            const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(u1, _mm_sign_epi8(a1, w1)), ones);
            const __m128i p2 = _mm_madd_epi16(_mm_maddubs_epi16(u2, _mm_sign_epi8(a2, w2)), ones);
            const __m128i p3 = _mm_madd_epi16(_mm_maddubs_epi16(u3, _mm_sign_epi8(a3, w3)), ones);
            const __m256 p = _mm256_cvtepi32_ps(
                _mm256_insertf128_si256(_mm256_castsi128_si256(_mm_add_epi32(p0, p1)), _mm_add_epi32(p2, p3), 1));
            const __m256 d = _mm256_set_m128(_mm_set1_ps(dx1 * IVB_FP16_TO_FP32(yj[1].d)),
                                             _mm_set1_ps(dx0 * IVB_FP16_TO_FP32(yj[0].d)));
            acc[j] = _mm256_add_ps(_mm256_mul_ps(d, p), acc[j]);
        }
    }
    for (int j = 0; j < nc; j++) {
        float sumf = ivb_cols_hsum_float_8(acc[j]);
        for (int b = ib; b < nb; ++b) {   // an odd last block, in scalar code as the stock routine does
            int sumi = 0;
            for (int t = 0; t < 32; t++) {
                sumi += x[b].qs[t] * y[j][b].qs[t];
            }
            sumf += sumi * (IVB_FP16_TO_FP32(x[b].d) * IVB_FP16_TO_FP32(y[j][b].d));
        }
        out[j] = sumf;
    }
}

// the entry point: nc is 1 to 4 at run time, each case compiled on its own
static inline void ivb_q8_0_row_cols(int n, const void * vx, const void * const * vy, float * out, int nc) {
    switch (nc) {
        case 1: ivb_q8_0_row_cols_impl(n, vx, vy, out, 1); break;
        case 2: ivb_q8_0_row_cols_impl(n, vx, vy, out, 2); break;
        case 3: ivb_q8_0_row_cols_impl(n, vx, vy, out, 3); break;
        case 4: ivb_q8_0_row_cols_impl(n, vx, vy, out, 4); break;
        default: break;
    }
}
