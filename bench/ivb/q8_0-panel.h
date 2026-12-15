// bench/ivb/q8_0-panel.h: a Q8_0 x Q8_0 row-panel kernel for CPUs with AVX and no AVX2 (Ivy Bridge), measured on
// noir and NOT used by the engine. It is kept, with bench/ivb/q8_0-panel-bench.c, as the measurement behind a G2
// decision in FORK_GOALS.md ("Kernels tried"): on noir, llama.cpp's own Q8_0 routine already reads weights at 95 % of
// the memory system's speed with 10 threads, and this kernel reads them 10 to 25 % slower than that.
//
// What it was meant to replace: llama.cpp's ggml_vec_dot_q8_0_q8_0, `#elif defined(__AVX__)` branch (ggml/src/
// ggml-cpu/arch/x86/quants.c), which is called once per weight row and reloads the activation for every row.
//
// What it does: `panel` rows per pass. The activation's 64 bytes and its two scales for a pair of blocks are loaded and
// converted once and used by every row of the panel. On one core with the weights in cache that is up to 24 % faster
// (noir, 8 rows, |a| shared). From memory it is slower: the panel's rows are adjacent, so it reads several streams
// inside one 4 KiB page, and the hardware prefetcher follows one forward stream per page. Software prefetch
// (`pf` blocks ahead) gets part of that back, not all of it.
//
// Exactness: each row's result is bit-identical to llama.cpp's own AVX routine, not only to a reference with the same
// summation order. Each row keeps the stock routine's accumulator (lanes 0-3: even blocks, lanes 4-7: odd blocks),
// multiplies the converted block sums by the same single-precision scale product, and adds with a separate multiply
// and add (there is no FMA on this CPU), then reduces with the same horizontal sum and scalar tail.
//
// Two ways to form the signed byte products with pmaddubsw (unsigned x signed):
//   abs_y 0  |w| * sign(a, w): the stock routine's roles. Exact for every weight; needs the activation in [-127, 127],
//            which quantize_row_q8_0 guarantees.
//   abs_y 1  |a| * sign(w, a): |a| is computed once per block for the whole panel, one sign instruction less per 16
//            bytes per row. Exact only if no weight byte is -128. llama.cpp's quantizer never writes -128 (it scales
//            by max|x| / 127), but a file quantized elsewhere could.
//
// The includer defines IVB_FP16_TO_FP32(uint16_t) -> float; any exact conversion gives the same bits.
#pragma once

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#ifndef IVB_FP16_TO_FP32
#error "define IVB_FP16_TO_FP32 before including q8_0-panel.h"
#endif
#define IVB_Q8_0_PANEL_MAX 8
#define IVB_INLINE static inline __attribute__((always_inline))

// llama.cpp's block_q8_0: an fp16 scale and 32 signed bytes, 34 bytes, no padding
typedef struct {
    uint16_t d;
    int8_t   qs[32];
} ivb_block_q8_0;
_Static_assert(sizeof(ivb_block_q8_0) == 34, "block_q8_0 is 34 bytes");

// the stock routine's hsum_float_8, step for step
IVB_INLINE float ivb_hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// one row, one pair of blocks: acc += [d0 x4 | d1 x4] * float([block 0 sums | block 1 sums])
// a[0..3] is the activation pair, with abs_y a[4..7] its absolute values; dy0/dy1 its scales
IVB_INLINE __m256 ivb_q8_0_pair(const ivb_block_q8_0 * x, const __m128i a[8], float dy0, float dy1, __m256 acc,
                                const int abs_y) {
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i w0 = _mm_loadu_si128((const __m128i *) x[0].qs);
    const __m128i w1 = _mm_loadu_si128((const __m128i *) x[0].qs + 1);
    const __m128i w2 = _mm_loadu_si128((const __m128i *) x[1].qs);
    const __m128i w3 = _mm_loadu_si128((const __m128i *) x[1].qs + 1);
    __m128i p0, p1, p2, p3;
    if (abs_y) {
        p0 = _mm_madd_epi16(_mm_maddubs_epi16(a[4], _mm_sign_epi8(w0, a[0])), ones);
        p1 = _mm_madd_epi16(_mm_maddubs_epi16(a[5], _mm_sign_epi8(w1, a[1])), ones);
        p2 = _mm_madd_epi16(_mm_maddubs_epi16(a[6], _mm_sign_epi8(w2, a[2])), ones);
        p3 = _mm_madd_epi16(_mm_maddubs_epi16(a[7], _mm_sign_epi8(w3, a[3])), ones);
    } else {
        p0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(w0, w0), _mm_sign_epi8(a[0], w0)), ones);
        p1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(w1, w1), _mm_sign_epi8(a[1], w1)), ones);
        p2 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(w2, w2), _mm_sign_epi8(a[2], w2)), ones);
        p3 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(w3, w3), _mm_sign_epi8(a[3], w3)), ones);
    }
    const __m128i s01 = _mm_add_epi32(p0, p1);
    const __m128i s23 = _mm_add_epi32(p2, p3);
    const __m256  p   = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(s01), s23, 1));
    const __m256  d   = _mm256_set_m128(_mm_set1_ps(IVB_FP16_TO_FP32(x[1].d) * dy1),
                                        _mm_set1_ps(IVB_FP16_TO_FP32(x[0].d) * dy0));
    return _mm256_add_ps(_mm256_mul_ps(d, p), acc);
}

// the stock routine's end: horizontal sum, then an odd last block in scalar code
IVB_INLINE float ivb_q8_0_finish(__m256 acc, const ivb_block_q8_0 * x, const ivb_block_q8_0 * y, int ib, int nb) {
    float sumf = ivb_hsum_float_8(acc);
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) {
            sumi += x[ib].qs[j] * y[ib].qs[j];
        }
        sumf += sumi * (IVB_FP16_TO_FP32(x[ib].d) * IVB_FP16_TO_FP32(y[ib].d));
    }
    return sumf;
}

IVB_INLINE void ivb_q8_0_load_act(const ivb_block_q8_0 * y, __m128i a[8], const int abs_y) {
    a[0] = _mm_loadu_si128((const __m128i *) y[0].qs);
    a[1] = _mm_loadu_si128((const __m128i *) y[0].qs + 1);
    a[2] = _mm_loadu_si128((const __m128i *) y[1].qs);
    a[3] = _mm_loadu_si128((const __m128i *) y[1].qs + 1);
    if (abs_y) {
        for (int k = 0; k < 4; k++) {
            a[4 + k] = _mm_abs_epi8(a[k]);
        }
    }
}

// s[r] = dot(row r of x, y) for r < nr. n: values per row (a multiple of 32). bx: bytes from one weight row to the
// next. vy: one quantized activation column of n values. panel: rows per pass (1 to IVB_Q8_0_PANEL_MAX). pf: blocks
// ahead to prefetch in each row (0: none; a prefetch past the end of the weights does not fault).
IVB_INLINE void ivb_q8_0_rows_impl(int n, float * s, const void * vx, size_t bx, const void * vy, int nr,
                                   const int panel, const int abs_y, const int pf) {
    const int nb = n / 32;
    const ivb_block_q8_0 * y = (const ivb_block_q8_0 *) vy;
    const char * base = (const char *) vx;
    int r = 0;
    for (; r + panel <= nr; r += panel) {
        const ivb_block_q8_0 * x[IVB_Q8_0_PANEL_MAX];
        __m256 acc[IVB_Q8_0_PANEL_MAX];
        for (int k = 0; k < panel; k++) {
            x[k]   = (const ivb_block_q8_0 *) (base + (size_t) (r + k) * bx);
            acc[k] = _mm256_setzero_ps();
        }
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            __m128i a[8];
            ivb_q8_0_load_act(y + ib, a, abs_y);
            const float dy0 = IVB_FP16_TO_FP32(y[ib].d);
            const float dy1 = IVB_FP16_TO_FP32(y[ib + 1].d);
            if (pf) {
                for (int k = 0; k < panel; k++) {
                    _mm_prefetch((const char *) (x[k] + ib + pf), _MM_HINT_T0);
                }
            }
            for (int k = 0; k < panel; k++) {
                acc[k] = ivb_q8_0_pair(x[k] + ib, a, dy0, dy1, acc[k], abs_y);
            }
        }
        for (int k = 0; k < panel; k++) {
            s[r + k] = ivb_q8_0_finish(acc[k], x[k], y, ib, nb);
        }
    }
    for (; r < nr; r++) {   // the rows left over: one at a time, the same arithmetic
        const ivb_block_q8_0 * x = (const ivb_block_q8_0 *) (base + (size_t) r * bx);
        __m256 acc = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            __m128i a[8];
            ivb_q8_0_load_act(y + ib, a, abs_y);
            acc = ivb_q8_0_pair(x + ib, a, IVB_FP16_TO_FP32(y[ib].d), IVB_FP16_TO_FP32(y[ib + 1].d), acc, abs_y);
        }
        s[r] = ivb_q8_0_finish(acc, x, y, ib, nb);
    }
}
