// bench/ivb/q8_0-cols-bench.cpp: mainline/kernels/ivb-q8_0-cols.h (one Q8_0 row against 1 to 4 activation columns per pass)
// against llama.cpp's single-token routine and llamafile's tile, for exactness and, with `bench`, for speed.
// FORK_GOALS.md, G3. The exactness part is run by bench/test_ivb_q8_0_cols.py.
//
//   c++ -O3 -msse4.2 -mavx -mf16c -I mainline/kernels bench/ivb/q8_0-cols-bench.cpp -o k -lpthread  # "ivybridge"
//   ./k                                  # exactness: prints failures=0
//   ./k bench [threads] [MiB] [K]        # ms per pass over the weights for 1 to 4 columns, three ways
//
// Copied from llama.cpp v1.1.1 (1579b02, MIT licence, (c) the ggml authors), with ggml's types and fp16 conversion
// replaced by the ones here:
//   stock_vec_dot_q8_0_q8_0   ggml/src/ggml-cpu/arch/x86/quants.c, ggml_vec_dot_q8_0_q8_0, `#elif defined(__AVX__)`
//   llamafile_q8_0            ggml/src/ggml-cpu/llamafile/sgemm.cpp, tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float>:
//                             matmul, mnpack as compiled with 16 vector registers and no AVX2, gemm<RM, RN>'s AVX
//                             branch, and madd without FMA (a multiply, then an add)
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include <atomic>

static inline float fp16_to_fp32(uint16_t h) {   // exact: the same value as ggml's table and as F16C
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = 0;
            uint32_t m = man;
            while ((m & 0x400) == 0) { m <<= 1; e++; }
            bits = sign | ((uint32_t) (127 - 15 + 1 - e) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

#define IVB_FP16_TO_FP32(h) fp16_to_fp32(h)
#include "ivb-q8_0-cols.h"

typedef ivb_cols_block_q8_0 block_q8_0;
#define QK8_0 32
#define GGML_CPU_FP16_TO_FP32(x) fp16_to_fp32((uint16_t) (x))
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

// ---- llama.cpp: ggml_vec_dot_q8_0_q8_0's AVX branch and its helpers ----
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
static inline __m128i mul_add_epi8_sse(const __m128i x, const __m128i y) {
    const __m128i ax = _mm_sign_epi8(x, x);
    const __m128i sy = _mm_sign_epi8(y, x);
    return _mm_maddubs_epi16(ax, sy);
}
static inline __m256 mul_sum_i8_quad_float(const __m128i x_1_0, const __m128i x_1_1, const __m128i x_2_0, const __m128i x_2_1,
                                           const __m128i y_1_0, const __m128i y_1_1, const __m128i y_2_0, const __m128i y_2_1) {
    const __m128i mone = _mm_set1_epi16(1);
    const __m128i p16_1_0 = mul_add_epi8_sse(x_1_0, y_1_0);
    const __m128i p16_1_1 = mul_add_epi8_sse(x_1_1, y_1_1);
    const __m128i p16_2_0 = mul_add_epi8_sse(x_2_0, y_2_0);
    const __m128i p16_2_1 = mul_add_epi8_sse(x_2_1, y_2_1);
    const __m128i p_1_0 = _mm_madd_epi16(p16_1_0, mone);
    const __m128i p_1_1 = _mm_madd_epi16(p16_1_1, mone);
    const __m128i p_2_0 = _mm_madd_epi16(p16_2_0, mone);
    const __m128i p_2_1 = _mm_madd_epi16(p16_2_1, mone);
    const __m128i p_1 = _mm_add_epi32(p_1_0, p_1_1);
    const __m128i p_2 = _mm_add_epi32(p_2_0, p_2_1);
    return _mm256_cvtepi32_ps(MM256_SET_M128I(p_2, p_1));
}
static inline __m256 quad_fp16_delta_float(const float x0, const float y0, const float x1, const float y1) {
    return _mm256_set_m128(_mm_set1_ps(GGML_CPU_FP16_TO_FP32(x1) * GGML_CPU_FP16_TO_FP32(y1)),
                           _mm_set1_ps(GGML_CPU_FP16_TO_FP32(x0) * GGML_CPU_FP16_TO_FP32(y0)));
}
static void stock_vec_dot_q8_0_q8_0(int n, float * __restrict__ s, const void * __restrict__ vx, const void * __restrict__ vy) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const block_q8_0 * __restrict__ x = (const block_q8_0 *) vx;
    const block_q8_0 * __restrict__ y = (const block_q8_0 *) vy;
    int ib = 0;
    float sumf = 0;
    __m256 accum = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i qx_1_0 = _mm_loadu_si128((const __m128i *)x[ib].qs);
        const __m128i qx_1_1 = _mm_loadu_si128((const __m128i *)x[ib].qs + 1);
        const __m128i qx_2_0 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
        const __m128i qx_2_1 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs + 1);
        const __m128i qy_1_0 = _mm_loadu_si128((const __m128i *)y[ib].qs);
        const __m128i qy_1_1 = _mm_loadu_si128((const __m128i *)y[ib].qs + 1);
        const __m128i qy_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        const __m128i qy_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);
        const __m256 p = mul_sum_i8_quad_float(qx_1_0, qx_1_1, qx_2_0, qx_2_1, qy_1_0, qy_1_1, qy_2_0, qy_2_1);
        const __m256 deltas = quad_fp16_delta_float(x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }
    sumf = hsum_float_8(accum);
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }
        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }
    *s = sumf;
}

// ---- llamafile: tinyBLAS_Q0_AVX for block_q8_0 x block_q8_0 -> float, as compiled for "ivybridge" ----
static inline float lf_hsum(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}
static inline float lf_hsum(__m256 x) {
    return lf_hsum(_mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x)));
}
static inline __m256 lf_madd(__m256 a, __m256 b, __m256 c) {   // no FMA on this CPU: add(mul(a, b), c)
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
}
struct llamafile_q8_0 {
    const block_q8_0 * A; const block_q8_0 * B; float * C;
    int64_t k, lda, ldb, ldc; int ith, nth;

    void matmul(int64_t m, int64_t n) { mnpack(0, m, 0, n); }

    void mnpack(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        int64_t mc, nc, mp, np;
        switch ((MIN(m - m0, 4) << 4) | MIN(n - n0, 4)) {
        case 0x44: case 0x43: case 0x42: mc = 4; nc = 2; gemm<4, 2>(m0, m, n0, n); break;
        case 0x34: case 0x24:            mc = 2; nc = 4; gemm<2, 4>(m0, m, n0, n); break;
        case 0x33: case 0x32:            mc = 3; nc = 2; gemm<3, 2>(m0, m, n0, n); break;
        case 0x23:                       mc = 2; nc = 3; gemm<2, 3>(m0, m, n0, n); break;
        case 0x41:                       mc = 4; nc = 1; gemm<4, 1>(m0, m, n0, n); break;
        case 0x22:                       mc = 2; nc = 2; gemm<2, 2>(m0, m, n0, n); break;
        case 0x14:                       mc = 1; nc = 4; gemm<1, 4>(m0, m, n0, n); break;
        case 0x31:                       mc = 3; nc = 1; gemm<3, 1>(m0, m, n0, n); break;
        case 0x13:                       mc = 1; nc = 3; gemm<1, 3>(m0, m, n0, n); break;
        case 0x21:                       mc = 2; nc = 1; gemm<2, 1>(m0, m, n0, n); break;
        case 0x12:                       mc = 1; nc = 2; gemm<1, 2>(m0, m, n0, n); break;
        case 0x11:                       mc = 1; nc = 1; gemm<1, 1>(m0, m, n0, n); break;
        default: return;
        }
        mp = m0 + (m - m0) / mc * mc;
        np = n0 + (n - n0) / nc * nc;
        mnpack(mp, m, n0, np);
        mnpack(m0, m, np, n);
    }

    template <int RM, int RN>
    __attribute__((noinline)) void gemm(int64_t m0, int64_t m, int64_t n0, int64_t n) {
        int64_t ytiles = (m - m0) / RM;
        int64_t xtiles = (n - n0) / RN;
        int64_t tiles = xtiles * ytiles;
        int64_t duty = (tiles + nth - 1) / nth;
        int64_t start = duty * ith;
        int64_t end = start + duty;
        if (end > tiles)
            end = tiles;
        for (int64_t job = start; job < end; ++job) {
            int64_t ii = m0 + job / xtiles * RM;
            int64_t jj = n0 + job % xtiles * RN;
            __m256 Cv[RN][RM] = {};
            for (int64_t l = 0; l < k; ++l)
                for (int64_t j = 0; j < RN; ++j)
                    for (int64_t i = 0; i < RM; ++i) {
                        __m128i ali0 = _mm_loadu_si128((const __m128i *) A[lda * (ii + i) + l].qs);
                        __m128i ali1 = _mm_loadu_si128((const __m128i *) A[lda * (ii + i) + l].qs + 1);
                        __m128i blj0 = _mm_loadu_si128((const __m128i *) B[ldb * (jj + j) + l].qs);
                        __m128i blj1 = _mm_loadu_si128((const __m128i *) B[ldb * (jj + j) + l].qs + 1);
                        __m128i sepAA0 = _mm_sign_epi8(ali0, ali0);
                        __m128i sepAA1 = _mm_sign_epi8(ali1, ali1);
                        __m128i sepBA0 = _mm_sign_epi8(blj0, ali0);
                        __m128i sepBA1 = _mm_sign_epi8(blj1, ali1);
                        const __m128i oneFill = _mm_set1_epi16(1);
                        __m128i mad0 = _mm_maddubs_epi16(sepAA0, sepBA0);
                        __m128i mad1 = _mm_maddubs_epi16(sepAA1, sepBA1);
                        __m256 udTmp = _mm256_cvtepi32_ps(MM256_SET_M128I(_mm_madd_epi16(oneFill, mad1), _mm_madd_epi16(oneFill, mad0)));
                        Cv[j][i] = lf_madd(_mm256_set1_ps(fp16_to_fp32(A[lda * (ii + i) + l].d) *
                                                          fp16_to_fp32(B[ldb * (jj + j) + l].d)),
                                           udTmp, Cv[j][i]);
                    }
            for (int64_t j = 0; j < RN; ++j)
                for (int64_t i = 0; i < RM; ++i)
                    C[ldc * (jj + j) + (ii + i)] = lf_hsum(Cv[j][i]);
        }
    }
    static int64_t MIN(int64_t a, int64_t b) { return a < b ? a : b; }
};
// ---- end of the copies ----

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t next_u32(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (uint32_t) ((rng * 0x2545f4914f6cdd1dull) >> 32);
}
static float next_unit(void) { return (next_u32() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

// llama.cpp's quantize_row_q8_0_ref: every byte in [-127, 127]
static void quantize_q8_0(const float * x, block_q8_0 * y, int n) {
    for (int i = 0; i < n / 32; i++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            const float v = x[i * 32 + j] < 0 ? -x[i * 32 + j] : x[i * 32 + j];
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = (uint16_t) _cvtss_sh(d, 0);
        for (int j = 0; j < 32; j++) y[i].qs[j] = (int8_t) __builtin_roundf(x[i * 32 + j] * id);
    }
}

// random weights: bytes in [-128, 127] (-128 included: the column kernel takes |w| from the weights, as the stock
// routine does, so it is exact for every weight byte) and normal fp16 scales
static void make_weights(block_q8_0 * w, size_t nblocks) {
    for (size_t b = 0; b < nblocks; b++) {
        w[b].d = (uint16_t) _cvtss_sh(1e-4f + (next_u32() % 4096) * 1e-5f, 0);
        for (int j = 0; j < 32; j++) w[b].qs[j] = (int8_t) ((int) (next_u32() % 256) - 128);
    }
}
static void make_columns(block_q8_0 * y, int n, int nc) {
    float * a = (float *) calloc((size_t) n, sizeof(float));
    for (int j = 0; j < nc; j++) {
        const float scale = (next_u32() & 1) ? 1.0f : 37.0f;
        for (int t = 0; t < n; t++) a[t] = next_unit() * scale;
        quantize_q8_0(a, y + (size_t) j * (n / 32), n);
    }
    free(a);
}

static int run_tests(void) {
    static const int sizes[] = {32, 64, 96, 160, 512, 2048, 4096, 8192};
    long checks = 0, failures = 0, llamafile_differs = 0, llamafile_checks = 0;
    for (int si = 0; si < (int) (sizeof(sizes) / sizeof(sizes[0])); si++) {
        const int n = sizes[si], nb = n / 32;
        const int rows = 8;
        block_q8_0 * w = (block_q8_0 *) malloc(sizeof(block_q8_0) * rows * nb);
        block_q8_0 * y = (block_q8_0 *) malloc(sizeof(block_q8_0) * IVB_COLS_MAX * nb);
        for (int trial = 0; trial < 20; trial++) {
            make_weights(w, (size_t) rows * nb);
            make_columns(y, n, IVB_COLS_MAX);
            for (int nc = 1; nc <= IVB_COLS_MAX; nc++) {
                const void * cols[IVB_COLS_MAX];
                for (int j = 0; j < nc; j++) cols[j] = y + (size_t) j * nb;
                float lf[IVB_COLS_MAX * 8];   // llamafile writes C[ldc * col + row]
                llamafile_q8_0 tb{w, y, lf, nb, nb, nb, rows, 0, 1};
                tb.matmul(rows, nc);
                for (int r = 0; r < rows; r++) {
                    float got[IVB_COLS_MAX], want;
                    ivb_q8_0_row_cols(n, w + (size_t) r * nb, cols, got, nc);
                    for (int j = 0; j < nc; j++) {
                        stock_vec_dot_q8_0_q8_0(n, &want, w + (size_t) r * nb, cols[j]);
                        checks++;
                        if (memcmp(&got[j], &want, 4) != 0 && failures++ < 10) {
                            printf("columns != single-token routine: n=%d nc=%d row=%d col=%d %.9g %.9g\n", n, nc, r, j, got[j], want);
                        }
                        llamafile_checks++;
                        llamafile_differs += memcmp(&lf[rows * j + r], &want, 4) != 0;
                    }
                }
            }
        }
        free(w); free(y);
    }
    printf("checks=%ld failures=%ld llamafile_differs_from_single_token=%ld/%ld\n", checks, failures, llamafile_differs, llamafile_checks);
    return failures != 0;
}

// ---------------------------------------------------------------- bench
struct job {
    const block_q8_0 * w; const block_q8_0 * y; float * out;
    int k, rows, nc, method, ith, nth;   // method 0: single-token routine per column, 1: llamafile, 2: columns kernel
    std::atomic<int> * next;
    pthread_barrier_t * bar;
    int reps;
};

static void * worker(void * arg) {
    job * j = (job *) arg;
    const int nb = j->k / 32;
    const size_t row_blocks = (size_t) nb;
    const void * cols[IVB_COLS_MAX];
    for (int c = 0; c < j->nc; c++) cols[c] = j->y + (size_t) c * nb;
    const int chunks = (j->rows + 63) / 64;
    pthread_barrier_wait(j->bar);
    for (int rep = 0; rep < j->reps; rep++) {
        if (j->method == 1) {   // llamafile: every thread takes its own share of the tiles (ith of nth)
            llamafile_q8_0 tb{j->w, j->y, j->out, nb, nb, nb, j->rows, j->ith, j->nth};
            tb.matmul(j->rows, j->nc);
        } else {
            for (;;) {   // llama.cpp's mul_mat: pieces of 64 rows handed out in turn, 16 rows per inner block
                const int c = j->next->fetch_add(1) - rep * chunks;
                if (c >= chunks) break;
                const int lo = c * 64, hi = lo + 64 < j->rows ? lo + 64 : j->rows;
                for (int b = lo; b < hi; b += 16) {
                    const int e = b + 16 < hi ? b + 16 : hi;
                    if (j->method == 0) {
                        for (int col = 0; col < j->nc; col++)
                            for (int r = b; r < e; r++)
                                stock_vec_dot_q8_0_q8_0(j->k, &j->out[(size_t) col * j->rows + r], j->w + (size_t) r * row_blocks, cols[col]);
                    } else {
                        for (int r = b; r < e; r++) {
                            float o[IVB_COLS_MAX];
                            ivb_q8_0_row_cols(j->k, j->w + (size_t) r * row_blocks, cols, o, j->nc);
                            for (int col = 0; col < j->nc; col++) j->out[(size_t) col * j->rows + r] = o[col];
                        }
                    }
                }
            }
        }
        pthread_barrier_wait(j->bar);
    }
    return NULL;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ms per pass over the weights, the best of `tries`
static double measure(int threads, const block_q8_0 * w, const block_q8_0 * y, float * out, int k, int rows, int nc, int method) {
    const int reps = 3, tries = 5;
    double best = 1e30;
    for (int t = 0; t < tries; t++) {
        pthread_t tid[64];
        job jobs[64];
        std::atomic<int> next{0};
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned) threads + 1);
        for (int i = 0; i < threads; i++) {
            jobs[i] = job{w, y, out, k, rows, nc, method, i, threads, &next, &bar, reps};
            pthread_create(&tid[i], NULL, worker, &jobs[i]);
        }
        pthread_barrier_wait(&bar);
        const double t0 = now();
        for (int r = 0; r < reps; r++) pthread_barrier_wait(&bar);
        const double dt = (now() - t0) / reps;
        for (int i = 0; i < threads; i++) pthread_join(tid[i], NULL);
        pthread_barrier_destroy(&bar);
        if (dt < best) best = dt;
    }
    return best * 1e3;
}

static int run_bench(int threads, size_t mib, int k) {
    if (threads < 1 || threads > 64 || k < 64 || k % 64 != 0 || mib < 1) {
        fprintf(stderr, "threads 1 to 64, MiB at least 1, K a positive multiple of 64\n");
        return 2;
    }
    const int nb = k / 32;
    int rows = (int) (mib * 1048576 / (sizeof(block_q8_0) * nb));
    rows -= rows % 4;
    const size_t bytes = sizeof(block_q8_0) * (size_t) rows * nb;
    block_q8_0 * w = (block_q8_0 *) mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(w, bytes, MADV_NOHUGEPAGE);   // as the engine's mapped file: 4 KiB pages
    make_weights(w, (size_t) rows * nb);
    block_q8_0 * y = (block_q8_0 *) malloc(sizeof(block_q8_0) * IVB_COLS_MAX * nb);
    make_columns(y, k, IVB_COLS_MAX);
    float * out = (float *) malloc(sizeof(float) * (size_t) rows * IVB_COLS_MAX);
    printf("bench: %d threads, %d rows x %d values = %.0f MiB of Q8_0 weights, 4 KiB pages; ms per pass, best of 5\n",
           threads, rows, k, bytes / 1048576.0);
    printf("%-8s %22s %22s %22s\n", "columns", "single-token per col", "llamafile tile", "columns kernel");
    const double base = measure(threads, w, y, out, k, rows, 1, 0);
    for (int nc = 1; nc <= IVB_COLS_MAX; nc++) {
        double ms[3];
        for (int m = 0; m < 3; m++) ms[m] = nc == 1 && m == 0 ? base : measure(threads, w, y, out, k, rows, nc, m);
        printf("%-8d", nc);
        for (int m = 0; m < 3; m++) printf(" %9.2f ms (%5.2fx 1)", ms[m], ms[m] / base);
        printf("\n");
    }
    printf("(x 1: time over one column with the single-token routine, %.2f ms = %.1f GB/s)\n", base, bytes / base / 1e6);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        return run_bench(argc > 2 ? atoi(argv[2]) : 1, argc > 3 ? (size_t) atol(argv[3]) : 1024, argc > 4 ? atoi(argv[4]) : 2048);
    }
#if defined(__FMA__)
    printf("note: built with FMA: build with the ivybridge flags (-msse4.2 -mavx -mf16c)\n");
#endif
    return run_tests();
}
