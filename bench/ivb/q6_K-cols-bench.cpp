// bench/ivb/q6_K-cols-bench.cpp: mainline/kernels/ivb-q6_K-cols.h (one Q6_K row against 1 to 4 Q8_K columns per pass)
// against llama.cpp's single-token routine, for exactness and, with `bench`, for speed. FORK_GOALS.md, G3.
// The exactness part is run by bench/test_ivb_q6_K_cols.py.
//
//   c++ -O3 -msse4.2 -mavx -mf16c -I mainline/kernels bench/ivb/q6_K-cols-bench.cpp -o k -lpthread  # "ivybridge"
//   ./k                             # exactness: prints failures=0
//   ./k bench [threads] [MiB] [K]   # ms per pass over the weights for 1 to 4 columns, both ways
//
// stock_vec_dot_q6_K_q8_K is a verbatim copy of ggml_vec_dot_q6_K_q8_K's `#elif defined __AVX__` branch and
// get_scale_shuffle from llama.cpp v1.1.1 (1579b02, ggml/src/ggml-cpu/arch/x86/quants.c, MIT licence, (c) the ggml
// authors), with ggml's types and fp16 conversion replaced by the ones here. The single-token way is timed as
// llama.cpp's mul_mat runs it for a few columns: 16 rows at a time, each column over those 16 rows.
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
#include "ivb-q6_K-cols.h"

typedef ivb_block_q6_K block_q6_K;
typedef ivb_block_q8_K block_q8_K;
#define QK_K 256
#define GGML_CPU_FP16_TO_FP32(x) fp16_to_fp32((uint16_t) (x))
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

// ---- llama.cpp v1.1.1, verbatim (see the top of the file) ----
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m128i get_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}

static void stock_vec_dot_q6_K_q8_K(int n, float * __restrict__ s, const void * __restrict__ vx, const void * __restrict__ vy) {
    const block_q6_K * __restrict__ x = (const block_q6_K *) vx;
    const block_q8_K * __restrict__ y = (const block_q8_K *) vy;

    const int nb = n / QK_K;

    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * __restrict__ q4 = x[i].ql;
        const uint8_t * __restrict__ qh = x[i].qh;
        const int8_t  * __restrict__ q8 = y[i].qs;

        // handle the q6_k -32 offset separately using bsums
        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)y[i].bsums);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)y[i].bsums + 1);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scales, 8));
        const __m128i q8sclsub_0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
        const __m128i q8sclsub_1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        int is = 0;

        for (int j = 0; j < QK_K/128; ++j) {

            const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i*)qh); qh += 16;
            const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i*)qh); qh += 16;

            const __m128i q4h_0 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4);
            const __m128i q4h_1 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4);
            const __m128i q4h_2 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(12)), 2);
            const __m128i q4h_3 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(12)), 2);
            const __m128i q4h_4 = _mm_and_si128(q4bitsH_0, _mm_set1_epi8(48));
            const __m128i q4h_5 = _mm_and_si128(q4bitsH_1, _mm_set1_epi8(48));
            const __m128i q4h_6 = _mm_srli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(-64)), 2);
            const __m128i q4h_7 = _mm_srli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(-64)), 2);

            const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;

            const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15), q4h_0);
            const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15), q4h_1);
            const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15), q4h_2);
            const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15), q4h_3);
            const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), q4h_4);
            const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), q4h_5);
            const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), q4h_6);
            const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), q4h_7);

            const __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;

            __m128i p16_0 = _mm_maddubs_epi16(q4_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q4_1, q8_1);
            __m128i p16_2 = _mm_maddubs_epi16(q4_2, q8_2);
            __m128i p16_3 = _mm_maddubs_epi16(q4_3, q8_3);
            __m128i p16_4 = _mm_maddubs_epi16(q4_4, q8_4);
            __m128i p16_5 = _mm_maddubs_epi16(q4_5, q8_5);
            __m128i p16_6 = _mm_maddubs_epi16(q4_6, q8_6);
            __m128i p16_7 = _mm_maddubs_epi16(q4_7, q8_7);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));
            is += 4;

            p16_0 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_0, 8)), p16_1);
            p16_2 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_1), p16_2);
            p16_3 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_1, 8)), p16_3);
            p16_4 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_2), p16_4);
            p16_5 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_2, 8)), p16_5);
            p16_6 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_3), p16_6);
            p16_7 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_3, 8)), p16_7);

            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_4, p16_6));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_5, p16_7));

        }

        sumi_0 = _mm_sub_epi32(sumi_0, q8sclsub_0);
        sumi_1 = _mm_sub_epi32(sumi_1, q8sclsub_1);
        const __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi)), acc);
    }

    *s = hsum_float_8(acc);
}
// ---- end of the copy ----

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t next_u32(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (uint32_t) ((rng * 0x2545f4914f6cdd1dull) >> 32);
}
static float next_unit(void) { return (next_u32() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

// random Q6_K blocks: every bit pattern of the quants, scales over all of int8, normal fp16 block scales
static void make_weights(block_q6_K * w, size_t nblocks) {
    for (size_t b = 0; b < nblocks; b++) {
        for (int j = 0; j < 128; j++) w[b].ql[j] = (uint8_t) next_u32();
        for (int j = 0; j < 64; j++) w[b].qh[j] = (uint8_t) next_u32();
        for (int j = 0; j < 16; j++) w[b].scales[j] = (int8_t) next_u32();
        w[b].d = (uint16_t) _cvtss_sh(1e-4f + (next_u32() % 4096) * 1e-5f, 0);
    }
}
// llama.cpp's quantize_row_q8_K_ref: the value of largest magnitude becomes -128, so bytes span [-128, 127]
static void make_columns(block_q8_K * y, int n, int nc) {
    for (int c = 0; c < nc; c++) {
        const float scale = (next_u32() & 1) ? 1.0f : 37.0f;
        for (int i = 0; i < n / 256; i++) {
            block_q8_K * b = y + (size_t) c * (n / 256) + i;
            float x[256], amax = 0, max = 0;
            for (int j = 0; j < 256; j++) {
                x[j] = next_unit() * scale;
                const float ax = x[j] < 0 ? -x[j] : x[j];
                if (ax > amax) { amax = ax; max = x[j]; }
            }
            const float iscale = -128.f / max;
            for (int j = 0; j < 256; j++) {
                int v = (int) __builtin_nearbyintf(iscale * x[j]);
                b->qs[j] = (int8_t) (v > 127 ? 127 : v);
            }
            for (int j = 0; j < 16; j++) {
                int sum = 0;
                for (int t = 0; t < 16; t++) sum += b->qs[16 * j + t];
                b->bsums[j] = (int16_t) sum;
            }
            b->d = 1 / iscale;
        }
    }
}

static int run_tests(void) {
    static const int sizes[] = {256, 512, 2048, 4096};
    long checks = 0, failures = 0;
    for (int si = 0; si < (int) (sizeof(sizes) / sizeof(sizes[0])); si++) {
        const int n = sizes[si], nb = n / 256, rows = 8;
        block_q6_K * w = (block_q6_K *) malloc(sizeof(block_q6_K) * rows * nb);
        block_q8_K * y = (block_q8_K *) malloc(sizeof(block_q8_K) * IVB_Q6K_COLS_MAX * nb);
        for (int trial = 0; trial < 40; trial++) {
            make_weights(w, (size_t) rows * nb);
            make_columns(y, n, IVB_Q6K_COLS_MAX);
            for (int nc = 1; nc <= IVB_Q6K_COLS_MAX; nc++) {
                const void * cols[IVB_Q6K_COLS_MAX];
                for (int j = 0; j < nc; j++) cols[j] = y + (size_t) j * nb;
                for (int r = 0; r < rows; r++) {
                    float got[IVB_Q6K_COLS_MAX], want;
                    ivb_q6_K_row_cols(n, w + (size_t) r * nb, cols, got, nc);
                    for (int j = 0; j < nc; j++) {
                        stock_vec_dot_q6_K_q8_K(n, &want, w + (size_t) r * nb, cols[j]);
                        checks++;
                        if (memcmp(&got[j], &want, 4) != 0 && failures++ < 10) {
                            printf("columns != single-token routine: n=%d nc=%d row=%d col=%d %.9g %.9g\n", n, nc, r, j, got[j], want);
                        }
                    }
                }
            }
        }
        free(w); free(y);
    }
    printf("checks=%ld failures=%ld\n", checks, failures);
    return failures != 0;
}

// ---------------------------------------------------------------- bench
struct job {
    const block_q6_K * w; const block_q8_K * y; float * out;
    int k, rows, nc, method;   // method 0: single-token routine per column, 1: columns kernel
    std::atomic<int> * next;
    pthread_barrier_t * bar;
    int reps;
};

static void * worker(void * arg) {
    job * j = (job *) arg;
    const int nb = j->k / 256;
    const void * cols[IVB_Q6K_COLS_MAX];
    for (int c = 0; c < j->nc; c++) cols[c] = j->y + (size_t) c * nb;
    const int chunks = (j->rows + 63) / 64;
    pthread_barrier_wait(j->bar);
    for (int rep = 0; rep < j->reps; rep++) {
        for (;;) {   // pieces of 64 rows handed out in turn, 16 rows per inner block
            const int c = j->next->fetch_add(1) - rep * chunks;
            if (c >= chunks) break;
            const int lo = c * 64, hi = lo + 64 < j->rows ? lo + 64 : j->rows;
            for (int b = lo; b < hi; b += 16) {
                const int e = b + 16 < hi ? b + 16 : hi;
                if (j->method == 0) {
                    for (int col = 0; col < j->nc; col++)
                        for (int r = b; r < e; r++)
                            stock_vec_dot_q6_K_q8_K(j->k, &j->out[(size_t) col * j->rows + r], j->w + (size_t) r * nb, cols[col]);
                } else {
                    for (int r = b; r < e; r++) {
                        float o[IVB_Q6K_COLS_MAX];
                        ivb_q6_K_row_cols(j->k, j->w + (size_t) r * nb, cols, o, j->nc);
                        for (int col = 0; col < j->nc; col++) j->out[(size_t) col * j->rows + r] = o[col];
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

static double measure(int threads, const block_q6_K * w, const block_q8_K * y, float * out, int k, int rows, int nc, int method) {
    const int reps = 3, tries = 5;
    double best = 1e30;
    for (int t = 0; t < tries; t++) {
        pthread_t tid[64];
        job jobs[64];
        std::atomic<int> next{0};
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned) threads + 1);
        for (int i = 0; i < threads; i++) {
            jobs[i] = job{w, y, out, k, rows, nc, method, &next, &bar, reps};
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
    if (threads < 1 || threads > 64 || k < 256 || k % 256 != 0 || mib < 1) {
        fprintf(stderr, "threads 1 to 64, MiB at least 1, K a positive multiple of 256\n");
        return 2;
    }
    const int nb = k / 256;
    const int rows = (int) (mib * 1048576 / (sizeof(block_q6_K) * nb));
    const size_t bytes = sizeof(block_q6_K) * (size_t) rows * nb;
    block_q6_K * w = (block_q6_K *) mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(w, bytes, MADV_NOHUGEPAGE);   // as the engine's mapped file: 4 KiB pages
    make_weights(w, (size_t) rows * nb);
    block_q8_K * y = (block_q8_K *) malloc(sizeof(block_q8_K) * IVB_Q6K_COLS_MAX * nb);
    make_columns(y, k, IVB_Q6K_COLS_MAX);
    float * out = (float *) malloc(sizeof(float) * (size_t) rows * IVB_Q6K_COLS_MAX);
    printf("bench: %d threads, %d rows x %d values = %.0f MiB of Q6_K weights, 4 KiB pages; ms per pass, best of 5\n",
           threads, rows, k, bytes / 1048576.0);
    printf("%-8s %22s %22s\n", "columns", "single-token per col", "columns kernel");
    const double base = measure(threads, w, y, out, k, rows, 1, 0);
    for (int nc = 1; nc <= IVB_Q6K_COLS_MAX; nc++) {
        const double ms0 = nc == 1 ? base : measure(threads, w, y, out, k, rows, nc, 0);
        const double ms1 = measure(threads, w, y, out, k, rows, nc, 1);
        printf("%-8d %9.2f ms (%5.2fx 1) %9.2f ms (%5.2fx 1)\n", nc, ms0, ms0 / base, ms1, ms1 / base);
    }
    printf("(x 1: one column with the single-token routine, %.2f ms = %.1f GB/s)\n", base, bytes / base / 1e6);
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
