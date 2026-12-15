// bench/ivb/q8_0-panel-bench.c: bench/ivb/q8_0-panel.h against llama.cpp's own AVX routine and a scalar reference,
// and (with `bench`) the speed of both, and of a plain read, on this machine. FORK_GOALS.md, "Kernels tried".
// The exactness part is run by bench/test_ivb_q8_0_panel.py.
//
//   cc -O3 -msse4.2 -mavx -mf16c -I bench/ivb bench/ivb/q8_0-panel-bench.c -o k -lpthread -lm   # llama.cpp's
//   ./k                                        # exactness: prints failures=0                 # "ivybridge" flags
//   ./k bench [threads] [MiB] [huge 0|1] [K]   # GB/s of weight bytes: a plain read, stock, the kernel's variants
//
// For noir, build it as the engine is built, with Ubuntu 24.04's gcc, statically, and copy the binary:
//   docker run --rm -v "$PWD/bench/ivb:/s" ubuntu:24.04 sh -c 'apt-get update -qq && apt-get install -y -qq
//     gcc libc6-dev && gcc -O3 -msse4.2 -mavx -mf16c -I /s /s/q8_0-panel-bench.c -o /s/k-ivb -static -lpthread -lm'
//
// stock_vec_dot_q8_0_q8_0 is a verbatim copy of ggml_vec_dot_q8_0_q8_0's `#elif defined(__AVX__)` branch and its
// helpers from llama.cpp v1.1.1 (1579b02, ggml/src/ggml-cpu/arch/x86/quants.c, MIT licence, (c) the ggml authors),
// with ggml's types and fp16 conversion replaced by the ones here.
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

// exact fp16 -> fp32, the same value as ggml's table and F16C
static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {   // subnormal: normalise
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
#include "q8_0-panel.h"

typedef ivb_block_q8_0 block_q8_0;
#define QK8_0 32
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
    // GGML_CPU_FP16_TO_FP32 is faster than Intel F16C
    return _mm256_set_m128(_mm_set1_ps(GGML_CPU_FP16_TO_FP32(x1) * GGML_CPU_FP16_TO_FP32(y1)),
                           _mm_set1_ps(GGML_CPU_FP16_TO_FP32(x0) * GGML_CPU_FP16_TO_FP32(y0)));
}

static void stock_vec_dot_q8_0_q8_0(int n, float * restrict s, const void * restrict vx, const void * restrict vy) {
    const int qk = QK8_0;
    const int nb = n / qk;

    const block_q8_0 * restrict x = vx;
    const block_q8_0 * restrict y = vy;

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
// ---- end of the copy ----

// scalar reference with the stock routine's order: lane j of block b sums bytes 4j..4j+3 and 16+4j..16+4j+3; even
// blocks accumulate in lanes 0-3, odd blocks in 4-7 (product of the scales, then times the sum, then added: the
// same three roundings); then the same horizontal sum, then an odd last block in scalar code
static float reference_dot(int n, const block_q8_0 * x, const block_q8_0 * y) {
    const int nb = n / 32;
    float acc[8] = {0};
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        for (int h = 0; h < 2; h++) {
            const block_q8_0 * xb = &x[ib + h];
            const block_q8_0 * yb = &y[ib + h];
            const float d = fp16_to_fp32(xb->d) * fp16_to_fp32(yb->d);
            for (int j = 0; j < 4; j++) {
                int32_t sum = 0;
                for (int t = 0; t < 4; t++) {
                    sum += xb->qs[4 * j + t] * yb->qs[4 * j + t] + xb->qs[16 + 4 * j + t] * yb->qs[16 + 4 * j + t];
                }
                volatile float prod = d * (float) sum;   // volatile: one rounding per step, no contraction
                acc[4 * h + j] = acc[4 * h + j] + prod;
            }
        }
    }
    float r[4];
    for (int j = 0; j < 4; j++) {
        r[j] = acc[4 + j] + acc[j];
    }
    const float r0 = r[0] + r[2], r1 = r[1] + r[3];
    float sumf = r0 + r1;
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) {
            sumi += x[ib].qs[j] * y[ib].qs[j];
        }
        sumf += sumi * (fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d));
    }
    return sumf;
}

// the variants measured and tested: (panel, abs_y, prefetch distance in blocks)
#define VARIANTS(X) X(1, 0, 0) X(4, 0, 0) X(8, 0, 0) X(2, 0, 16) X(4, 0, 8) X(4, 0, 16) X(4, 0, 32) X(6, 0, 16)  \
                    X(8, 0, 16) X(8, 0, 32) X(4, 1, 16) X(8, 1, 16) X(8, 1, 32)
#define DEFINE_VARIANT(P, A, F)                                                                                 \
    static void __attribute__((noinline)) rows_p##P##_a##A##_f##F(int n, float * s, const void * vx,           \
                                                                  size_t bx, const void * vy, int nr) {      \
        ivb_q8_0_rows_impl(n, s, vx, bx, vy, nr, P, A, F);                                                     \
    }
VARIANTS(DEFINE_VARIANT)
typedef void (*rows_fn)(int, float *, const void *, size_t, const void *, int);
typedef struct { const char * name; rows_fn fn; int abs_y; } variant;
#define LIST_VARIANT(P, A, F) {A ? "panel " #P ", |a|, pf " #F : "panel " #P ", pf " #F, rows_p##P##_a##A##_f##F, A},
static const variant variants[] = {VARIANTS(LIST_VARIANT)};
#define NVARIANTS ((int) (sizeof(variants) / sizeof(variants[0])))

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t next_u32(void) {   // xorshift64*
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (uint32_t) ((rng * 0x2545f4914f6cdd1dull) >> 32);
}
static float next_unit(void) { return (next_u32() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

// llama.cpp's quantize_row_q8_0_ref: d = max|x| / 127, q = round(x / d); so every byte is in [-127, 127]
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
        for (int j = 0; j < 32; j++) {
            y[i].qs[j] = (int8_t) __builtin_roundf(x[i * 32 + j] * id);
        }
    }
}

// weights: mode 0 quantized from random floats; 1 random bytes in [-127, 127]; 2 every byte +-127; 3 with -128
static void make_weights(block_q8_0 * w, int rows, int n, int mode) {
    float * f = malloc(sizeof(float) * n);
    for (int r = 0; r < rows; r++) {
        block_q8_0 * row = w + (size_t) r * (n / 32);
        if (mode == 0) {
            const float scale = 1e-3f + (next_u32() % 1000) * 1e-3f;
            for (int j = 0; j < n; j++) f[j] = next_unit() * scale;
            quantize_q8_0(f, row, n);
            continue;
        }
        for (int b = 0; b < n / 32; b++) {
            row[b].d = (uint16_t) _cvtss_sh(1e-4f + (next_u32() % 4096) * 1e-5f, 0);
            for (int j = 0; j < 32; j++) {
                int v = (int) (next_u32() % 255) - 127;
                if (mode == 2) v = (next_u32() & 1) ? 127 : -127;
                if (mode == 3 && (next_u32() % 7) == 0) v = -128;
                row[b].qs[j] = (int8_t) v;
            }
        }
    }
    free(f);
}

static int run_tests(void) {
    static const int sizes[] = {32, 64, 96, 160, 512, 2048, 4096, 8192};
    static const int row_counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17};
    long checks = 0, failures = 0, abs_y_with_m128_differs = 0;
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        const int n = sizes[si], nb = n / 32;
        for (int mode = 0; mode < 4; mode++) {
            for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++) {
                const int rows = row_counts[ri];
                // a row stride larger than the row, as in a view of a bigger matrix
                const int stride_blocks = nb + (int) (next_u32() % 3);
                block_q8_0 * w = calloc((size_t) rows * stride_blocks, sizeof(block_q8_0));
                block_q8_0 * packed = malloc(sizeof(block_q8_0) * (size_t) rows * nb);
                make_weights(packed, rows, n, mode);
                for (int r = 0; r < rows; r++) memcpy(w + (size_t) r * stride_blocks, packed + (size_t) r * nb, sizeof(block_q8_0) * nb);
                float * a = malloc(sizeof(float) * n);
                block_q8_0 * y = malloc(sizeof(block_q8_0) * nb);
                const float ascale = (next_u32() & 1) ? 1.0f : 37.0f;
                for (int j = 0; j < n; j++) a[j] = next_unit() * ascale;
                if (n >= 64) a[5] = ascale, a[40] = -ascale;   // the activation's extremes, +-127 after quantizing
                quantize_q8_0(a, y, n);
                float want[32], stock[32], got[32];
                for (int r = 0; r < rows; r++) {
                    const block_q8_0 * row = w + (size_t) r * stride_blocks;
                    want[r] = reference_dot(n, row, y);
                    stock_vec_dot_q8_0_q8_0(n, &stock[r], row, y);
                    checks++;
                    if (memcmp(&want[r], &stock[r], 4) != 0) {   // the reference has to describe the stock routine
                        if (failures++ < 10) printf("reference != stock: n=%d mode=%d row=%d %.9g %.9g\n", n, mode, r, want[r], stock[r]);
                    }
                }
                for (int v = 0; v < NVARIANTS; v++) {
                    memset(got, 0xff, sizeof(got));
                    variants[v].fn(n, got, w, sizeof(block_q8_0) * (size_t) stride_blocks, y, rows);
                    int differs = 0;
                    for (int r = 0; r < rows; r++) {
                        differs |= memcmp(&got[r], &stock[r], 4) != 0;
                    }
                    if (mode == 3 && variants[v].abs_y) {   // documented: |a| shared is not exact with -128 weights
                        abs_y_with_m128_differs += differs;
                        continue;
                    }
                    checks += rows;
                    if (differs && failures++ < 10) {
                        printf("%s != stock: n=%d mode=%d rows=%d\n", variants[v].name, n, mode, rows);
                    }
                }
                free(w); free(packed); free(a); free(y);
            }
        }
    }
    // the -128 case has to be seen to fail for the |a| variant, or the test does not test what it says
    if (abs_y_with_m128_differs == 0) {
        failures++;
        printf("weights with -128 did not change the |a| variant: the -128 case is not exercised\n");
    }
    printf("checks=%ld failures=%ld abs_y_m128_cases_differing=%ld\n", checks, failures, abs_y_with_m128_differs);
    return failures != 0;
}

// ---------------------------------------------------------------- bench
typedef struct {
    const block_q8_0 * w;
    const block_q8_0 * y;
    float * out;
    int k, rows, which, reps;   // which: -2 plain read, -1 stock, else variants[which]
    atomic_int * next;
    pthread_barrier_t * start;
    double sink;
} job;

#define CHUNK 64   // rows per piece of work, as llama.cpp hands them out for one column
#define BLOCK 16   // rows per call inside a piece, as llama.cpp's mul_mat_one_chunk

static void * worker(void * arg) {
    job * j = arg;
    const size_t row_bytes = sizeof(block_q8_0) * (size_t) (j->k / 32);
    pthread_barrier_wait(j->start);
    __m256 sink = _mm256_setzero_ps();
    for (int rep = 0; rep < j->reps; rep++) {
        for (;;) {
            const int c = atomic_fetch_add(j->next, 1);
            const int r0 = c - rep * ((j->rows + CHUNK - 1) / CHUNK);
            if (r0 < 0) continue;   // a piece of an earlier repetition: cannot happen, kept for safety
            if (r0 * CHUNK >= j->rows) break;
            const int lo = r0 * CHUNK, hi = lo + CHUNK < j->rows ? lo + CHUNK : j->rows;
            const char * base = (const char *) j->w;
            if (j->which == -2) {   // read every byte once: the memory system's own limit
                const float * p = (const float *) (base + (size_t) lo * row_bytes);
                const size_t nf = (size_t) (hi - lo) * row_bytes / 4;
                __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
                size_t i = 0;
                for (; i + 32 <= nf; i += 32) {
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p + i));
                    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p + i + 8));
                    s2 = _mm256_add_ps(s2, _mm256_loadu_ps(p + i + 16));
                    s3 = _mm256_add_ps(s3, _mm256_loadu_ps(p + i + 24));
                }
                sink = _mm256_add_ps(sink, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
                continue;
            }
            for (int b = lo; b < hi; b += BLOCK) {
                const int nr = b + BLOCK < hi ? BLOCK : hi - b;
                const char * rows = base + (size_t) b * row_bytes;
                if (j->which == -1) {
                    for (int r = 0; r < nr; r++) stock_vec_dot_q8_0_q8_0(j->k, &j->out[b + r], rows + (size_t) r * row_bytes, j->y);
                } else {
                    variants[j->which].fn(j->k, &j->out[b], rows, row_bytes, j->y, nr);
                }
            }
        }
        // all threads finish a repetition before the counter moves on: the counter is shared
        pthread_barrier_wait(j->start);
    }
    float t[8];
    _mm256_storeu_ps(t, sink);
    j->sink = t[0];
    return NULL;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// GB/s of weight bytes for one method, the best of `tries` timed runs of `reps` passes over the matrix
static double measure(int threads, const block_q8_0 * w, const block_q8_0 * y, float * out, int k, int rows, int which, int reps, int tries) {
    double best = 0;
    for (int t = 0; t < tries; t++) {
        pthread_t tid[64];
        job jobs[64];
        atomic_int next = 0;
        pthread_barrier_t start;
        pthread_barrier_init(&start, NULL, (unsigned) threads + 1);
        for (int i = 0; i < threads; i++) {
            jobs[i] = (job) {w, y, out, k, rows, which, reps, &next, &start, 0};
            pthread_create(&tid[i], NULL, worker, &jobs[i]);
        }
        pthread_barrier_wait(&start);   // everyone ready
        const double t0 = now();
        for (int rep = 0; rep < reps; rep++) {
            pthread_barrier_wait(&start);   // the end of each repetition
        }
        const double dt = now() - t0;
        for (int i = 0; i < threads; i++) pthread_join(tid[i], NULL);
        pthread_barrier_destroy(&start);
        const double gbs = (double) rows * (k / 32) * sizeof(block_q8_0) * reps / dt / 1e9;
        if (gbs > best) best = gbs;
    }
    return best;
}

static int run_bench(int threads, size_t mib, int huge, int k) {
    if (threads < 1 || threads > 64) { fprintf(stderr, "threads: 1 to 64\n"); return 2; }
    if (k < 32 || k % 32 != 0 || mib < 1) { fprintf(stderr, "K: a positive multiple of 32; MiB: at least 1\n"); return 2; }
    const size_t row_bytes = sizeof(block_q8_0) * (size_t) (k / 32);
    const int rows = (int) (mib * 1048576 / row_bytes);
    const size_t bytes = (size_t) rows * row_bytes;
    block_q8_0 * w = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(w, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    make_weights(w, rows, k, 1);
    block_q8_0 * y = malloc(sizeof(block_q8_0) * (k / 32));
    float * a = calloc((size_t) k, sizeof(float));
    for (int j = 0; j < k; j++) a[j] = next_unit();
    quantize_q8_0(a, y, k);
    float * out = malloc(sizeof(float) * rows);
    float * ref = malloc(sizeof(float) * rows);
    printf("bench: %d threads, %d rows x %d values = %.0f MiB of Q8_0 weights, %s pages\n", threads, rows, k,
           bytes / 1048576.0, huge ? "huge" : "4 KiB");
    const int reps = bytes > (64u << 20) ? 3 : (int) ((256u << 20) / bytes) + 1, tries = 5;
    printf("%-26s %8.2f GB/s\n", "plain read", measure(threads, w, y, out, k, rows, -2, reps, tries));
    const double stock = measure(threads, w, y, ref, k, rows, -1, reps, tries);
    printf("%-26s %8.2f GB/s\n", "stock (llama.cpp AVX)", stock);
    for (int v = 0; v < NVARIANTS; v++) {
        const double g = measure(threads, w, y, out, k, rows, v, reps, tries);
        const int same = memcmp(out, ref, sizeof(float) * rows) == 0;
        printf("%-26s %8.2f GB/s  %+6.1f %%  %s\n", variants[v].name, g, 100 * (g / stock - 1), same ? "identical" : "DIFFERENT");
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        return run_bench(argc > 2 ? atoi(argv[2]) : 1, argc > 3 ? (size_t) atol(argv[3]) : 1024,
                         argc > 4 ? atoi(argv[4]) : 0, argc > 5 ? atoi(argv[5]) : 2048);
    }
#if defined(__FMA__)
    printf("note: built with FMA, which fuses the multiply and add the stock routine keeps apart: build with the "
           "ivybridge flags (-msse4.2 -mavx -mf16c)\n");
#endif
    return run_tests();
}
