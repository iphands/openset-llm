// bench/ivb/kquant-stock-bench.cpp: how fast llama.cpp's own single-token Q4_K and Q5_K routines read weights from
// memory on this machine, against a plain read of the same bytes. FORK_GOALS.md, G3: whether a faster single-column
// Q4_K / Q5_K routine (the expert matmuls of a verify step) can win anything.
//
//   c++ -O3 -msse4.2 -mavx -mf16c bench/ivb/kquant-stock-bench.cpp -o k -lpthread   # llama.cpp's "ivybridge" flags
//   ./k [threads] [MiB] [K]          # GB/s of weight bytes: plain read, Q4_K, Q5_K (one activation column)
//
// stock_vec_dot_q4_K_q8_K and stock_vec_dot_q5_K_q8_K are verbatim copies of the `#elif defined __AVX__` branches of
// ggml_vec_dot_q4_K_q8_K and ggml_vec_dot_q5_K_q8_K from llama.cpp v1.1.1 (1579b02, ggml/src/ggml-cpu/arch/x86/
// quants.c, MIT licence, (c) the ggml authors), with ggml's types and fp16 conversion replaced by the ones here.
// Rows are handed out as llama.cpp's mul_mat does for one column: pieces of 64 rows, 16 at a time.
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include <atomic>

static inline float fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }   // F16C: exact, as ggml's table
#define GGML_CPU_FP16_TO_FP32(x) fp16_to_fp32(x)
#define QK_K 256
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;              // 144 bytes
typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } block_q5_K;  // 176 bytes
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } block_q8_K;                           // 292 bytes

static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// ---- llama.cpp v1.1.1, verbatim (see the top of the file) ----
static void stock_vec_dot_q4_K_q8_K(int n, float * __restrict__ s, const void * __restrict__ vx, const void * __restrict__ vy) {
    const block_q4_K * __restrict__ x = (const block_q4_K *) vx;
    const block_q8_K * __restrict__ y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);

    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

   for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * __restrict__ q4 = x[i].qs;
        const int8_t  * __restrict__ q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m);

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K/64; ++j) {

            const __m128i scale_l = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_h = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            __m128i q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_0 = _mm_and_si128(q4bits, m4);
            const __m128i q4h_0 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4);
            q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_1 = _mm_and_si128(q4bits, m4);
            const __m128i q4h_1 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4);

            const __m128i q8l_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16l = _mm_maddubs_epi16(q4l_0, q8l_0);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_0 = _mm_add_epi32(sumi_0, p16l);
            const __m128i q8l_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16l = _mm_maddubs_epi16(q4l_1, q8l_1);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_1 = _mm_add_epi32(sumi_1, p16l);

            const __m128i q8h_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16h = _mm_maddubs_epi16(q4h_0, q8h_0);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_0 = _mm_add_epi32(sumi_0, p16h);
            const __m128i q8h_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16h = _mm_maddubs_epi16(q4h_1, q8h_1);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_1 = _mm_add_epi32(sumi_1, p16h);

        }

        __m256 vd = _mm256_set1_ps(d);
        __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);

    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    *s = hsum_float_8(acc) + _mm_cvtss_f32(acc_m);
}

static void stock_vec_dot_q5_K_q8_K(int n, float * __restrict__ s, const void * __restrict__ vx, const void * __restrict__ vy) {
    const block_q5_K * __restrict__ x = (const block_q5_K *) vx;
    const block_q8_K * __restrict__ y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m128i mone  = _mm_set1_epi8(1);
    const __m128i m2 = _mm_set1_epi8(2);

    __m256 acc = _mm256_setzero_ps();

    float summs = 0.f;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * __restrict__ q5 = x[i].qs;
        const int8_t  * __restrict__ q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_extract_epi32(hsum, 0);

        const __m128i hbits_0 = _mm_loadu_si128((const __m128i*)&x[i].qh[0]);
        const __m128i hbits_1 = _mm_loadu_si128((const __m128i*)&x[i].qh[16]);
        __m128i hmask = mone;

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        int bit = 0;

        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K/64; ++j) {

            const __m128i scale_0 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_1 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            const __m128i q5bits_0 = _mm_loadu_si128((const __m128i*)q5); q5 += 16;
            const __m128i q5bits_1 = _mm_loadu_si128((const __m128i*)q5); q5 += 16;

            __m128i q5l_0 = _mm_and_si128(q5bits_0, m4);
            __m128i q5l_1 = _mm_and_si128(q5bits_1, m4);
            __m128i q5h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            __m128i q5h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit++), 4);
            __m128i q5_0  = _mm_add_epi8(q5l_0, q5h_0);
            __m128i q5_1  = _mm_add_epi8(q5l_1, q5h_1);
            hmask = _mm_slli_epi16(hmask, 1);

            __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16_0 = _mm_maddubs_epi16(q5_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm_madd_epi16(scale_0, p16_0);
            p16_1 = _mm_madd_epi16(scale_0, p16_1);

            q5l_0 = _mm_and_si128(_mm_srli_epi16(q5bits_0, 4), m4);
            q5l_1 = _mm_and_si128(_mm_srli_epi16(q5bits_1, 4), m4);
            q5h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            q5h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit++), 4);
            q5_0  = _mm_add_epi8(q5l_0, q5h_0);
            q5_1  = _mm_add_epi8(q5l_1, q5h_1);
            hmask = _mm_slli_epi16(hmask, 1);

            q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16_2 = _mm_maddubs_epi16(q5_0, q8_0);
            __m128i p16_3 = _mm_maddubs_epi16(q5_1, q8_1);
            p16_2 = _mm_madd_epi16(scale_1, p16_2);
            p16_3 = _mm_madd_epi16(scale_1, p16_3);

            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));

        }

        __m256 vd = _mm256_set1_ps(d);
        __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);

    }

    *s = hsum_float_8(acc) + summs;
}
// ---- end of the copies ----

typedef void (*dot_fn)(int, float *, const void *, const void *);
struct job {
    const uint8_t * w; size_t row_bytes; const void * y; float * out; int k, rows; dot_fn fn;
    std::atomic<int> * next; pthread_barrier_t * bar; int reps; double sink;
};

static void * worker(void * arg) {
    job * j = (job *) arg;
    const int chunks = (j->rows + 63) / 64;
    __m256 sink = _mm256_setzero_ps();
    pthread_barrier_wait(j->bar);
    for (int rep = 0; rep < j->reps; rep++) {
        for (;;) {
            const int c = j->next->fetch_add(1) - rep * chunks;
            if (c >= chunks) break;
            const int lo = c * 64, hi = lo + 64 < j->rows ? lo + 64 : j->rows;
            if (!j->fn) {   // a plain read of the same bytes
                const float * p = (const float *) (j->w + (size_t) lo * j->row_bytes);
                const size_t nf = (size_t) (hi - lo) * j->row_bytes / 4;
                __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
                for (size_t i = 0; i + 32 <= nf; i += 32) {
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p + i));
                    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p + i + 8));
                    s2 = _mm256_add_ps(s2, _mm256_loadu_ps(p + i + 16));
                    s3 = _mm256_add_ps(s3, _mm256_loadu_ps(p + i + 24));
                }
                sink = _mm256_add_ps(sink, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
                continue;
            }
            for (int b = lo; b < hi; b += 16) {
                const int e = b + 16 < hi ? b + 16 : hi;
                for (int r = b; r < e; r++) j->fn(j->k, &j->out[r], j->w + (size_t) r * j->row_bytes, j->y);
            }
        }
        pthread_barrier_wait(j->bar);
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

// GB/s of weight bytes, the best of 5 runs of 3 passes
static double measure(int threads, const uint8_t * w, size_t row_bytes, const void * y, float * out, int k, int rows, dot_fn fn) {
    double best = 0;
    for (int t = 0; t < 5; t++) {
        pthread_t tid[64];
        job jobs[64];
        std::atomic<int> next{0};
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned) threads + 1);
        for (int i = 0; i < threads; i++) {
            jobs[i] = job{w, row_bytes, y, out, k, rows, fn, &next, &bar, 3, 0};
            pthread_create(&tid[i], NULL, worker, &jobs[i]);
        }
        pthread_barrier_wait(&bar);
        const double t0 = now();
        for (int r = 0; r < 3; r++) pthread_barrier_wait(&bar);
        const double dt = (now() - t0) / 3;
        for (int i = 0; i < threads; i++) pthread_join(tid[i], NULL);
        pthread_barrier_destroy(&bar);
        const double gbs = (double) rows * row_bytes / dt / 1e9;
        if (gbs > best) best = gbs;
    }
    return best;
}

int main(int argc, char ** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 10;
    const size_t mib = argc > 2 ? (size_t) atol(argv[2]) : 1024;
    const int k = argc > 3 ? atoi(argv[3]) : 2048;
    if (threads < 1 || threads > 64 || k < 256 || k % 256 != 0 || mib < 1) {
        fprintf(stderr, "usage: %s [threads 1-64] [MiB] [K: a multiple of 256]\n", argv[0]);
        return 2;
    }
    const int nb = k / 256;
    const size_t bytes = mib * 1048576;
    uint8_t * w = (uint8_t *) mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(w, bytes, MADV_NOHUGEPAGE);   // as the engine's mapped file: 4 KiB pages
    uint32_t x = 12345;
    for (size_t i = 0; i < bytes; i++) { x = x * 1664525u + 1013904223u; w[i] = (uint8_t) (x >> 24); }
    // block scales: small normal fp16 values, so that nothing overflows to inf (the sums are not checked, only timed)
    block_q8_K * y = (block_q8_K *) calloc((size_t) nb, sizeof(block_q8_K));
    for (int i = 0; i < nb; i++) {
        y[i].d = 0.01f;
        for (int j = 0; j < 256; j++) y[i].qs[j] = (int8_t) ((j * 37) % 255 - 127);
        for (int g = 0; g < 16; g++) { int s = 0; for (int t = 0; t < 16; t++) s += y[i].qs[16 * g + t]; y[i].bsums[g] = (int16_t) s; }
    }
    const struct { const char * name; size_t block; dot_fn fn; } types[] = {
        {"plain read", sizeof(block_q4_K), nullptr},
        {"Q4_K (llama.cpp AVX)", sizeof(block_q4_K), stock_vec_dot_q4_K_q8_K},
        {"Q5_K (llama.cpp AVX)", sizeof(block_q5_K), stock_vec_dot_q5_K_q8_K},
    };
    for (auto & t : types) {
        const size_t row_bytes = t.block * nb;
        const int rows = (int) (bytes / row_bytes);
        if (t.fn) {   // fix the block scales of every block: d and dmin at the start of each block
            for (size_t b = 0; b < (size_t) rows * nb; b++) {
                uint16_t * h = (uint16_t *) (w + b * t.block);
                h[0] = h[1] = 0x2000;   // fp16 2^-7
            }
        }
        float * out = (float *) malloc(sizeof(float) * rows);
        printf("%-22s %7.2f GB/s   (%d threads, %d rows x %d values, %.0f MiB)\n", t.name,
               measure(threads, w, row_bytes, y, out, k, rows, t.fn), threads, rows, k, (double) rows * row_bytes / 1048576.0);
        free(out);
    }
    return 0;
}
