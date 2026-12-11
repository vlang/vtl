#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void matmul_f32_blocked(int n, const float * restrict a, const float * restrict b,
                               float * restrict c) {
    memset(c, 0, (size_t)n * (size_t)n * sizeof(float));
    const int BS = 64;
    for (int i0 = 0; i0 < n; i0 += BS) {
        int i1 = (i0 + BS < n) ? (i0 + BS) : n;
        for (int k0 = 0; k0 < n; k0 += BS) {
            int k1 = (k0 + BS < n) ? (k0 + BS) : n;
            for (int j0 = 0; j0 < n; j0 += BS) {
                int j1 = (j0 + BS < n) ? (j0 + BS) : n;
                for (int i = i0; i < i1; ++i) {
                    float * restrict ci = c + (size_t)i * n;
                    for (int k = k0; k < k1; ++k) {
                        float aik = a[(size_t)i * n + k];
                        const float * restrict bk = b + (size_t)k * n;
                        for (int j = j0; j < j1; ++j) {
                            ci[j] += aik * bk[j];
                        }
                    }
                }
            }
        }
    }
}

static void bench_matmul(int n, int warmups, int iters) {
    size_t sz = (size_t)n * (size_t)n;
    float *a = (float *)aligned_alloc(64, sz * sizeof(float));
    float *b = (float *)aligned_alloc(64, sz * sizeof(float));
    float *c = (float *)aligned_alloc(64, sz * sizeof(float));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[(size_t)i * n + j] = (float)((i * 17 + j * 13) % 997 + 1) / 997.0f;
            b[(size_t)i * n + j] = (float)((i * 7 + j * 19) % 991 + 1) / 991.0f;
        }
    }
    for (int w = 0; w < warmups; ++w) {
        matmul_f32_blocked(n, a, b, c);
    }
    double sum_ms = 0.0, min_ms = 1e30, chk = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ns();
        matmul_f32_blocked(n, a, b, c);
        double ms = (now_ns() - t0) / 1e6;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        chk += (double)c[0] + (double)c[(size_t)n * n / 2 + n / 2];
    }
    double mean_ms = sum_ms / iters;
    double gflops = (2.0 * (double)n * (double)n * (double)n) / (mean_ms * 1e6);
    printf("{\"name\":\"c_matmul_f32_%d\",\"shape\":\"%dx%d\",\"mean_ms\":%.6f,\"min_ms\":%.6f,\"metric\":%.6f,\"unit\":\"GFLOP/s\",\"checksum\":%.6f}\n",
           n, n, n, mean_ms, min_ms, gflops, chk);
    free(a);
    free(b);
    free(c);
}

static void rms_norm_f32(const float * restrict x, const float * restrict w,
                         float * restrict out, int blocks, int dim, float eps) {
    for (int b = 0; b < blocks; ++b) {
        const float * restrict xb = x + (size_t)b * dim;
        float * restrict ob = out + (size_t)b * dim;
        double sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            double v = (double)xb[i];
            sq += v * v;
        }
        float inv_rms = (float)(1.0 / sqrt(sq / (double)dim + (double)eps));
        for (int i = 0; i < dim; ++i) {
            ob[i] = xb[i] * inv_rms * w[i];
        }
    }
}

static void bench_rms_norm(int warmups, int iters) {
    int blocks = 1 * 8 * 256;
    int dim = 64;
    int total = blocks * dim;
    float *x = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *w = (float *)aligned_alloc(64, (size_t)dim * sizeof(float));
    float *out = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    for (int i = 0; i < total; ++i) {
        x[i] = (float)((i * 19) % 43 - 21) / 21.0f;
    }
    for (int i = 0; i < dim; ++i) {
        w[i] = 0.5f + (float)i / 64.0f;
    }
    for (int i = 0; i < warmups; ++i) {
        rms_norm_f32(x, w, out, blocks, dim, 1e-5f);
    }
    double sum_ms = 0.0, min_ms = 1e30, chk = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ns();
        rms_norm_f32(x, w, out, blocks, dim, 1e-5f);
        double ms = (now_ns() - t0) / 1e6;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (it == 0) {
            for (int i = 0; i < total; ++i) chk += (double)out[i];
        }
    }
    double mean_ms = sum_ms / iters;
    double gb_s = (2.0 * (double)total * 4.0) / (mean_ms * 1e6);
    printf("{\"name\":\"c_rms_norm_f32\",\"shape\":\"1x8x256x64\",\"mean_ms\":%.6f,\"min_ms\":%.6f,\"metric\":%.6f,\"unit\":\"GB/s\",\"checksum\":%.6f}\n",
           mean_ms, min_ms, gb_s, chk);
    free(x);
    free(w);
    free(out);
}

static void softmax_f32(const float * restrict x, float * restrict out, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float * restrict xr = x + (size_t)r * cols;
        float * restrict orow = out + (size_t)r * cols;
        float mx = xr[0];
        for (int c = 1; c < cols; ++c) {
            if (xr[c] > mx) mx = xr[c];
        }
        float esum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float e = expf(xr[c] - mx);
            orow[c] = e;
            esum += e;
        }
        float inv = 1.0f / esum;
        for (int c = 0; c < cols; ++c) {
            orow[c] *= inv;
        }
    }
}

static void bench_softmax(int warmups, int iters) {
    int rows = 1 * 8 * 256;
    int cols = 64;
    int total = rows * cols;
    float *x = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *out = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    for (int i = 0; i < total; ++i) {
        x[i] = (float)((i * 17) % 37 - 18) / 18.0f;
    }
    for (int i = 0; i < warmups; ++i) {
        softmax_f32(x, out, rows, cols);
    }
    double sum_ms = 0.0, min_ms = 1e30, chk = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ns();
        softmax_f32(x, out, rows, cols);
        double ms = (now_ns() - t0) / 1e6;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (it == 0) {
            for (int i = 0; i < total; ++i) chk += (double)out[i];
        }
    }
    double mean_ms = sum_ms / iters;
    double gb_s = (2.0 * (double)total * 4.0) / (mean_ms * 1e6);
    printf("{\"name\":\"c_softmax_f32\",\"shape\":\"1x8x256x64\",\"mean_ms\":%.6f,\"min_ms\":%.6f,\"metric\":%.6f,\"unit\":\"GB/s\",\"checksum\":%.6f}\n",
           mean_ms, min_ms, gb_s, chk);
    free(x);
    free(out);
}

static void causal_sdpa_f32(const float * restrict q, const float * restrict k,
                            const float * restrict v, float * restrict out,
                            int heads, int seq, int dim) {
    float scale = 1.0f / sqrtf((float)dim);
    float *scores = (float *)aligned_alloc(64, (size_t)seq * sizeof(float));
    for (int h = 0; h < heads; ++h) {
        const float *qh = q + (size_t)h * seq * dim;
        const float *kh = k + (size_t)h * seq * dim;
        const float *vh = v + (size_t)h * seq * dim;
        float *oh = out + (size_t)h * seq * dim;
        for (int i = 0; i < seq; ++i) {
            const float *qi = qh + (size_t)i * dim;
            float mx = -1e38f;
            for (int j = 0; j <= i; ++j) {
                const float *kj = kh + (size_t)j * dim;
                float dot = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    dot += qi[d] * kj[d];
                }
                float s = dot * scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            float esum = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float e = expf(scores[j] - mx);
                scores[j] = e;
                esum += e;
            }
            float inv = 1.0f / esum;
            float *oi = oh + (size_t)i * dim;
            memset(oi, 0, (size_t)dim * sizeof(float));
            for (int j = 0; j <= i; ++j) {
                float w = scores[j] * inv;
                const float *vj = vh + (size_t)j * dim;
                for (int d = 0; d < dim; ++d) {
                    oi[d] += w * vj[d];
                }
            }
        }
    }
    free(scores);
}

static void bench_causal_sdpa(int warmups, int iters) {
    int heads = 8, seq = 256, dim = 64;
    int total = heads * seq * dim;
    float *q = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *k = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *v = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    float *out = (float *)aligned_alloc(64, (size_t)total * sizeof(float));
    for (int i = 0; i < total; ++i) {
        q[i] = (float)((i * 13) % 31 - 15) / 15.0f;
        k[i] = (float)((i * 17) % 29 - 14) / 14.0f;
        v[i] = (float)((i * 23) % 37 - 18) / 18.0f;
    }
    for (int i = 0; i < warmups; ++i) {
        causal_sdpa_f32(q, k, v, out, heads, seq, dim);
    }
    double sum_ms = 0.0, min_ms = 1e30, chk = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ns();
        causal_sdpa_f32(q, k, v, out, heads, seq, dim);
        double ms = (now_ns() - t0) / 1e6;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (it == 0) {
            for (int i = 0; i < total; ++i) chk += (double)out[i];
        }
    }
    double mean_ms = sum_ms / iters;
    double gflops = (2.0 * (double)heads * (double)seq * (double)seq * (double)dim) / (mean_ms * 1e6);
    printf("{\"name\":\"c_causal_sdpa_f32\",\"shape\":\"1x8x256x64\",\"mean_ms\":%.6f,\"min_ms\":%.6f,\"metric\":%.6f,\"unit\":\"GFLOP/s\",\"checksum\":%.6f}\n",
           mean_ms, min_ms, gflops, chk);
    free(q);
    free(k);
    free(v);
    free(out);
}

int main(void) {
    bench_matmul(512, 3, 10);
    bench_matmul(1024, 2, 5);
    bench_rms_norm(5, 20);
    bench_softmax(5, 20);
    bench_causal_sdpa(3, 10);
    return 0;
}
