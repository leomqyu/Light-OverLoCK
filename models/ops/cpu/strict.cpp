#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

static void split(const float *x, float *y, int total, int m, int k) {
    const int s = m * k;
#pragma omp for schedule(static)
    for (int i = 0; i < total * m; i++) {
        const float *a = x + (i / m * 4 * m + i % m * 2) * k;
        auto p = y + i * k + 6 * (i / m) * s;
#pragma omp simd
        for (int j = 0; j < k; j++) {
            float A = a[j], B = a[j + k], C = a[j + 2 * s], D = a[j + 2 * s + k];
            float U = C + D, V = U - A;
            p[j] = A;
            p[j + s] = B;
            p[j + 2 * s] = B - V;
            p[j + 3 * s] = D;
            p[j + 4 * s] = U;
            p[j + 5 * s] = V;
            p[j + 6 * s] = A - C;
        }
    }
}
static void merge(const float *x, float *y, int total, int m, int n, const float *b) {
    int s = m * n;
#pragma omp for schedule(static)
    for (int i = 0; i < total * m; i++) {
        const float *a = x + i * n + 6 * (i / m) * s;
        auto p = y + (i / m * 4 * m + i % m * 2) * n;
#pragma omp simd
        for (int j = 0; j < n; j++) {
            float e = a[j], f = a[j + s], g = a[j + 2 * s], h = a[j + 3 * s], l = a[j + 4 * s],
                  u = e + a[j + 5 * s], z = u + a[j + 6 * s];
            p[j] = e + f;
            p[j + n] = (u + l) + g;
            p[j + 2 * s] = z - h;
            p[j + 2 * s + n] = z + l;
            if (b) {
                p[j] += b[j];
                p[j + n] += b[j + n];
                p[j + 2 * s] += b[j];
                p[j + 2 * s + n] += b[j + n];
            }
        }
    }
}

using V = __m512;
extern "C" V _ZGVeN16v_erff(V);
extern "C" V _ZGVeN16v_expf(V);
static inline V gelu(V a) { return .5f * a * (1.f + _ZGVeN16v_erff(a * .7071067811865475f)); }
static inline V sig(V a) { return _mm512_set1_ps(1.f) / (1.f + _ZGVeN16v_expf(_mm512_setzero_ps() - a)); }
struct Op {
    int64_t kind, m, k, n, d;
    float *x, *y, *w, *b, *z, *a, *s, *t;
};
template <int H, int W>
static inline __attribute__((always_inline)) void kernel(const float *a, const float *w, float *c, int k,
                                                         int n, int cols, const float *b) {
    V z[H][W];
#pragma GCC unroll 16
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++)
            z[i][j] = b ? _mm512_loadu_ps(b + 16 * j) : _mm512_setzero_ps();
    for (int t = 0; t < k; ++t) {
        V u[W];
#pragma GCC unroll 4
        for (int j = 0; j < W; j++)
            u[j] = _mm512_loadu_ps(w + t * W * 16 + j * 16);
#pragma GCC unroll 16
        for (int i = 0; i < H; i++) {
            auto x = _mm512_set1_ps(a[i * k + t]);
#pragma GCC unroll 4
            for (int j = 0; j < W; j++)
                z[i][j] = _mm512_fmadd_ps(x, u[j], z[i][j]);
        }
    }
#pragma GCC unroll 16
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            int r = cols - 16 * j;
            if (r >= 16)
                _mm512_storeu_ps(c + i * n + 16 * j, z[i][j]);
            else if (r > 0)
                _mm512_mask_storeu_ps(c + i * n + 16 * j, (1 << r) - 1, z[i][j]);
        }
}
template <int H>
static inline void small(const float *a, const float *w, float *c, int k, int n, int cols, const float *b) {
    __m256 z[H];
#pragma GCC unroll 16
    for (int i = 0; i < H; i++)
        z[i] = b ? _mm256_loadu_ps(b) : _mm256_setzero_ps();
    for (int t = 0; t < k; ++t) {
        auto u = _mm256_loadu_ps(w + t * 16);
#pragma GCC unroll 16
        for (int i = 0; i < H; i++)
            z[i] = _mm256_fmadd_ps(_mm256_set1_ps(a[i * k + t]), u, z[i]);
    }
    for (int i = 0; i < H; i++)
        _mm256_mask_storeu_ps(c + i * n, (1 << cols) - 1, z[i]);
}
template <int W>
static void batch(const float *a, const float *w, float *c, int m, int n, int k, int r, const float *b) {
    constexpr int h = W == 2 ? 12 : 16;
    int nb = (n + W * 16 - 1) / (W * 16);
    int groups = std::min((m + h - 1) / h, std::max(1, (omp_get_num_threads() * 3) / (nb * r)));
#pragma omp for schedule(static)
    for (int u = 0; u < r * nb * groups; u++) {
        int idx = u / groups, g = u % groups;
        int i = idx / nb, j = (idx % nb) * W * 16;
        auto A = a + i * m * k;
        auto B = w + idx * k * W * 16;
        auto C = c + i * m * n + j;
        int row = (g * ((m + h - 1) / h) / groups) * h;
        int end = std::min(m, ((g + 1) * ((m + h - 1) / h) / groups) * h);
        auto bias = b ? b + j : nullptr;
        if (W == 1 && n - j <= 8) {
            for (; row + 12 <= end; row += 12)
                small<12>(A + row * k, B, C + row * n, k, n, n - j, bias);
            for (; row < end; ++row)
                small<1>(A + row * k, B, C + row * n, k, n, n - j, bias);
        } else {
            for (; row + h <= end; row += h)
                kernel<h, W>(A + row * k, B, C + row * n, k, n, n - j, bias);
            for (; row + 6 <= end; row += 6)
                kernel<6, W>(A + row * k, B, C + row * n, k, n, n - j, bias);
            for (; row + 3 <= end; row += 3)
                kernel<3, W>(A + row * k, B, C + row * n, k, n, n - j, bias);
            for (; row < end; row++)
                kernel<1, W>(A + row * k, B, C + row * n, k, n, n - j, bias);
        }
    }
}
static void product(const float *x, const float *w, const float *b, float *y, float *buf, int m, int k,
                    int n, int d) {
    const int r = d == 1 ? 7 : 49;
    if (!d) {
        if (n % 32)
            batch<1>(x, w, y, m, n, k, 1, b);
        else
            batch<2>(x, w, y, m, n, k, 1, b);
        return;
    }
    float *a = buf, *c = buf + r * m * k, *tmp = c + r * m * n;
    if (d == 1)
        split(x, a, 1, m, k);
    else {
        split(x, tmp, 1, 2 * m, 2 * k);
        split(tmp, a, 7, m, k);
    }
    if (n % 32)
        batch<1>(a, w, c, m, n, k, r, nullptr);
    else
        batch<2>(a, w, c, m, n, k, r, nullptr);
    if (d == 1)
        merge(c, y, 1, m, n, b);
    else {
        merge(c, tmp, 7, m, n, nullptr);
        merge(tmp, y, 1, 2 * m, 2 * n, b);
    }
}
static void attention(const Op &o, float *buf) {
    int n = o.m, c = o.k, p = (n + 15) & -16, h = c / 16, stride = (o.b ? 3 : 4) * c;
    auto q = buf, k = q + p * c, v = k + p * c;
#pragma omp for schedule(static)
    for (int block = 0; block < h * p; ++block) {
        int a = block / p * 16, i = block % p;
        auto z = _mm512_setzero_ps();
        V Q = z, K = z, D = z;
        if (i < n) {
            int j = i * c + a;
            auto u = o.x + i * stride + a;
            Q = _mm512_loadu_ps(u);
            D = _mm512_loadu_ps(u + stride - 2 * c);
            if (o.b) {
                Q += _mm512_loadu_ps(o.b + j);
                K = _mm512_loadu_ps(o.b + j + n * c);
                D += _mm512_loadu_ps(o.b + j + 2 * n * c);
            } else
                K = _mm512_loadu_ps(u + c);
            auto phase = _mm512_loadu_ps(o.w + j * 2);
            auto phase1 = _mm512_loadu_ps(o.w + j * 2 + 16);
            auto rot = [&](V t) {
                return _mm512_fmaddsub_ps(t, phase, _mm512_permute_ps(t, 0xb1) * phase1);
            };
            Q = rot(Q);
            K = rot(K);
        }
        _mm512_storeu_ps(q + block * 16, Q);
        _mm512_storeu_ps(v + block * 16, D);
        auto ix = _mm512_mullo_epi32(
            _mm512_set1_epi32(p), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        _mm512_i32scatter_ps(k + a * p + i, ix, K, 4);
    }
    int groups = (n + 7) / 8;
#pragma omp for schedule(static)
    for (int block = 0; block < h * groups; block++) {
        int a = block / groups * 16, start = block % groups * 8;
        alignas(64) float scores[8][256];
        auto A = q + a * p + start * 16;
        for (int j = 0; j < p; j += 16) {
            V dot[8] = {};
            for (int l = 0; l < 16; l++) {
                auto u = _mm512_loadu_ps(k + (a + l) * p + j);
#pragma GCC unroll 8
                for (int row = 0; row < 8; row++)
                    dot[row] = _mm512_fmadd_ps(_mm512_set1_ps(A[row * 16 + l]), u, dot[row]);
            }
            for (int row = 0; row < 8; row++)
                _mm512_store_ps(scores[row] + j, dot[row]);
        }
        float inv[8];
        for (int row = 0; row < 8; row++) {
            auto t = scores[row];
            auto mx = _mm512_set1_ps(-INFINITY);
            int j = p - 16;
            auto u = _mm512_mask_mov_ps(mx, (__mmask16)((1u << (n - j)) - 1), _mm512_load_ps(t + j));
            _mm512_store_ps(t + j, u);
            for (j = 0; j < p; j += 16)
                mx = _mm512_max_ps(mx, _mm512_load_ps(t + j));
            mx = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
            V sum = _mm512_setzero_ps();
            for (j = 0; j < p; j += 16) {
                auto l = _ZGVeN16v_expf((_mm512_load_ps(t + j) - mx) * 0.25f);
                sum += l;
                _mm512_store_ps(t + j, l);
            }
            inv[row] = 1.f / _mm512_reduce_add_ps(sum);
        }
        V val[8] = {};
        for (int j = 0; j < n; j++) {
            auto u = _mm512_loadu_ps(v + a * p + j * 16);
#pragma GCC unroll 8
            for (int row = 0; row < 8; row++)
                val[row] = _mm512_fmadd_ps(_mm512_set1_ps(scores[row][j]), u, val[row]);
        }
        for (int r = 0; r < std::min(n - start, 8); r++) {
            V g = _mm512_loadu_ps(o.x + (start + r + 1) * stride - c + a);
            _mm512_storeu_ps(o.y + (start + r) * c + a, val[r] * inv[r] * sig(g));
        }
    }
}
static void norm(const Op &o, float *buf) {
    int n = o.m, c = o.k, parts = (n + 1023) / 1024;
#pragma omp for schedule(static)
    for (int u = 0; u < parts; u++) {
        V s = {}, q = {};
        for (int i = u * 1024; i < std::min(n, u * 1024 + 1024); i += 16) {
            auto a = _mm512_loadu_ps(o.x + i);
            s += a;
            q = _mm512_fmadd_ps(a, a, q);
        }
        buf[u * 2] = _mm512_reduce_add_ps(s);
        buf[u * 2 + 1] = _mm512_reduce_add_ps(q);
    }
    double sum = 0, square = 0;
    for (int u = 0; u < parts; u++) {
        sum += buf[u * 2];
        square += buf[u * 2 + 1];
    }
    double avg = sum / n;
    auto mean = _mm512_set1_ps(avg);
    auto inv = _mm512_set1_ps(1. / std::sqrt(std::max(0., square / n - avg * avg) + 1.e-5));
#pragma omp for schedule(static)
    for (int i = 0; i < n; i += c)
        for (int j = 0; j < c; j += 16) {
            auto x = (_mm512_loadu_ps(o.x + i + j) - mean) * inv;
            _mm512_storeu_ps(o.y + i + j,
                             _mm512_fmadd_ps(x, _mm512_loadu_ps(o.w + j), _mm512_loadu_ps(o.b + j)));
        }
}
static void depth(const Op &o) {
    int h = o.m, c = o.k, t = o.n, k = o.d, r = k / 2;
#pragma omp for collapse(2) schedule(static)
    for (int i = 0; i < h; i++)
        for (int a = t; a < c; a += 16) {
            V val[56];
            for (int j = 0; j < h; ++j)
                val[j] = _mm512_loadu_ps(o.b + a - t);
            for (int u = std::max(0, r - i); u < std::min(k, h + r - i); ++u) {
                const float *p = o.x + (i + u - r) * c * h + a;
                for (int v = 0; v < k; v++) {
                    auto g = _mm512_loadu_ps(o.w + (u * k + v) * (c - t) + a - t);
                    for (int j = std::max(0, r - v); j < std::min(h, h + r - v); j++)
                        val[j] = _mm512_fmadd_ps(g, _mm512_loadu_ps(p + (j + v - r) * c), val[j]);
                }
            }
            for (int j = 0; j < h; j++)
                _mm512_storeu_ps(o.y + (i * h + j) * c + a, val[j]);
        }
}
static_assert(sizeof(Op) == 13 * sizeof(int64_t));
extern "C" void infer(Op *ops, int num, float *buf, int threads) {
#pragma omp parallel num_threads(threads)
    {
        for (int idx = 0; idx < num; idx++) {

            auto &o = ops[idx];
            int m = o.m, k = o.k, n = o.n, d = o.d;
            auto x = o.x, y = o.y;
            if (o.kind == 0)
                product(x, o.w, o.b, y, buf, m, k, n, d);
            if (o.kind == 1)
                norm(o, buf);
            if (o.kind == 2)
                depth(o);
            if (o.kind == 3)
                attention(o, buf);
            if (o.kind == 4) {
#pragma omp for schedule(static)
                for (int i = 0; i < m; i += 16)
                    _mm512_storeu_ps(y + i, gelu(_mm512_loadu_ps(x + i)));
            }
            if (o.kind == 5) {
#pragma omp for schedule(static)
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < k; j += 16) {
                        auto a = _mm512_loadu_ps(x + i * k * 2 + j);
                        _mm512_storeu_ps(y + i * k + j,
                                         a * sig(a) * _mm512_loadu_ps(x + i * k * 2 + j + k));
                    }
            }
            if (o.kind == 6) {
#pragma omp for schedule(static)
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < m; j++) {
                        auto z = y + (i * m + j) * 9 * k;
                        for (int u = 0; u < 3; u++) {
                            int a = 2 * i - 1 + u;
                            if (a < 0)
                                std::memset(z, 0, 3 * k * 4);
                            else if (!j) {
                                std::memset(z, 0, k * 4);
                                std::memcpy(z + k, x + a * 2 * m * k, 2 * k * 4);
                            } else
                                std::memcpy(z, x + (a * 2 * m + 2 * j - 1) * k, 3 * k * 4);
                            z += 3 * k;
                        }
                    }
            }
            if (o.kind == 7) {
#pragma omp for schedule(static)
                for (int i = 0; i < m + d; i++) {
                    if (i < m)
                        std::memcpy(y + i * n, x + i * k, n * 4);
                    else
                        std::memset(y + i * n, 0, n * 4);
                }
            }
            if (o.kind == 8) {
#pragma omp for schedule(static)
                for (int i = 0; i < m; i++) {
                    int j = 0;
                    for (; j < n; j += 16) {
                        auto z = _mm512_fmadd_ps(_mm512_loadu_ps(o.w + j), _mm512_loadu_ps(o.a + i * n + j),
                                                 _mm512_loadu_ps(o.b + j));
                        _mm512_storeu_ps(y + i * k + j, z + _mm512_loadu_ps(x + i * k + j));
                    }
                    for (; j < k; j += 16)
                        _mm512_storeu_ps(y + i * k + j,
                                         _mm512_loadu_ps(x + i * k + j) + _mm512_loadu_ps(o.z + i * k + j));
                }
            }
            if (o.kind == 9) {
#pragma omp for schedule(static)
                for (int j = 0; j < k; j += 16) {
                    V u[4] = {};
                    for (int i = 0; i < m; i++)
                        u[i % 4] += _mm512_loadu_ps(x + i * k + j);
                    _mm512_storeu_ps(y + j, ((u[0] + u[1]) + (u[2] + u[3])) * (1.f / m));
                }
            }
            if (o.kind == 10) {
#pragma omp for schedule(static)
                for (int j = 0; j < n; j++) {
                    auto w = o.w + j * k;
                    V u = {};
                    int i = 0;
                    for (; i + 16 <= k; i += 16)
                        u = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i), u);
                    float v = _mm512_reduce_add_ps(u) + o.b[j];
                    for (; i < k; i++)
                        v += x[i] * w[i];
                    y[j] = d ? std::max(v, 0.f) : v;
                }
            }
            if (o.kind == 11) {
#pragma omp for schedule(static)
                for (int j = 0; j < k; j += 16) {
                    auto u = sig(_mm512_loadu_ps(o.z + j));
                    for (int i = 0; i < m; i++)
                        _mm512_storeu_ps(y + i * k + j, u * _mm512_loadu_ps(x + i * k + j));
                }
            }
        }
    }
}
