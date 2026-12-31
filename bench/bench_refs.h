#pragma once
// CPU references for OpenNR_Bench per-element micro-benchmarks.
// Shared by the benchmark and by tests/test_bench_refs.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opennr_refs {

inline uint16_t F32ToF16(float f) {
    uint32_t x = 0; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half = ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return (uint16_t)(sign | half);
}

inline float F16ToF32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f; memcpy(&f, &x, 4);
    return f;
}

inline float RoundF16(float f) { return F16ToF32(F32ToF16(f)); }

inline float Silu(float x) { return x / (1.0f + expf(-x)); }

inline float Ftz16(float x) { return (fabsf(x) < 6.103515625e-5f) ? 0.0f : x; }

// OpenNR Enhancer gelu (erf approximation used by the generated enhancer shaders)
inline float GeluEnh(float x) {
    if (x < -4.5f) return 0.0f;
    float z = fabsf(x) * 0.70710678118654752f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * expf(-z * z);
    return Ftz16(0.5f * x * (1.0f + (x >= 0 ? y : -y)));
}

// ---- W8A8 GEMM: Y[m,n] = sum_k A[m,k] * W[n,k] * aScale[m] * wScale[n] ----
// A int8 [M,K], W int8 raw [N,K]. Only rows [0,rows) and cols [0,cols) are evaluated.
inline void RefW8A8(const int8_t* A, const int8_t* W, const float* aScale, const float* wScale,
                    uint32_t M, uint32_t N, uint32_t K, uint32_t rows, uint32_t cols, std::vector<float>& Y) {
    rows = std::min(rows, M); cols = std::min(cols, N);
    Y.assign((size_t)rows * cols, 0.0f);
    for (uint32_t m = 0; m < rows; m++) {
        for (uint32_t n = 0; n < cols; n++) {
            int32_t acc = 0;
            const int8_t* a = A + (size_t)m * K;
            const int8_t* w = W + (size_t)n * K;
            for (uint32_t k = 0; k < K; k++) acc += (int32_t)a[k] * (int32_t)w[k];
            Y[(size_t)m * cols + n] = (float)acc * aScale[m] * wScale[n];
        }
    }
}

// cs_6_2 fallback linear is W8A16: activations stay FP16, weights INT8 * wScale.
inline void RefW8A16(const float* A, const int8_t* W, const float* wScale,
                     uint32_t M, uint32_t N, uint32_t K, uint32_t rows, uint32_t cols, std::vector<float>& Y) {
    rows = std::min(rows, M); cols = std::min(cols, N);
    Y.assign((size_t)rows * cols, 0.0f);
    for (uint32_t m = 0; m < rows; m++) {
        for (uint32_t n = 0; n < cols; n++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += (double)A[(size_t)m * K + k] * (double)W[(size_t)n * K + k];
            Y[(size_t)m * cols + n] = (float)acc * wScale[n];
        }
    }
}

// W4A8: symmetric INT4 with per-group integer scale, group size 64.
inline void QuantW4(const int8_t* W, uint32_t N, uint32_t K, std::vector<int8_t>& q4, std::vector<uint8_t>& sInt) {
    const uint32_t G = 64, nG = K / G;
    q4.assign((size_t)N * K, 0);
    sInt.assign((size_t)N * nG, 0);
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < nG; g++) {
            int mx = 0;
            for (uint32_t i = 0; i < G; i++) mx = std::max(mx, std::abs((int)W[(size_t)n * K + g * G + i]));
            uint32_t s = (mx > 0) ? std::min(18u, std::max(1u, (uint32_t)((mx + 5) / 7))) : 0u;
            sInt[(size_t)n * nG + g] = (uint8_t)s;
            float inv = s ? 1.0f / (float)s : 0.0f;
            for (uint32_t i = 0; i < G; i++) {
                int q = (s && n < N) ? (int)std::nearbyint((float)W[(size_t)n * K + g * G + i] * inv) : 0;
                q = std::max(-7, std::min(7, q));
                q4[(size_t)n * K + g * G + i] = (int8_t)q;
            }
        }
    }
}

inline void RefW4A8(const int8_t* A, const int8_t* q4, const uint8_t* sInt, const float* aScale, const float* wScale,
                    uint32_t M, uint32_t N, uint32_t K, uint32_t rows, uint32_t cols, std::vector<float>& Y) {
    const uint32_t G = 64, nG = K / G;
    rows = std::min(rows, M); cols = std::min(cols, N);
    Y.assign((size_t)rows * cols, 0.0f);
    for (uint32_t m = 0; m < rows; m++) {
        for (uint32_t n = 0; n < cols; n++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                int w = (int)q4[(size_t)n * K + k] * (int)sInt[(size_t)n * nG + k / G];
                acc += (double)A[(size_t)m * K + k] * (double)w;
            }
            Y[(size_t)m * cols + n] = (float)(acc * aScale[m] * wScale[n]);
        }
    }
}

// Pack INT4 [N/128][K][64B] + UINT8 group scales [N/128][K/64][128B] placed at gsDstOff.
inline std::vector<uint8_t> PackW4(const int8_t* q4, const uint8_t* sInt, uint32_t N, uint32_t K, uint32_t gsDstOff) {
    const uint32_t tiles = (N + 127) / 128, nG = K / 64;
    std::vector<uint8_t> out((size_t)gsDstOff + (size_t)tiles * nG * 128, 0);
    for (uint32_t tn = 0; tn < tiles; tn++) {
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t nb = 0; nb < 128; nb++) {
                uint32_t n = tn * 128 + nb;
                uint8_t q = (n < N) ? (uint8_t)(q4[(size_t)n * K + k] & 0xF) : 0;
                size_t byteIdx = ((size_t)tn * K + k) * 64 + (nb & 3) + ((nb >> 3) * 4);
                if (nb & 4) out[byteIdx] |= (uint8_t)(q << 4); else out[byteIdx] |= q;
            }
        }
        for (uint32_t g = 0; g < nG; g++)
            for (uint32_t nb = 0; nb < 128; nb++) {
                uint32_t n = tn * 128 + nb;
                out[(size_t)gsDstOff + ((size_t)tn * nG + g) * 128 + nb] = (n < N) ? sInt[(size_t)n * nG + g] : 0;
            }
    }
    return out;
}

// W8 row-major packed [N/128][K][128]
inline std::vector<int8_t> PackW8Row(const int8_t* W, uint32_t N, uint32_t K) {
    uint32_t tiles = (N + 127) / 128;
    std::vector<int8_t> out((size_t)tiles * K * 128, 0);
    for (uint32_t n = 0; n < N; n++)
        for (uint32_t k = 0; k < K; k++)
            out[((size_t)(n / 128) * K + k) * 128 + (n % 128)] = W[(size_t)n * K + k];
    return out;
}

// W8 col-major tiles [N/128][K/32][128][32]
inline std::vector<int8_t> PackW8Col(const int8_t* W, uint32_t N, uint32_t K) {
    uint32_t tiles = (N + 127) / 128, kt = K / 32;
    std::vector<int8_t> out((size_t)tiles * kt * 128 * 32, 0);
    for (uint32_t n = 0; n < N; n++)
        for (uint32_t k = 0; k < K; k++)
            out[(((size_t)(n / 128) * kt + k / 32) * 128 + (n % 128)) * 32 + (k % 32)] = W[(size_t)n * K + k];
    return out;
}

// ---- Attention ----
// Q,K,V token-major [S,H,D]. Computes queries [0,nq) of heads [0,nh). out [nq, nh, D] in that order.
inline void RefAttention(const float* Q, const float* K, const float* V, uint32_t S, uint32_t H, uint32_t D,
                         uint32_t nq, uint32_t nh, std::vector<float>& O) {
    nq = std::min(nq, S); nh = std::min(nh, H);
    O.assign((size_t)nq * nh * D, 0.0f);
    std::vector<double> sc(S);
    const double scale = 1.0 / sqrt((double)D);
    for (uint32_t h = 0; h < nh; h++) {
        for (uint32_t qi = 0; qi < nq; qi++) {
            double mx = -1e300;
            for (uint32_t t = 0; t < S; t++) {
                double s = 0;
                for (uint32_t d = 0; d < D; d++)
                    s += (double)Q[((size_t)qi * H + h) * D + d] * (double)K[((size_t)t * H + h) * D + d];
                sc[t] = s * scale;
                mx = std::max(mx, sc[t]);
            }
            double sum = 0;
            for (uint32_t t = 0; t < S; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
            for (uint32_t d = 0; d < D; d++) {
                double o = 0;
                for (uint32_t t = 0; t < S; t++) o += sc[t] * (double)V[((size_t)t * H + h) * D + d];
                O[((size_t)qi * nh + h) * D + d] = (float)(o / sum);
            }
        }
    }
}

// VAE mid attention: channel-major [D,N]. Single head, scale 1/sqrt(D).
inline void RefVaeAttn(const float* Q, const float* K, const float* V, uint32_t N, uint32_t D, uint32_t nq, std::vector<float>& O) {
    nq = std::min(nq, N);
    O.assign((size_t)D * nq, 0.0f);
    std::vector<double> sc(N);
    const double scale = 1.0 / sqrt((double)D);
    for (uint32_t qi = 0; qi < nq; qi++) {
        double mx = -1e300;
        for (uint32_t t = 0; t < N; t++) {
            double s = 0;
            for (uint32_t d = 0; d < D; d++) s += (double)Q[(size_t)d * N + qi] * (double)K[(size_t)d * N + t];
            sc[t] = s * scale; mx = std::max(mx, sc[t]);
        }
        double sum = 0;
        for (uint32_t t = 0; t < N; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
        for (uint32_t d = 0; d < D; d++) {
            double o = 0;
            for (uint32_t t = 0; t < N; t++) o += sc[t] * (double)V[(size_t)d * N + t];
            O[(size_t)d * nq + qi] = (float)(o / sum);
        }
    }
}

// ---- Conv2d NCHW ----
struct ConvSpec {
    uint32_t Cin = 0, Cout = 0, Hin = 0, Win = 0, Hout = 0, Wout = 0;
    uint32_t stride = 1, kh = 3;
    bool asymPad = false;
    bool inGn = false, inSilu = false;
};

// X NCHW fp16-rounded floats. W [Cout][Cin][kh][kw]. bias [Cout] or null.
// gnSc/gnSh per input channel when inGn.
inline float RefConvPixel(const ConvSpec& c, const float* X, const float* W, const float* bias,
                          const float* gnSc, const float* gnSh, uint32_t oc, uint32_t oy, uint32_t ox) {
    int pad = (c.stride == 2) ? (c.asymPad ? 0 : -1) : (c.kh == 1 ? 0 : -1);
    double acc = bias ? bias[oc] : 0.0;
    for (uint32_t ic = 0; ic < c.Cin; ic++) {
        for (uint32_t ky = 0; ky < c.kh; ky++) {
            for (uint32_t kx = 0; kx < c.kh; kx++) {
                int iy = (int)(oy * c.stride) + pad + (int)ky;
                int ix = (int)(ox * c.stride) + pad + (int)kx;
                if (iy < 0 || ix < 0 || iy >= (int)c.Hin || ix >= (int)c.Win) continue;
                float v = X[((size_t)ic * c.Hin + iy) * c.Win + ix];
                if (c.inGn) {
                    v = v * gnSc[ic] + gnSh[ic];
                    if (c.inSilu) v = Silu(v);
                    v = RoundF16(v);
                }
                acc += (double)v * (double)W[(((size_t)oc * c.Cin + ic) * c.kh + ky) * c.kh + kx];
            }
        }
    }
    return (float)acc;
}

// GroupNorm statistics -> per-channel affine, matching conv2d.hlsl op 6/8.
inline void RefGnAffine(const float* X, uint32_t C, uint32_t H, uint32_t W, uint32_t groups,
                        const float* gw, const float* gb, std::vector<float>& sc, std::vector<float>& sh) {
    sc.assign(C, 0); sh.assign(C, 0);
    uint32_t cpg = C / groups;
    double eps = (groups == 4) ? 1e-5 : 1e-6;
    double total = (double)cpg * H * W;
    for (uint32_t g = 0; g < groups; g++) {
        double sum = 0, sq = 0;
        for (uint32_t c = g * cpg; c < (g + 1) * cpg; c++)
            for (uint32_t i = 0; i < H * W; i++) { double v = X[(size_t)c * H * W + i]; sum += v; sq += v * v; }
        double mean = sum / total;
        double var = std::max(sq / total - mean * mean, 0.0);
        double inv = 1.0 / sqrt(var + eps);
        for (uint32_t c = g * cpg; c < (g + 1) * cpg; c++) {
            sc[c] = (float)(inv * gw[c]);
            sh[c] = (float)(gb[c] - mean * inv * gw[c]);
        }
    }
}

// ---- elementwise ----
inline void RefQkNormRope(const float* X, const float* w, const float* cs, const float* sn, uint32_t D, std::vector<float>& Y) {
    double ss = 0;
    for (uint32_t d = 0; d < D; d++) ss += (double)X[d] * X[d];
    double inv = 1.0 / sqrt(ss / D + 1e-6);
    Y.assign(D, 0);
    for (uint32_t t = 0; t < D / 2; t++) {
        float x0 = (float)(X[2 * t] * inv * w[2 * t]);
        float x1 = (float)(X[2 * t + 1] * inv * w[2 * t + 1]);
        Y[2 * t] = x0 * cs[2 * t] - x1 * sn[2 * t];
        Y[2 * t + 1] = x1 * cs[2 * t + 1] + x0 * sn[2 * t + 1];
    }
}

inline void RefQuantRow(const float* X, uint32_t K, std::vector<int8_t>& q, float& scale) {
    float mx = 0;
    for (uint32_t k = 0; k < K; k++) mx = std::max(mx, fabsf(X[k]));
    scale = std::max(mx / 127.0f, 1e-8f);
    q.assign(K, 0);
    for (uint32_t k = 0; k < K; k++) {
        int v = (int)std::nearbyint(X[k] / scale);
        q[k] = (int8_t)std::max(-127, std::min(127, v));
    }
}

// SwiGLU: input [M, 2*mlpH] laid out [gate | value] per row, output silu(gate)*value.
inline float RefSwiglu(float gate, float val) { return Silu(gate) * val; }

// ---- OpenNR Enhancer dense conv, NHWC with 1-pixel halo ----
struct EnhConvSpec {
    uint32_t inOff = 0, outOff = 0, wOff = 0, bOff = 0;
    uint32_t inRowStride = 0, inPixStride = 0, outRowStride = 0, outPixStride = 0;
    uint32_t Cin = 0, Cout = 0, H = 0, W = 0;
    uint32_t stride = 1, taps = 9;
    bool haloIn = true, haloOut = true;
    bool gelu = true;
};

// Reads fp16 from a byte image. ref(y,x,c) returned in out.
inline float RefEnhConvPixel(const EnhConvSpec& s, const uint8_t* ar, const uint8_t* wb, uint32_t y, uint32_t x, uint32_t c) {
    auto ld = [](const uint8_t* p, size_t off) { uint16_t h; memcpy(&h, p + off, 2); return F16ToF32(h); };
    uint32_t n = c / 16, cl = c % 16;
    uint32_t kc = s.Cin / 16, ng = s.Cout / 16;
    double acc = ld(wb, s.bOff + n * 256 + cl * 2);
    uint32_t side = (s.taps == 9) ? 3 : 1;
    for (uint32_t tap = 0; tap < s.taps; tap++) {
        uint32_t ky = tap / side, kx = tap % side;
        for (uint32_t ic = 0; ic < s.Cin; ic++) {
            int iy = (int)(y * s.stride + ky) + (s.haloIn ? 0 : -(int)(side / 2));
            int ix = (int)(x * s.stride + kx) + (s.haloIn ? 0 : -(int)(side / 2));
            // halo layout stores pixel (iy,ix) at (iy+1, ix+1) when the halo exists; the formula above
            // already folds the -1 into the +1 halo, so haloIn means coordinates are pre-shifted.
            uint32_t row = (uint32_t)iy, col = (uint32_t)ix;
            float v = ld(ar, s.inOff + row * s.inRowStride + col * s.inPixStride + ic * 2);
            uint32_t wo = s.wOff + ((tap * kc + ic / 16) * ng + n) * 512 + (ic % 16) * 32 + cl * 2;
            acc += (double)v * (double)ld(wb, wo);
        }
    }
    float r = (float)acc;
    return s.gelu ? GeluEnh(r) : r;
}

} // namespace opennr_refs
