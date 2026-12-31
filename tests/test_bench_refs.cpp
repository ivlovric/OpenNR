#include <cmath>
#include <cstdio>
#include <vector>
#include "../tools/opennr_bench/bench_refs.h"

using namespace opennr_refs;
static int fails = 0;
static void Check(bool ok, const char* name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) fails++;
}
static bool Near(double a, double b, double tol = 1e-4) { return std::fabs(a - b) <= tol; }

int main() {
    // half round trip
    Check(Near(F16ToF32(F32ToF16(1.5f)), 1.5), "half_roundtrip");

    // W8A8: A row [1,2], W row0 [3,4], row1 [1,1], scales 0.5 and 0.25/0.5
    {
        int8_t A[2] = {1, 2};
        int8_t W[4] = {3, 4, 1, 1};
        float as[1] = {0.5f}, ws[2] = {0.25f, 0.5f};
        std::vector<float> Y;
        RefW8A8(A, W, as, ws, 1, 2, 2, 1, 2, Y);
        // n0: (3+8)*0.5*0.25 = 1.375 ; n1: (1+2)*0.5*0.5 = 0.75
        Check(Near(Y[0], 1.375) && Near(Y[1], 0.75), "w8a8_known");
    }
    // W8A16 fallback
    {
        float A[2] = {1.f, 2.f};
        int8_t W[2] = {3, 4};
        float ws[1] = {0.5f};
        std::vector<float> Y;
        RefW8A16(A, W, ws, 1, 1, 2, 1, 1, Y);
        Check(Near(Y[0], 5.5), "w8a16_known");
    }
    // W4 quant: group of 64, max 14 -> sInt = (14+5)/7 = 2, q = round(w/2)
    {
        std::vector<int8_t> W(128 * 64, 0);
        W[0] = 14; W[1] = 5; W[2] = -14;
        std::vector<int8_t> q; std::vector<uint8_t> s;
        QuantW4(W.data(), 128, 64, q, s);
        Check(s[0] == 2 && q[0] == 7 && q[1] == 2 && q[2] == -7, "w4_quant_known");
        int8_t A[64];
        for (int i = 0; i < 64; i++) A[i] = 1;
        float as[1] = {1.f}, ws[128] = {};
        ws[0] = 1.f;
        std::vector<float> Y;
        RefW4A8(A, q.data(), s.data(), as, ws, 1, 128, 64, 1, 1, Y);
        // (7+2-7)*2 = 4
        Check(Near(Y[0], 4.0), "w4a8_known");
        auto packed = PackW4(q.data(), s.data(), 128, 64, 64 * 128 / 2);
        // n=0 low nibble of byte 0 at k=0
        Check((packed[0] & 0xF) == 7 && ((packed[0] >> 4) & 0xF) == 0, "w4_pack_known");
        Check(packed[64 * 64 + 0] == 2, "w4_scale_pack_known");
    }
    // pack layouts
    {
        std::vector<int8_t> W(128 * 32);
        for (int n = 0; n < 128; n++) for (int k = 0; k < 32; k++) W[n * 32 + k] = (int8_t)((n + k) & 63);
        auto row = PackW8Row(W.data(), 128, 32);
        auto col = PackW8Col(W.data(), 128, 32);
        Check(row[(5 * 128) + 7] == W[7 * 32 + 5], "pack_w8_row");
        Check(col[(7 * 32) + 5] == W[7 * 32 + 5], "pack_w8_col");
    }
    // attention: S=2, H=1, D=1, Q=0 so uniform weights, O = mean(V)
    {
        float Q[2] = {0, 0}, K[2] = {1, -1}, V[2] = {2, 4};
        std::vector<float> O;
        RefAttention(Q, K, V, 2, 1, 1, 2, 1, O);
        Check(Near(O[0], 3.0) && Near(O[1], 3.0), "attention_known");
    }
    // vae attention channel-major
    {
        float Q[2] = {0, 0}, K[2] = {1, 1}, V[2] = {1, 3};
        std::vector<float> O;
        RefVaeAttn(Q, K, V, 2, 1, 2, O);
        Check(Near(O[0], 2.0) && Near(O[1], 2.0), "vae_attn_known");
    }
    // conv 1x1, Cin=1 Cout=1, x=2, w=3, bias=1 -> 7
    {
        ConvSpec c; c.Cin = 1; c.Cout = 1; c.Hin = 2; c.Win = 2; c.Hout = 2; c.Wout = 2; c.stride = 1; c.kh = 1;
        float X[4] = {2, 2, 2, 2}, W[1] = {3}, b[1] = {1};
        float y = RefConvPixel(c, X, W, b, nullptr, nullptr, 0, 0, 0);
        Check(Near(y, 7.0), "conv_1x1_known");
    }
    // conv 3x3 stride1 identity center weight, constant input 1, bias 0 -> 1
    {
        ConvSpec c; c.Cin = 1; c.Cout = 1; c.Hin = 3; c.Win = 3; c.Hout = 3; c.Wout = 3; c.stride = 1; c.kh = 3;
        float X[9]; for (float& v : X) v = 1;
        float W[9] = {}; W[4] = 1;
        float y = RefConvPixel(c, X, W, nullptr, nullptr, nullptr, 0, 1, 1);
        Check(Near(y, 1.0), "conv_3x3_known");
    }
    // GN: two channels, one group? groups must divide. Use 1 channel, 1 group, values 1 and 3.
    {
        float X[2] = {1, 3};
        float gw[1] = {1}, gb[1] = {0};
        std::vector<float> sc, sh;
        RefGnAffine(X, 1, 1, 2, 1, gw, gb, sc, sh);
        // mean 2, var 1, eps 1e-6, inv ~1, sc~1, sh~-2
        Check(Near(sc[0], 1.0, 1e-3) && Near(sh[0], -2.0, 1e-3), "gn_affine_known");
    }
    // qknorm rope: constant x, weight 1, cos 1 sin 0 -> normalized
    {
        std::vector<float> X(128, 2.f), w(128, 1.f), cs(128, 1.f), sn(128, 0.f), Y;
        RefQkNormRope(X.data(), w.data(), cs.data(), sn.data(), 128, Y);
        Check(Near(Y[0], 1.0, 1e-3) && Near(Y[1], 1.0, 1e-3), "qknorm_known");
    }
    // quant row
    {
        float X[4] = {1.27f, -1.27f, 0.f, 0.635f};
        std::vector<int8_t> q; float sc;
        RefQuantRow(X, 4, q, sc);
        Check(Near(sc, 0.01, 1e-6) && q[0] == 127 && q[1] == -127 && q[2] == 0 && q[3] == 64, "quant_known");
    }
    // swiglu
    Check(Near(RefSwiglu(0.f, 5.f), 0.0), "swiglu_known");

    // OpenNR Enhancer 1x1: input no halo, Cin 16 Cout 16. weight layout.
    {
        EnhConvSpec s;
        s.Cin = 16; s.Cout = 16; s.H = 2; s.W = 2; s.stride = 1; s.taps = 1;
        s.haloIn = false; s.haloOut = false; s.gelu = false;
        s.inRowStride = 2 * 32; s.inPixStride = 32;
        s.outRowStride = 2 * 32; s.outPixStride = 32;
        s.inOff = 0; s.outOff = 0; s.wOff = 0; s.bOff = 16 * 32;
        std::vector<uint8_t> ar(2 * 2 * 32, 0), wb(s.bOff + 256, 0);
        auto put = [](std::vector<uint8_t>& b, size_t off, float v) { uint16_t h = F32ToF16(v); memcpy(b.data() + off, &h, 2); };
        // pixel (0,0) channel 0 = 2
        put(ar, 0, 2.f);
        // weight ic=0, oc=0 : wo = ((0*1+0)*1+0)*512 + 0*32 + 0
        put(wb, 0, 3.f);
        put(wb, s.bOff, 1.f);
        float y = RefEnhConvPixel(s, ar.data(), wb.data(), 0, 0, 0);
        Check(Near(y, 7.0, 1e-2), "enh_1x1_known");
    }

    printf(fails ? "BENCH_REFS_FAIL %d\n" : "BENCH_REFS_PASS\n", fails);
    return fails ? 1 : 0;
}
