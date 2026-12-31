// Regression [stylestr + emissive] 2026-12-25, CPU only.
// 1) Style strength: extracts HalfToFloat/FloatToHalf/BlendStyle from src/diffuser_engine.h and checks
//    s = 1 -> identity (bit-identical FP16), s = 0 -> default style, s = 2 -> extrapolation, FP16 round trip.
// 2) Emissive history trust: extracts emisTrust from src/opennr.hlsl (HLSL -> C++ shim) and checks that a static
//    bright pixel keeps its history, a changing bright pixel loses it smoothly, and a dark pixel is unaffected.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

static std::string ReadFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static std::string Extract(const std::string& src, const std::string& start, const std::string& end) {
    size_t a = src.find(start); if (a == std::string::npos) return "";
    size_t b = src.find(end, a); if (b == std::string::npos) return "";
    return src.substr(a, b - a + end.size());
}
static int g_fail = 0;
static void Check(bool ok, const std::string& msg) { printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str()); if (!ok) g_fail++; }

// ---- style strength code extracted from src/diffuser_engine.h ----
EXTRACT_STYLE
// ---- end ----

// ---- emisTrust extracted from src/opennr.hlsl ----
struct float3 { float r, g, b; float3(float a, float c, float d) : r(a), g(c), b(d) {} float3(float a) : r(a), g(a), b(a) {} };
static float3 operator-(float3 a, float3 b) { return float3(a.r - b.r, a.g - b.g, a.b - b.b); }
static float3 abs(float3 a) { return float3(std::fabs(a.r), std::fabs(a.g), std::fabs(a.b)); }
using std::abs;
static float saturate(float v) { return std::min(std::max(v, 0.0f), 1.0f); }
static float3 saturate(float3 a) { return float3(saturate(a.r), saturate(a.g), saturate(a.b)); }
static float dot(float3 a, float3 b) { return a.r * b.r + a.g * b.g + a.b * b.b; }
static float max(float a, float b) { return std::max(a, b); }
static float smoothstep(float e0, float e1, float x) { float t = std::min(std::max((x - e0) / (e1 - e0), 0.0f), 1.0f); return t * t * (3 - 2 * t); }
EXTRACT_EMIS
// ---- end ----

static std::vector<uint8_t> MakeEmb(uint32_t seed, size_t n) {
    std::vector<uint8_t> v(n * 2);
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        float f = ((int)(seed >> 8) % 4001 - 2000) / 700.0f;
        uint16_t h = FloatToHalf(f);
        memcpy(&v[2 * i], &h, 2);
    }
    return v;
}
static float At(const std::vector<uint8_t>& v, size_t i) { uint16_t h; memcpy(&h, &v[2 * i], 2); return HalfToFloat(h); }

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : "..";
    const std::string eng = ReadFile(repo + "/src/diffuser_engine.h");
    const std::string prov = ReadFile(repo + "/src/opennr_provider.cpp");
    Check(eng.find("strength != 1.0f && !isDefault") != std::string::npos, "engine copies the style bytes unchanged at s = 1 and for the default style");
    Check(prov.find("SliderFloat(\"Style strength\"") != std::string::npos && prov.find("\"DiffuserStyleStrength\"") != std::string::npos, "UI slider Style strength and ini key DiffuserStyleStrength exist");

    // FP16 round trip: every finite half value
    int bad = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        if (((h >> 10) & 31u) == 31u) continue;
        if (FloatToHalf(HalfToFloat((uint16_t)h)) != h) bad++;
    }
    Check(bad == 0, "FP16 -> FP32 -> FP16 round trip exact for all finite values (bad " + std::to_string(bad) + ")");

    const size_t n = 512 * 3072;
    auto def = MakeEmb(1, n), sty = MakeEmb(2, n);
    { auto b = sty; BlendStyle(b, def, 1.0f); Check(b == sty, "s = 1.0: blended embedding bit-identical to the style"); }
    { auto b = sty; BlendStyle(b, def, 0.0f); Check(b == def, "s = 0.0: blended embedding equals the default style (bit-identical FP16)"); }
    for (float s : { 0.5f, 1.5f, 2.0f }) {
        auto b = sty; BlendStyle(b, def, s);
        double maxErr = 0, maxMag = 0;
        for (size_t i = 0; i < n; i++) {
            double want = (double)At(def, i) + s * ((double)At(sty, i) - (double)At(def, i));
            maxErr = std::max(maxErr, std::fabs(At(b, i) - want)); maxMag = std::max(maxMag, std::fabs(want));
        }
        char m[200]; snprintf(m, sizeof m, "s = %.1f: E = default + s*(style-default), max abs err %.5f (FP16 rounding, max |E| %.3f)", s, maxErr, maxMag);
        Check(maxErr < 0.002 * maxMag + 1e-3, m);
    }

    // ---- 2) holoHistoryTrust (replaces emisTrust) ----
    const std::string hlsl = ReadFile(repo + "/src/opennr.hlsl");
    Check(hlsl.find("emisTrust") == std::string::npos, "emisTrust removed from src/opennr.hlsl");
    Check(hlsl.find("holoHistoryTrust(cur, h, max(reactNow, reactPrev))") != std::string::npos, "CSHist calls holoHistoryTrust with reactive/transparency mask");
    Check(hlsl.find("holoHistoryTrust(y, yh, react)") != std::string::npos, "CSFinal calls holoHistoryTrust with reactive/transparency mask");

    // Static scenes (dark, mid, bright) with zero mask keep trust == 1.0
    Check(std::fabs(holoHistoryTrust(float3(0.08f, 0.08f, 0.08f), float3(0.08f, 0.08f, 0.08f), 0.0f) - 1.0f) < 1e-6f, "static dark pixel keeps trust = 1.0");
    Check(std::fabs(holoHistoryTrust(float3(0.35f, 0.40f, 0.45f), float3(0.36f, 0.41f, 0.44f), 0.0f) - 1.0f) < 1e-6f, "static mid-tone pixel keeps trust = 1.0");
    Check(std::fabs(holoHistoryTrust(float3(0.90f, 0.90f, 0.90f), float3(0.91f, 0.89f, 0.90f), 0.0f) - 1.0f) < 1e-6f, "static bright pixel keeps trust = 1.0");

    // Reactive / transparency mask directly attenuates history trust even when colour barely changed
    Check(holoHistoryTrust(float3(0.4f, 0.4f, 0.4f), float3(0.4f, 0.4f, 0.4f), 0.5f) == 0.0f, "high reactive/transp mask (0.5) drops trust to 0.0");
    float tMidMask = holoHistoryTrust(float3(0.4f, 0.4f, 0.4f), float3(0.4f, 0.4f, 0.4f), 0.20f);
    Check(tMidMask > 0.1f && tMidMask < 0.9f, "partial reactive/transp mask (0.20) smoothly attenuates trust");

    // Animated mid-tone colored holo screen (no mask): chroma/luma jump drops trust even below 0.55 luma
    float tMidHolo = holoHistoryTrust(float3(0.10f, 0.45f, 0.50f), float3(0.50f, 0.15f, 0.10f), 0.0f);
    Check(tMidHolo == 0.0f, "animated mid-tone colored holo pixel (no mask) drops trust to 0.0");

    // Animated bright emissive screen (no mask): drops trust to 0.0
    float tBrightHolo = holoHistoryTrust(float3(0.95f, 0.95f, 0.95f), float3(0.20f, 0.20f, 0.20f), 0.0f);
    Check(tBrightHolo == 0.0f, "animated bright emissive pixel (no mask) drops trust to 0.0");

    printf(g_fail ? "STYLESTR_EMIS FAIL (%d)\n" : "STYLESTR_EMIS PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
