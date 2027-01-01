// Regression [linalg-notice 2026-12-25]: CPU only. The slow-mode notice and the diffuser notice must appear
// for LinAlg tier 0 (and for a cs_6_2 fallback) and must not appear for tier > 0, using a mocked status.
// Also checks that the plugin UI actually draws these notices next to the Network selector.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include "linalg_notice.h"

static int g_fail = 0;
static void Check(bool ok, const std::string& msg) { printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str()); if (!ok) g_fail++; }
static std::string ReadFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static bool Has(const char* s, const char* sub) { return s && std::string(s).find(sub) != std::string::npos; }

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";

    // Mocked statuses
    LinAlgUiStatus unknown;                                   // not queried yet
    LinAlgUiStatus tier0{ true, 0, true, false };                    // driver reports tier 0 -> cs_6_2 fallback
    LinAlgUiStatus tier0b{ true, 0, false };                  // tier 0 even if fallback flag not set
    LinAlgUiStatus tier1{ true, 1, false, true };                   // LinAlg tier 1, SM 6.10 path
    LinAlgUiStatus tier2{ true, 2, false, true };
    LinAlgUiStatus tier1Fallback{ true, 1, true, true };            // tier > 0 but SM 6.10 PSO failed -> cs_6_2

    Check(LinAlgSlowModeNotice(unknown) == nullptr, "status unknown: no slow-mode notice");
    Check(Has(LinAlgSlowModeNotice(tier0), "Slow mode: GPU driver has no SM 6.10 LinAlg"), "tier 0: slow-mode notice shown");
    Check(Has(LinAlgSlowModeNotice(tier0b), "Slow mode"), "tier 0 (fallback flag clear): slow-mode notice shown");
    Check(LinAlgSlowModeNotice(tier1) == nullptr, "tier 1: no slow-mode notice");
    Check(LinAlgSlowModeNotice(tier2) == nullptr, "tier 2: no slow-mode notice");
    Check(Has(LinAlgSlowModeNotice(tier1Fallback), "Fallback mode: GPU driver supports SM 6.10 LinAlg"), "tier 1 + cs_6_2 fallback: model-fallback notice shown (not driver-missing)");
    Check(!Has(LinAlgSlowModeNotice(tier1Fallback), "driver has no SM 6.10"), "tier 1 + cs_6_2 fallback: does NOT falsely claim driver lacks SM 6.10");
    Check(LinAlgDiffuserNotice(tier1Fallback, true) == nullptr, "tier 1 + cs_6_2 fallback + diffuser: no false driver-missing diffuser notice");
    Check(LinAlgStatusOverride(tier1Fallback, true, "load failed: klein (see OpenNR.log)") == nullptr, "tier 1 + cs_6_2 fallback: does NOT override real load failure");

    Check(Has(LinAlgDiffuserNotice(tier0, true), "Diffuser unavailable: requires SM 6.10 LinAlg. Select the Enhancer to continue."), "tier 0 + diffuser selected: diffuser notice shown");
    Check(LinAlgDiffuserNotice(tier0, false) == nullptr, "tier 0 + enhancer selected: no diffuser notice");
    Check(LinAlgDiffuserNotice(tier1, true) == nullptr, "tier 1 + diffuser selected: no diffuser notice");
    Check(LinAlgDiffuserNotice(unknown, true) == nullptr, "status unknown + diffuser selected: no diffuser notice");

    const char* st = "load failed (LinAlg in-process): klein_diffuser_4d8s (see OpenNR.log)";
    Check(Has(LinAlgStatusOverride(tier0, true, st), "Diffuser unavailable: requires SM 6.10 LinAlg"), "tier 0 + diffuser load failed: status replaced");
    Check(LinAlgStatusOverride(tier0, false, st) == nullptr, "tier 0 + enhancer load failed: status unchanged");
    Check(LinAlgStatusOverride(tier1, true, st) == nullptr, "tier 1 + diffuser load failed: status unchanged");
    Check(LinAlgStatusOverride(tier0, true, "running (LinAlg in-process, HLSL cs_6_2)") == nullptr, "tier 0 + diffuser running status: unchanged");

    for (const char* s : { kLinAlgSlowModeNotice, kLinAlgModelFallbackNotice, kLinAlgDiffuserNotice })
        Check(!Has(s, "http") && !Has(s, "www.") && !Has(s, ".dev"), std::string("no URL in notice: ") + s);

    // Wiring in the plugin source
    const std::string src = ReadFile(repo + "/src/opennr_provider.cpp");
    Check(!src.empty(), "read src/opennr_provider.cpp");
    const size_t net = src.find("a->Combo(\"Network\"");
    const size_t slow = src.find("LinAlgSlowModeNotice(", net);
    const size_t strength = src.find("a->SliderFloat(\"Strength\"", net);
    Check(net != std::string::npos && slow != std::string::npos && strength != std::string::npos && slow < strength,
          "DrawTab draws the slow-mode notice after the Network selector and before Strength");
    Check(src.find("LinAlgDiffuserNotice(", net) != std::string::npos, "DrawTab draws the diffuser notice");
    Check(src.find("LinAlgStatusOverride(") != std::string::npos, "Status line uses the diffuser override");
    Check(src.find("inproc_linalg::UiLinAlgStatus(") != std::string::npos, "DrawTab reads the LinAlg UI status");

    printf(g_fail ? "LINALG_NOTICE FAIL (%d)\n" : "LINALG_NOTICE PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
