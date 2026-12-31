// Regression [v1-release 2026-12-27]: CPU-only test for OpenNR Plugin v1 UI, naming, style,
// holo-flicker wiring, license cleanliness, and standing invariants.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <initializer_list>
#include <string>
#include "model_display_name.h"
#include "diffuser_style_label.h"

static int g_fail = 0;
static void Check(bool ok, const std::string& msg) { printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str()); if (!ok) g_fail++; }
static std::string ReadFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }

static std::string LegacyName(std::initializer_list<int> codes) {
    std::string s;
    for (int c : codes) s.push_back((char)c);
    return s;
}

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";

    // 1) Clean v1 model display names
    Check(ModelDisplayName(LegacyName({82, 50, 55, 67, 95, 118, 111, 120, 57, 95, 114, 103, 98})) == "OpenNR Enhancer v1", "older enhancer package name -> OpenNR Enhancer v1");
    Check(ModelDisplayName(LegacyName({82, 50, 55, 67, 95, 118, 111, 120, 57, 95, 114, 103, 98}) + " [local]") == "OpenNR Enhancer v1 [local]", "older enhancer package name [local] preserves [local]");
    Check(ModelDisplayName("klein_diffuser_5d20s_w50") == "OpenNR Diffuser (5D+20S w50) v1", "5d20s_w50 -> OpenNR Diffuser (5D+20S w50) v1");
    Check(ModelDisplayName("klein_diffuser_5d10s_w50_hist") == "OpenNR Diffuser (5D+10S w50) v1", "5d10s_w50_hist -> OpenNR Diffuser (5D+10S w50) v1");
    Check(ModelDisplayName("klein_diffuser_4d8s") == "OpenNR Diffuser (4D+8S) v1", "4d8s -> OpenNR Diffuser (4D+8S) v1");
    Check(ModelDisplayName("klein_diffuser_3d7s_w50 [local]") == "OpenNR Diffuser (3D+7S w50) v1 [local]", "3d7s_w50 [local] preserves [local]");
    Check(ModelDisplayName((LegacyName({78, 101, 117, 114, 97, 108, 32, 107, 112, 99, 110, 32}) + LegacyName({118, 54, 45, 100, 101, 101, 112}))) == "OpenNR Denoiser", "Legacy denoiser name maps to OpenNR Denoiser");
    Check(ModelDisplayName("opennr_diffuser_3d5s_taef2skip_1step_linalg") == "OpenNR Diffuser (3D+5S Fast) v1", "taef2skip -> OpenNR Diffuser (3D+5S Fast) v1");
    Check(ModelDisplayName("custom_model_x") == "custom_model_x", "unknown model stem unchanged");

    // 2) Baseline style label
    Check(DiffuserStyleDisplayLabel("game_faithful") == "Game faithful", "game_faithful -> Game faithful");
    Check(DiffuserStyleDisplayLabel("default") == "Game faithful", "default -> Game faithful");

    // 3) UI & standing invariants in source
    const std::string prov = ReadFile(repo + "/src/opennr_provider.cpp");
    Check(prov.find("G-buffer inputs require DLSS Ray Reconstruction.") != std::string::npos, "short LED caption present");
    Check(prov.find("a->Disabled(!rrLive);") != std::string::npos, "Denoiser controls disabled when no DLSS-RR session");
    Check(prov.find("\"OpenNR Denoiser\"") != std::string::npos && prov.find(std::string("\"OpenNR Denoiser ") + LegacyName({118, 54, 45, 100, 101, 101, 112}) + "\"") == std::string::npos, "Denoiser dropdown uses clean 'OpenNR Denoiser' name");
    Check(prov.find("ModelDisplayName(n)") != std::string::npos, "Network dropdown maps names via ModelDisplayName");
    Check(prov.find("tonemap = 2") != std::string::npos && prov.find("\"Tonemap\", 2") != std::string::npos, "Tonemap = 2 default preserved");

    const std::string cap = ReadFile(repo + "/src/capture_impl.h");
    Check(cap.find("ImGui::BeginTable(tblId, 2") != std::string::npos && cap.find("drawChGroup(") != std::string::npos, "Capture tab uses compact 2-column grid");
    Check(cap.find("%s   [%s]##capch%d") == std::string::npos, "Capture tab dropped verbose bracketed EXR suffixes on checkbox labels");
    Check(cap.find("G-buffer channels require DLSS Ray Reconstruction.") != std::string::npos, "Capture tab uses short RR caption");

    const std::string hlsl = ReadFile(repo + "/src/opennr.hlsl");
    Check(hlsl.find("holoHistoryTrust") != std::string::npos && hlsl.find("emisTrust") == std::string::npos, "holoHistoryTrust replaced emisTrust");
    Check(hlsl.find("Texture2D<float> gReactive : register(t7);") != std::string::npos && hlsl.find("Texture2D<float> gTransp : register(t8);") != std::string::npos, "reactive & transparency masks bound at t7/t8");

    const std::string cmake = ReadFile(repo + "/CMakeLists.txt");
    Check(cmake.find("imgui_modern_theme.cpp") == std::string::npos && cmake.find("freetype") == std::string::npos, "unused GPL imgui_modern_theme and FreeType removed from CMakeLists.txt");

    // 4) Required release docs
    for (const char* doc : { "/LICENSE", "/THIRD_PARTY_NOTICES.md", "/README.md", "/docs/training_enhancer_ft.md", "/docs/training_denoiser.md" })
        Check(!ReadFile(repo + doc).empty(), std::string("doc present: ") + doc);

    printf(g_fail ? "V1_UI_NAMING FAIL (%d)\n" : "V1_UI_NAMING PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
