// Regression [stylelabel 2026-12-27]: CPU only. Both "game_faithful" (primary) and legacy "default"
// styles are shown as "Game faithful" in the Diffuser style dropdown (never "default"), while every other
// style keeps its internal name and saved DiffuserStyle index maps cleanly.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include "diffuser_style_label.h"

static int g_fail = 0;
static void Check(bool ok, const std::string& msg) { printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str()); if (!ok) g_fail++; }
static std::string ReadFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }

static std::vector<std::string> OrderStyles(std::vector<std::string> found) {
    std::sort(found.begin(), found.end());
    std::vector<std::string> names;
    bool hasGf = false;
    for (auto& n : found) if (n == "game_faithful") { hasGf = true; names.push_back(n); }
    if (!hasGf) for (auto& n : found) if (n == "default") names.push_back(n);
    for (auto& n : found) if (!IsBaselineStyleName(n)) names.push_back(n);
    return names;
}

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";

    Check(DiffuserStyleDisplayLabel("game_faithful") == "Game faithful", "label: 'game_faithful' is shown as 'Game faithful'");
    Check(DiffuserStyleDisplayLabel("default") == "Game faithful", "label: legacy 'default' is shown as 'Game faithful'");
    Check(IsBaselineStyleName("game_faithful") && IsBaselineStyleName("default"), "IsBaselineStyleName matches both game_faithful and default");
    for (const char* n : { "anime_cel", "cinematic_noir", "golden_hour", "realistic", "Default", "default2" })
        Check(DiffuserStyleDisplayLabel(n) == n && !IsBaselineStyleName(n), std::string("label: '") + n + "' unchanged");

    {
        auto names = OrderStyles({ "realistic", "anime_cel", "game_faithful", "golden_hour" });
        Check(names.size() == 4 && names[0] == "game_faithful", "game_faithful moved to index 0");
        Check(DiffuserStyleDisplayLabel(names[0]) == "Game faithful", "dropdown item 0 label is 'Game faithful'");
    }
    {
        auto names = OrderStyles({ "realistic", "anime_cel", "default", "golden_hour" });
        Check(names.size() == 4 && names[0] == "default", "fallback default moved to index 0 when game_faithful absent");
        Check(DiffuserStyleDisplayLabel(names[0]) == "Game faithful", "fallback item 0 label is 'Game faithful'");
    }
    {
        auto names = OrderStyles({ "realistic", "default", "game_faithful", "anime_cel" });
        Check(names.size() == 3 && names[0] == "game_faithful", "when both game_faithful and default exist, game_faithful wins without duplicate");
    }

    const std::string src = ReadFile(repo + "/src/opennr_provider.cpp");
    Check(src.find("dl.push_back(DiffuserStyleDisplayLabel(sn))") != std::string::npos, "DrawTab maps style names through DiffuserStyleDisplayLabel");
    Check(src.find("if (a->Combo(\"Diffuser style\", &ds, sp.data(), (int32_t)sp.size(), nullptr)) s.diffuserStyle = ds;") != std::string::npos,
          "Diffuser style combo still stores the selected index");
    const std::string eng = ReadFile(repo + "/src/diffuser_engine.h");
    Check(eng.find("IsBaselineStyleName(styleNames[idx])") != std::string::npos && eng.find("kv.first == \"game_faithful\"") != std::string::npos,
          "engine supports game_faithful.kstyle primary + default.kstyle fallback via IsBaselineStyleName");

    printf(g_fail ? "STYLE_LABEL FAIL (%d)\n" : "STYLE_LABEL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
