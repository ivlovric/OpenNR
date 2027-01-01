// Model discovery regression harness. The driver inserts the current ScanModels()
// directly from src/opennr_provider.cpp.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <iterator>
#include "model_display_name.h"

namespace fs = std::filesystem;
struct ModelFile { std::string net; int w, h; std::wstring path; bool priv; bool isDiffuserHist = false; bool isDiffuser = false; };
static std::vector<ModelFile> g_models;
static std::vector<std::string> g_netNames;
static std::wstring g_privDir, g_dllDir;
template<class... A> static void Log(const char*, A...) {}

// @@SCAN_MODELS@@

int main() {
    std::string root;
    std::getline(std::cin, root);
    g_dllDir = fs::u8path(root).wstring();
    ScanModels();
    for (const auto& m : g_models) {
        std::string p = fs::path(m.path).filename().string();
        std::cout << p << "\t" << m.net << "\t" << ModelDisplayName(m.net) << "\t" << m.w << "\t" << m.h << "\n";
    }
    std::cout << "#scans done\n";
    std::string name;
    while (std::getline(std::cin, name)) {
        if (!name.empty()) std::cout << ModelDisplayName(name) << "\n";
    }
    return 0;
}
