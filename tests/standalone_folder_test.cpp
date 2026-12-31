// Regression [standalone-folder 2026-12-25]: CPU only. Path resolution for OptiScaler mode and standalone mode,
// using mocked module locations and a mocked filesystem.
//   - standalone resolves data, logs and settings to <game>\OpenNR\...
//   - OptiScaler mode is unchanged (data dir = the DLL folder)
//   - no OptiScaler-named path is used in standalone
//   - standalone Agility candidate order: <game>\OpenNR\D3D12, then AgilitySdkDir, then (old layout only) runtime\linalg_d3d12
#include "opennr_paths.h"
#include <cstdio>
#include <set>
#include <string>

static std::set<std::wstring> g_fs;
static std::wstring Low(std::wstring s) { for (auto& c : s) c = (wchar_t)towlower(c); while (!s.empty() && s.back() == L'\\') s.pop_back(); return s; }
static bool MockExists(const std::wstring& p) { return g_fs.count(Low(p)) > 0; }
static void Put(const std::wstring& p) { g_fs.insert(Low(p)); }

static int g_fail = 0, g_pass = 0;
static std::string U8(const std::wstring& w) { std::string s; for (wchar_t c : w) s += (char)c; return s; }
static void Eq(const char* what, const std::wstring& got, const std::wstring& want) {
    if (Low(got) == Low(want)) { ++g_pass; printf("  ok   %s = %s\n", what, U8(got).c_str()); }
    else { ++g_fail; printf("  FAIL %s = %s (want %s)\n", what, U8(got).c_str(), U8(want).c_str()); }
}
static void True(const char* what, bool v) {
    if (v) { ++g_pass; printf("  ok   %s\n", what); }
    else { ++g_fail; printf("  FAIL %s\n", what); }
}

int main() {
    const std::wstring prey = L"C:\\Games\\Prey\\Binaries\\Danielle\\x64\\Release";
    const std::wstring ffx = L"D:\\Games\\Hellblade\\OptiScaler\\custom\\OpenNR\\ffx";

    printf("[1] OptiScaler mode, module ...\\OptiScaler\\custom\\OpenNR\\ffx\\OpenNR.dll\n");
    g_fs.clear();
    Put(ffx + L"\\models\\public");
    {
        auto L = onr_paths::ResolveLayout(ffx + L"\\OpenNR.dll", MockExists);
        True("not standalone", !L.standalone);
        True("not legacy", !L.legacyRootModels);
        Eq("data dir", L.dataDir, ffx);
        Eq("log", L.logPath, ffx + L"\\OpenNR.log");
        True("models", Low(onr_paths::Join(L.dataDir, L"models\\public")) == Low(ffx + L"\\models\\public"));
        True("runtime", Low(onr_paths::Join(L.dataDir, L"runtime")) == Low(ffx + L"\\runtime"));
    }

    printf("[2] standalone new layout, module <game>\\winmm.dll with <game>\\OpenNR\\models\\public\n");
    for (const wchar_t* proxy : { L"winmm.dll", L"dxgi.dll", L"version.dll", L"WINMM.DLL" }) {
        g_fs.clear();
        Put(prey + L"\\OpenNR\\models\\public");
        Put(prey + L"\\OpenNR\\D3D12\\D3D12Core.dll");
        Put(prey + L"\\models\\public");                 // old folder still present: new layout wins
        Put(prey + L"\\OptiScaler\\D3D12_OptiScaler\\D3D12Core.dll");
        auto L = onr_paths::ResolveLayout(prey + L"\\" + proxy, MockExists);
        printf(" proxy %s\n", U8(proxy).c_str());
        True("standalone", L.standalone);
        True("not legacy", !L.legacyRootModels);
        Eq("data dir", L.dataDir, prey + L"\\OpenNR");
        Eq("models", onr_paths::Join(L.dataDir, L"models\\public"), prey + L"\\OpenNR\\models\\public");
        Eq("models linalg", onr_paths::Join(L.dataDir, L"models\\linalg"), prey + L"\\OpenNR\\models\\linalg");
        Eq("runtime", onr_paths::Join(L.dataDir, L"runtime"), prey + L"\\OpenNR\\runtime");
        Eq("log", L.logPath, prey + L"\\OpenNR\\logs\\OpenNR.log");
        Eq("standalone log", L.standaloneLogPath, prey + L"\\OpenNR\\logs\\OpenNR_Standalone.log");
        Eq("ini write", L.iniPath, prey + L"\\OpenNR\\OpenNR.ini");
        auto c = onr_paths::StandaloneAgilityCandidates(L, L"");
        True("one agility candidate without override", c.size() == 1);
        Eq("agility[0]", c[0].dir, prey + L"\\OpenNR\\D3D12");
        for (auto& a : c) True("agility candidate is not OptiScaler-named", !onr_paths::MentionsOptiScaler(a.dir));
        True("data dir is not OptiScaler-named", !onr_paths::MentionsOptiScaler(L.dataDir));
        True("log dir is not OptiScaler-named", !onr_paths::MentionsOptiScaler(L.logDir));
    }

    printf("[3] standalone new layout, fresh install: no OpenNR folder and no root models yet\n");
    g_fs.clear();
    {
        auto L = onr_paths::ResolveLayout(prey + L"\\winmm.dll", MockExists);
        True("standalone", L.standalone);
        True("not legacy (nothing old to fall back to)", !L.legacyRootModels);
        Eq("data dir", L.dataDir, prey + L"\\OpenNR");
    }

    printf("[4] standalone Agility order with AgilitySdkDir override\n");
    g_fs.clear();
    Put(prey + L"\\OpenNR\\models\\public");
    {
        auto L = onr_paths::ResolveLayout(prey + L"\\dxgi.dll", MockExists);
        auto c = onr_paths::StandaloneAgilityCandidates(L, L"D:\\CustomSdk");
        True("two candidates", c.size() == 2);
        Eq("agility[0]", c[0].dir, prey + L"\\OpenNR\\D3D12");
        Eq("agility[1] absolute override", c[1].dir, L"D:\\CustomSdk");
        auto r = onr_paths::StandaloneAgilityCandidates(L, L"MySdk\\D3D12");
        Eq("agility[1] relative override is under the game root", r[1].dir, prey + L"\\MySdk\\D3D12");
    }

    printf("[5] standalone old layout: models\\public in the game root, no OpenNR\\models\\public\n");
    g_fs.clear();
    Put(prey + L"\\models\\public");
    Put(prey + L"\\OpenNR_Standalone.ini");
    Put(prey + L"\\runtime\\linalg_d3d12\\D3D12Core.dll");
    Put(prey + L"\\OptiScaler\\D3D12_OptiScaler\\D3D12Core.dll");
    {
        auto L = onr_paths::ResolveLayout(prey + L"\\winmm.dll", MockExists);
        True("standalone", L.standalone);
        True("legacy fallback flagged", L.legacyRootModels);
        Eq("data dir (legacy)", L.dataDir, prey);
        Eq("logs still go to OpenNR\\logs", L.logPath, prey + L"\\OpenNR\\logs\\OpenNR.log");
        True("legacy ini read", L.iniLegacy);
        Eq("ini read path", L.iniReadPath, prey + L"\\OpenNR_Standalone.ini");
        Eq("ini write path", L.iniPath, prey + L"\\OpenNR\\OpenNR.ini");
        auto c = onr_paths::StandaloneAgilityCandidates(L, L"");
        True("two candidates", c.size() == 2);
        Eq("agility[0]", c[0].dir, prey + L"\\OpenNR\\D3D12");
        Eq("agility[1] legacy", c[1].dir, prey + L"\\runtime\\linalg_d3d12");
        True("legacy candidate flagged", c[1].legacy);
        for (auto& a : c) True("no OptiScaler-named agility candidate even in old layout", !onr_paths::MentionsOptiScaler(a.dir));
    }

    printf("[6] standalone: new OpenNR.ini present, old root ini ignored\n");
    g_fs.clear();
    Put(prey + L"\\OpenNR\\models\\public");
    Put(prey + L"\\OpenNR\\OpenNR.ini");
    Put(prey + L"\\OpenNR_Standalone.ini");
    {
        auto L = onr_paths::ResolveLayout(prey + L"\\winmm.dll", MockExists);
        True("ini not legacy", !L.iniLegacy);
        Eq("ini read path", L.iniReadPath, prey + L"\\OpenNR\\OpenNR.ini");
    }

    printf("\nstandalone_folder_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
