#pragma once
// [standalone-folder 2026-12-25] One central place for the OpenNR data directory and the standalone Agility SDK search.
//
// OptiScaler mode (module file name OpenNR.dll, loaded from OptiScaler\custom\OpenNR\ffx\):
//   data dir = the DLL folder itself (unchanged).
// Standalone mode (the same DLL renamed to dxgi.dll / version.dll / winmm.dll in the game root):
//   <game>\dxgi.dll | version.dll | winmm.dll      only the proxy DLL stays in the game root
//   <game>\OpenNR\                                data dir: OpenNR.ini, models\public, models\linalg, runtime\, logs\, captures\
//   <game>\OpenNR\D3D12\D3D12Core.dll             our Agility SDK 1.621
//   Old layout (models\ directly in the game root, settings in <game>\OpenNR_Standalone.ini) is accepted only as an
//   explicit, logged fallback, and only while <game>\OpenNR\models\public does not exist.
//
// Pure path logic (ExistsFn is injected) so the CPU regression test can mock module locations.
#include <windows.h>
#include <string>
#include <vector>

namespace onr_paths {

using ExistsFn = bool (*)(const std::wstring& path);

inline bool RealExists(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

inline std::wstring Join(const std::wstring& a, const wchar_t* b) {
    if (a.empty()) return b;
    wchar_t last = a.back();
    return (last == L'\\' || last == L'/') ? a + b : a + L"\\" + b;
}

inline std::wstring ParentDir(const std::wstring& p) {
    auto pos = p.find_last_of(L"\\/");
    return pos == std::wstring::npos ? L"." : p.substr(0, pos);
}

inline std::wstring LeafName(const std::wstring& p) {
    auto pos = p.find_last_of(L"\\/");
    return pos == std::wstring::npos ? p : p.substr(pos + 1);
}

inline bool IsStandaloneModuleName(const std::wstring& modulePath) {
    std::wstring f = LeafName(modulePath);
    for (auto& c : f) c = (wchar_t)towlower(c);
    return f == L"dxgi.dll" || f == L"version.dll" || f == L"winmm.dll";
}

struct Layout {
    bool standalone = false;
    bool legacyRootModels = false;   // standalone, old layout: models\ in the game root
    std::wstring modulePath;         // full path of our DLL
    std::wstring moduleDir;          // folder of our DLL (game root in standalone)
    std::wstring dataDir;            // base dir for models, runtime, cso, captures
    std::wstring logDir;             // folder that holds OpenNR.log
    std::wstring logPath;            // OpenNR.log
    std::wstring standaloneLogPath;  // OpenNR_Standalone.log (standalone only)
    std::wstring iniPath;            // standalone settings to write: <game>\OpenNR\OpenNR.ini
    std::wstring iniReadPath;        // standalone settings to read (may be the legacy root ini)
    bool iniLegacy = false;
};

inline Layout ResolveLayout(const std::wstring& modulePath, ExistsFn exists = RealExists) {
    Layout L;
    L.modulePath = modulePath;
    L.moduleDir = ParentDir(modulePath);
    L.standalone = IsStandaloneModuleName(modulePath);
    if (!L.standalone) {
        L.dataDir = L.moduleDir;
        L.logDir = L.moduleDir;
        L.logPath = Join(L.moduleDir, L"OpenNR.log");
        return L;
    }
    const std::wstring onr = Join(L.moduleDir, L"OpenNR");
    const bool newModels = exists(Join(onr, L"models\\public"));
    const bool rootModels = exists(Join(L.moduleDir, L"models\\public"));
    L.legacyRootModels = !newModels && rootModels;
    L.dataDir = L.legacyRootModels ? L.moduleDir : onr;
    L.logDir = Join(onr, L"logs");
    L.logPath = Join(L.logDir, L"OpenNR.log");
    L.standaloneLogPath = Join(L.logDir, L"OpenNR_Standalone.log");
    L.iniPath = Join(onr, L"OpenNR.ini");
    L.iniReadPath = L.iniPath;
    if (!exists(L.iniPath)) {
        std::wstring legacyIni = Join(L.moduleDir, L"OpenNR_Standalone.ini");
        if (exists(legacyIni)) { L.iniReadPath = legacyIni; L.iniLegacy = true; }
    }
    return L;
}

// Process-wide layout, resolved once from our own module path.
inline Layout& Current() {
    static Layout L = [] {
        HMODULE hm = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR)&RealExists, &hm);
        wchar_t buf[MAX_PATH] = {};
        GetModuleFileNameW(hm, buf, MAX_PATH);
        return ResolveLayout(buf);
    }();
    return L;
}

inline const std::wstring& GetOpenNRDataDir() { return Current().dataDir; }
inline bool IsStandalone() { return Current().standalone; }

struct AgilityCandidate {
    std::wstring dir;
    const char* label;
    bool legacy = false;
};

// Standalone Agility SDK search order:
//   1. <game>\OpenNR\D3D12
//   2. AgilitySdkDir from OpenNR.ini (relative paths are relative to the game root)
//   3. only for the old layout (models in the game root): <game>\runtime\linalg_d3d12, logged as legacy
// No OptiScaler-named folder is ever searched in standalone mode.
inline std::vector<AgilityCandidate> StandaloneAgilityCandidates(const Layout& L, const std::wstring& overrideDir) {
    std::vector<AgilityCandidate> c;
    c.push_back({ Join(Join(L.moduleDir, L"OpenNR"), L"D3D12"), "OpenNR\\D3D12", false });
    if (!overrideDir.empty()) {
        bool absolute = (overrideDir.size() > 1 && overrideDir[1] == L':') || overrideDir[0] == L'\\' || overrideDir[0] == L'/';
        c.push_back({ absolute ? overrideDir : Join(L.moduleDir, overrideDir.c_str()), "AgilitySdkDir (OpenNR.ini)", false });
    }
    if (L.legacyRootModels)
        c.push_back({ Join(L.moduleDir, L"runtime\\linalg_d3d12"), "legacy runtime\\linalg_d3d12 (old standalone layout)", true });
    return c;
}

inline bool MentionsOptiScaler(const std::wstring& p) {
    std::wstring s = p;
    for (auto& ch : s) ch = (wchar_t)towlower(ch);
    return s.find(L"optiscaler") != std::wstring::npos;
}

} // namespace onr_paths
