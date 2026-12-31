#include <share.h>
#include "plugin_host.h"
#include "opennr_paths.h"   // [standalone-folder] central data dir + Agility SDK candidates
#include "detours.h"
#include "imgui.h"
#include "imgui_impl_win32.h"

#include <algorithm>
#include <cstdarg>
#include <cstring>
#include <fstream>
#include <sstream>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace onr_sa {

static std::mutex g_logMx;
static FILE* g_logFile = nullptr;

std::wstring GetModuleDir() {
    HMODULE hm = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&GetModuleDir, &hm);
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(hm, buf, MAX_PATH);
    std::wstring s(buf);
    auto pos = s.find_last_of(L"\\/");
    return pos == std::wstring::npos ? L"." : s.substr(0, pos);
}

std::string WideToUtf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string out(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), out.data(), n, nullptr, nullptr);
    return out;
}

std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring out(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), out.data(), n);
    return out;
}

void Log(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_logMx);
    if (!g_logFile) {
        // [standalone-folder] <game>\OpenNR\logs\OpenNR_Standalone.log
        const auto& lay = onr_paths::Current();
        std::wstring p = lay.standalone ? lay.standaloneLogPath : GetModuleDir() + L"\\OpenNR_Standalone.log";
        if (lay.standalone) {
            CreateDirectoryW(onr_paths::Join(lay.moduleDir, L"OpenNR").c_str(), nullptr);
            CreateDirectoryW(lay.logDir.c_str(), nullptr);
        }
        // [shared-log 2026-12-30] allow other processes to read the log while the game is running
        g_logFile = _wfsopen(p.c_str(), L"w", _SH_DENYWR);
    }
    if (!g_logFile) return;
    SYSTEMTIME st{};
    GetLocalTime(&st);
    fprintf(g_logFile, "[%02u:%02u:%02u.%03u] ", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_logFile, fmt, ap);
    va_end(ap);
    fprintf(g_logFile, "\n");
    fflush(g_logFile);
}

DXGI_FORMAT MakeUavCompatibleColorFormat(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:
            return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:
            return DXGI_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:
            return DXGI_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS:
            return DXGI_FORMAT_R16G16B16A16_FLOAT;
        default:
            return fmt;
    }
}

DXGI_FORMAT MakeTypelessDepthFormat(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_R32_FLOAT:
        case DXGI_FORMAT_R32_TYPELESS:
            return DXGI_FORMAT_R32_TYPELESS;
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        case DXGI_FORMAT_R24G8_TYPELESS:
            return DXGI_FORMAT_R24G8_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        case DXGI_FORMAT_R32G8X24_TYPELESS:
            return DXGI_FORMAT_R32G8X24_TYPELESS;
        case DXGI_FORMAT_D16_UNORM:
        case DXGI_FORMAT_R16_UNORM:
        case DXGI_FORMAT_R16_TYPELESS:
            return DXGI_FORMAT_R16_TYPELESS;
        default:
            return DXGI_FORMAT_R32_TYPELESS;
    }
}

uint32_t DxgiToFfxFormat(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        case DXGI_FORMAT_R11G11B10_FLOAT:    return FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT;
        case DXGI_FORMAT_R10G10B10A2_UNORM:  return FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM:     return FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:return FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB;
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:return FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R32_FLOAT:
        case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_R32_TYPELESS:       return FFX_API_SURFACE_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_R16_FLOAT:          return FFX_API_SURFACE_FORMAT_R16_FLOAT;
        case DXGI_FORMAT_R16_UNORM:
        case DXGI_FORMAT_D16_UNORM:
        case DXGI_FORMAT_R16_TYPELESS:       return FFX_API_SURFACE_FORMAT_R16_UNORM;
        default:                             return FFX_API_SURFACE_FORMAT_UNKNOWN;
    }
}

bool IsHdrFormat(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R16G16B16A16_FLOAT || fmt == DXGI_FORMAT_R10G10B10A2_UNORM ||
           fmt == DXGI_FORMAT_R11G11B10_FLOAT || fmt == DXGI_FORMAT_R32G32B32A32_FLOAT;
}

bool IsSrgbFormat(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
}

static std::string FileVersionOf(const std::wstring& path) {
    DWORD h = 0, n = GetFileVersionInfoSizeW(path.c_str(), &h);
    if (!n) return "?";
    std::vector<char> b(n);
    VS_FIXEDFILEINFO* fi = nullptr; UINT l = 0;
    if (!GetFileVersionInfoW(path.c_str(), 0, n, b.data()) || !VerQueryValueW(b.data(), L"\\", (void**)&fi, &l) || !fi) return "?";
    char s[64];
    snprintf(s, sizeof s, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS));
    return s;
}

static const char* LinAlgTierText(ID3D12Device* dev, unsigned& tier) {
    tier = 0;
    if (!dev) return "no device";
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    HRESULT hr = dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof la);
    if (FAILED(hr)) return "not supported by this D3D12 runtime";
    tier = (unsigned)la.LinearAlgebraTier;
    return "ok";
}

HRESULT CreateAgilityD3D12Device(IDXGIAdapter* adapter, D3D_FEATURE_LEVEL fl, ID3D12Device** outDevice, bool* outAgilityUsed) {
    if (outAgilityUsed) *outAgilityUsed = false;
    if (!outDevice) return E_INVALIDARG;
    *outDevice = nullptr;

    // [standalone-folder] <game>\OpenNR\D3D12 first, then AgilitySdkDir from OpenNR.ini; the old layout may also use
    // <game>\runtime\linalg_d3d12 (logged). OptiScaler-named folders are not searched in standalone mode.
    const auto& lay = onr_paths::Current();
    auto candidates = onr_paths::StandaloneAgilityCandidates(lay, Utf8ToWide(PluginHost::Get().Config().agilitySdkDir));

    std::string chosenDir, chosenVer;
    for (const auto& c : candidates) {
        std::wstring core = c.dir + L"\\D3D12Core.dll";
        bool found = GetFileAttributesW(core.c_str()) != INVALID_FILE_ATTRIBUTES;
        Log("Agility candidate [%s]: %s -> %s", c.label, WideToUtf8(c.dir).c_str(), found ? "D3D12Core.dll found" : "not present");
        if (found && chosenDir.empty()) {
            chosenDir = WideToUtf8(c.dir);
            chosenVer = FileVersionOf(core);
            if (c.legacy)
                Log("Agility: OLD STANDALONE LAYOUT fallback - using %s. Copy D3D12Core.dll and D3D12SDKLayers.dll 1.621 into %s\\OpenNR\\D3D12.",
                    chosenDir.c_str(), WideToUtf8(lay.moduleDir).c_str());
        }
    }
    if (chosenDir.empty())
        Log("Agility: no D3D12Core.dll in %s\\OpenNR\\D3D12 (or AgilitySdkDir). Put Agility SDK 1.621 there; using the system D3D12 for now.",
            WideToUtf8(lay.moduleDir).c_str());

    if (!chosenDir.empty()) {
        ComPtr<ID3D12SDKConfiguration1> sdkCfg;
        HRESULT hrCfg = D3D12GetInterface(CLSID_D3D12SDKConfiguration, IID_PPV_ARGS(&sdkCfg));
        if (SUCCEEDED(hrCfg) && sdkCfg) {
            ComPtr<ID3D12DeviceFactory> factory;
            HRESULT hrFac = sdkCfg->CreateDeviceFactory(621, chosenDir.c_str(), IID_PPV_ARGS(&factory));
            if (SUCCEEDED(hrFac) && factory) {
                // Retail Agility SDK 1.621: the preview-SDK experimental shader model feature is no longer enabled (it needed Developer Mode and is not required).
                HRESULT hrDev = factory->CreateDevice(adapter, fl, IID_PPV_ARGS(outDevice));
                if (SUCCEEDED(hrDev) && *outDevice) {
                    if (outAgilityUsed) *outAgilityUsed = true;
                    unsigned tier = 0; const char* tq = LinAlgTierText(*outDevice, tier);
                    Log("OpenNR startup: mode=standalone, data dir=%s", WideToUtf8(onr_paths::GetOpenNRDataDir()).c_str());
                    Log("OpenNR startup: Agility SDK dir=%s, D3D12Core version %s (requested 621), LinAlg tier 0x%X (%s)",
                        chosenDir.c_str(), chosenVer.c_str(), tier, tq);
                    return S_OK;
                }
                Log("Agility factory CreateDevice failed: 0x%08lx", (unsigned long)hrDev);
            } else {
                Log("CreateDeviceFactory(621, %s) failed: 0x%08lx", chosenDir.c_str(), (unsigned long)hrFac);
            }
        } else {
            Log("D3D12GetInterface(CLSID_D3D12SDKConfiguration) failed: 0x%08lx", (unsigned long)hrCfg);
        }
    }

    HRESULT hr = D3D12CreateDevice(adapter, fl, IID_PPV_ARGS(outDevice));
    unsigned tier = 0; const char* tq = LinAlgTierText(*outDevice, tier);
    Log("Standard D3D12CreateDevice hr=0x%08lx", (unsigned long)hr);
    Log("OpenNR startup: mode=standalone, data dir=%s, Agility SDK: system D3D12 (no OpenNR Agility SDK loaded), LinAlg tier 0x%X (%s)",
        WideToUtf8(onr_paths::GetOpenNRDataDir()).c_str(), tier, tq);
    return hr;
}

static ::OptiPlugin* g_dummyPluginHandle = reinterpret_cast<::OptiPlugin*>(1);

static bool Api_RegisterTab(OptiPlugin*, const char* name, const char* desc, OptiDrawTabFn draw, void* ud) {
    return PluginHost::Get().RegisterTab(name, desc, draw, ud);
}

static void Api_Section(const char* title) {
    auto& h = PluginHost::Get();
    if (!h.m_inDrawCallback) return;
    if (h.m_cardOpen) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
    }
    if (title && *title) {
        ImGui::TextColored(ImVec4(0.45f, 0.80f, 1.0f, 1.0f), "%s", title);
        ImGui::Spacing();
    }
    h.m_cardOpen = true;
}

static void Api_Separator() { if (PluginHost::Get().m_inDrawCallback) ImGui::Separator(); }
static void Api_SameLine()  { if (PluginHost::Get().m_inDrawCallback) ImGui::SameLine(); }
static void Api_Spacing()   { if (PluginHost::Get().m_inDrawCallback) ImGui::Spacing(); }

static void Api_Disabled(bool disabled) {
    auto& h = PluginHost::Get();
    if (!h.m_inDrawCallback) return;
    if (disabled && !h.m_disabledBlock) { ImGui::BeginDisabled(true); h.m_disabledBlock = true; }
    else if (!disabled && h.m_disabledBlock) { ImGui::EndDisabled(); h.m_disabledBlock = false; }
}

static void Api_ItemTooltip(const char* text) {
    if (PluginHost::Get().m_inDrawCallback && text && *text && ImGui::IsItemHovered())
        ImGui::SetTooltip("%s", text);
}

static bool Api_ItemDeactivatedAfterEdit() {
    return PluginHost::Get().m_inDrawCallback ? ImGui::IsItemDeactivatedAfterEdit() : false;
}

static void Api_Text(const char* text) {
    if (PluginHost::Get().m_inDrawCallback && text) ImGui::TextUnformatted(text);
}

static void Api_TextDisabled(const char* text) {
    if (PluginHost::Get().m_inDrawCallback && text) ImGui::TextDisabled("%s", text);
}

static void Api_TextColored(float r, float g, float b, float a, const char* text) {
    if (PluginHost::Get().m_inDrawCallback && text) ImGui::TextColored(ImVec4(r, g, b, a), "%s", text);
}

static bool Api_Button(const char* label) {
    return (PluginHost::Get().m_inDrawCallback && label) ? ImGui::Button(label) : false;
}

static bool Api_Checkbox(const char* label, bool* value) {
    return (PluginHost::Get().m_inDrawCallback && label && value) ? ImGui::Checkbox(label, value) : false;
}

static bool Api_SliderFloat(const char* label, float* value, float mn, float mx, const char* fmt) {
    return (PluginHost::Get().m_inDrawCallback && label && value)
        ? ImGui::SliderFloat(label, value, mn, mx, fmt ? fmt : "%.3f") : false;
}

static bool Api_SliderInt(const char* label, int32_t* value, int32_t mn, int32_t mx, const char* fmt) {
    return (PluginHost::Get().m_inDrawCallback && label && value)
        ? ImGui::SliderInt(label, value, mn, mx, fmt ? fmt : "%d") : false;
}

static bool Api_Combo(const char* label, int32_t* current, const char* const* items, int32_t itemCount, const bool* itemDisabled) {
    if (!PluginHost::Get().m_inDrawCallback || !label || !current || !items || itemCount <= 0) return false;
    const char* preview = (*current >= 0 && *current < itemCount && items[*current]) ? items[*current] : "";
    bool changed = false;
    if (ImGui::BeginCombo(label, preview)) {
        for (int32_t i = 0; i < itemCount; ++i) {
            bool dis = itemDisabled ? itemDisabled[i] : false;
            if (dis) ImGui::BeginDisabled(true);
            bool sel = (*current == i);
            if (ImGui::Selectable(items[i] ? items[i] : "", sel)) {
                *current = i;
                changed = true;
            }
            if (sel) ImGui::SetItemDefaultFocus();
            if (dis) ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
    return changed;
}

static bool Api_InputText(const char* label, char* buffer, size_t bufferSize) {
    return (PluginHost::Get().m_inDrawCallback && label && buffer && bufferSize > 0)
        ? ImGui::InputText(label, buffer, bufferSize) : false;
}

static bool Api_ColorEdit(const char* label, float* rgba, bool withAlpha) {
    if (!PluginHost::Get().m_inDrawCallback || !label || !rgba) return false;
    return withAlpha ? ImGui::ColorEdit4(label, rgba) : ImGui::ColorEdit3(label, rgba);
}

static bool Api_IsMenuOpen() { return PluginHost::Get().IsMenuOpen(); }
static bool Api_GetBool(OptiPlugin*, const char* k, bool d) { return PluginHost::Get().GetSettingBool(k, d); }
static int32_t Api_GetInt(OptiPlugin*, const char* k, int32_t d) { return PluginHost::Get().GetSettingInt(k, d); }
static float Api_GetFloat(OptiPlugin*, const char* k, float d) { return PluginHost::Get().GetSettingFloat(k, d); }
static bool Api_GetString(OptiPlugin*, const char* k, char* b, size_t sz, const char* d) { return PluginHost::Get().GetSettingString(k, b, sz, d); }
static void Api_SetBool(OptiPlugin*, const char* k, bool v) { PluginHost::Get().SetSettingBool(k, v); }
static void Api_SetInt(OptiPlugin*, const char* k, int32_t v) { PluginHost::Get().SetSettingInt(k, v); }
static void Api_SetFloat(OptiPlugin*, const char* k, float v) { PluginHost::Get().SetSettingFloat(k, v); }
static void Api_SetString(OptiPlugin*, const char* k, const char* v) { PluginHost::Get().SetSettingString(k, v); }
static void Api_ResetValue(OptiPlugin*, const char* k) { PluginHost::Get().ResetSetting(k); }
static bool Api_SaveSettings(OptiPlugin*) { return PluginHost::Get().SaveIni(); }

static void Api_Log(OptiPlugin*, OptiLogLevel level, const char* msg) {
    const char* tag = level == OptiLog_Error ? "E" : level == OptiLog_Warn ? "W" : level == OptiLog_Info ? "I" : "D";
    Log("[OpenNR/%s] %s", tag, msg ? msg : "");
}

static bool Api_ReInitUpscalers(OptiPlugin*) {
    PluginHost::Get().RequestReinit();
    return true;
}

static bool Api_RegisterProvider(OptiPlugin*, const char*, OptiProviderKind, OptiGetProcFn, void*) {
    return true;
}

typedef void (*PFN_OptiStatusFlags)(const char* const* labels, const bool* on, int32_t count, int32_t columns);
struct OptiPluginApiV4 {
    OptiPluginApi base;
    PFN_OptiStatusFlags StatusFlags;
};

static void Api_StatusFlags(const char* const* labels, const bool* on, int32_t count, int32_t columns) {
    if (!PluginHost::Get().m_inDrawCallback || !labels || !on || count <= 0) return;
    // [capch-layout 2026-12-30] a single flag is drawn inline (dot only, width of the dot) instead of in a
    // full-width stretch table, so a SameLine() item after it stays inside the window.
    if (count == 1) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float lineH = ImGui::GetTextLineHeight();
        const float r = (lineH * 0.28f > 3.5f) ? (lineH * 0.28f) : 3.5f;
        ImVec2 p = ImGui::GetCursorScreenPos();
        ImVec2 c(p.x + r + 2.0f, p.y + lineH * 0.5f);
        if (on[0]) dl->AddCircleFilled(c, r, IM_COL32(78, 220, 100, 255), 16);
        else dl->AddCircle(c, r, IM_COL32(140, 145, 155, 185), 16, 1.5f);
        const char* lbl = labels[0] ? labels[0] : "";
        const float lblW = lbl[0] ? (ImGui::CalcTextSize(lbl).x + 4.0f) : 0.0f;
        ImGui::Dummy(ImVec2(r * 2.0f + 6.0f + lblW, lineH));
        if (lbl[0]) {
            ImGui::SameLine(0.0f, 2.0f);
            if (on[0]) ImGui::TextUnformatted(lbl);
            else ImGui::TextDisabled("%s", lbl);
        }
        return;
    }
    int cols = (columns > 0 && columns <= 8) ? columns : 4;
    if (ImGui::BeginTable("##OnrStatusFlags", cols, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoSavedSettings)) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float lineH = ImGui::GetTextLineHeight();
        const float r = (lineH * 0.28f > 3.5f) ? (lineH * 0.28f) : 3.5f;
        for (int i = 0; i < count; ++i) {
            ImGui::TableNextColumn();
            ImVec2 p = ImGui::GetCursorScreenPos();
            ImVec2 c(p.x + r + 2.0f, p.y + lineH * 0.5f);
            if (on[i]) {
                dl->AddCircleFilled(c, r, IM_COL32(78, 220, 100, 255), 16);
            } else {
                dl->AddCircle(c, r, IM_COL32(140, 145, 155, 185), 16, 1.5f);
            }
            ImGui::Dummy(ImVec2(r * 2.0f + 6.0f, lineH));
            ImGui::SameLine(0.0f, 2.0f);
            const char* lbl = labels[i] ? labels[i] : "";
            if (on[i]) ImGui::TextUnformatted(lbl);
            else ImGui::TextDisabled("%s", lbl);
        }
        ImGui::EndTable();
    }
}

static OptiPluginApiV4 g_pluginApiV4 = {
    {
    sizeof(OptiPluginApiV4),
    4,
    Api_RegisterTab,
    Api_Section,
    Api_Separator,
    Api_SameLine,
    Api_Spacing,
    Api_Disabled,
    Api_ItemTooltip,
    Api_ItemDeactivatedAfterEdit,
    Api_Text,
    Api_TextDisabled,
    Api_TextColored,
    Api_Button,
    Api_Checkbox,
    Api_SliderFloat,
    Api_SliderInt,
    Api_Combo,
    Api_InputText,
    Api_ColorEdit,
    Api_IsMenuOpen,
    Api_GetBool,
    Api_GetInt,
    Api_GetFloat,
    Api_GetString,
    Api_SetBool,
    Api_SetInt,
    Api_SetFloat,
    Api_SetString,
    Api_ResetValue,
    Api_SaveSettings,
    Api_Log,
    Api_ReInitUpscalers,
    Api_RegisterProvider
    },
    Api_StatusFlags
};

PluginHost& PluginHost::Get() {
    static PluginHost* inst = new PluginHost(); return *inst;
}

static std::string Trim(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return s.substr(i);
}

void PluginHost::LoadIni() {
    std::lock_guard<std::mutex> lk(m_mx);
    // [standalone-folder] settings live in <game>\OpenNR\OpenNR.ini. An old <game>\OpenNR_Standalone.ini is read once
    // as a fallback (logged); saving always writes <game>\OpenNR\OpenNR.ini.
    const auto& lay = onr_paths::Current();
    m_iniPath = lay.standalone ? lay.iniPath : GetModuleDir() + L"\\OpenNR_Standalone.ini";
    std::wstring readPath = lay.standalone ? lay.iniReadPath : m_iniPath;
    m_pluginSettings.clear();

    std::ifstream f(readPath);
    if (lay.standalone && lay.iniLegacy && f.is_open())
        Log("Settings: OLD STANDALONE LAYOUT - reading %s. It will be saved as %s; the old file can then be deleted.",
            WideToUtf8(readPath).c_str(), WideToUtf8(m_iniPath).c_str());
    else if (lay.standalone)
        Log("Settings: %s%s", WideToUtf8(m_iniPath).c_str(), f.is_open() ? "" : " (not present, using defaults)");
    if (f.is_open()) {
        std::string line, sec;
        while (std::getline(f, line)) {
            line = Trim(line);
            if (line.empty() || line[0] == ';' || line[0] == '#') continue;
            if (line.front() == '[' && line.back() == ']') {
                sec = Trim(line.substr(1, line.size() - 2));
                continue;
            }
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = Trim(line.substr(0, eq));
            std::string v = Trim(line.substr(eq + 1));
            if (_stricmp(sec.c_str(), "Standalone") == 0) {
                if (_stricmp(k.c_str(), "ShortcutKey") == 0) m_cfg.shortcutKey = (uint32_t)strtoul(v.c_str(), nullptr, 0);
                else if (_stricmp(k.c_str(), "AllowNonViewportDepth") == 0) m_cfg.allowNonViewportDepth = (v == "1" || _stricmp(v.c_str(), "true") == 0);
                else if (_stricmp(k.c_str(), "InvertDepth") == 0) m_cfg.invertDepth = (v == "1" || _stricmp(v.c_str(), "true") == 0);
                else if (_stricmp(k.c_str(), "CopyDepthBeforeClear") == 0) m_cfg.copyDepthBeforeClear = (v == "1" || _stricmp(v.c_str(), "true") == 0);
                else if (_stricmp(k.c_str(), "ManualDepthIndex") == 0) m_cfg.manualDepthIndex = atoi(v.c_str());
                else if (_stricmp(k.c_str(), "AgilitySdkDir") == 0) m_cfg.agilitySdkDir = v;
                else if (_stricmp(k.c_str(), "OpenNRDllPath") == 0) m_cfg.openNrDllPath = v;
            } else if (_stricmp(sec.c_str(), "Plugin.OpenNR") == 0) {
                m_pluginSettings.emplace_back(k, v);
            }
        }
    }

    auto hasKey = [&](const char* k) {
        for (const auto& kv : m_pluginSettings)
            if (_stricmp(kv.first.c_str(), k) == 0) return true;
        return false;
    };
    if (!hasKey("Tonemap")) m_pluginSettings.emplace_back("Tonemap", "2");
    if (!hasKey("UseMotionVectors")) m_pluginSettings.emplace_back("UseMotionVectors", "true");
}

bool PluginHost::SaveIni() {
    std::lock_guard<std::mutex> lk(m_mx);
    if (m_iniPath.empty()) {
        const auto& lay = onr_paths::Current();
        m_iniPath = lay.standalone ? lay.iniPath : GetModuleDir() + L"\\OpenNR_Standalone.ini";
    }
    if (onr_paths::IsStandalone())
        CreateDirectoryW(onr_paths::Join(onr_paths::Current().moduleDir, L"OpenNR").c_str(), nullptr);
    std::ofstream f(m_iniPath, std::ios::trunc);
    if (!f.is_open()) return false;
    f << "[Standalone]\n";
    char hexBuf[32];
    snprintf(hexBuf, sizeof(hexBuf), "0x%X", m_cfg.shortcutKey);
    f << "ShortcutKey = " << hexBuf << "\n";
    f << "AllowNonViewportDepth = " << (m_cfg.allowNonViewportDepth ? "true" : "false") << "\n";
    f << "InvertDepth = " << (m_cfg.invertDepth ? "true" : "false") << "\n";
    f << "CopyDepthBeforeClear = " << (m_cfg.copyDepthBeforeClear ? "true" : "false") << "\n";
    f << "ManualDepthIndex = " << m_cfg.manualDepthIndex << "\n";
    if (!m_cfg.agilitySdkDir.empty()) f << "AgilitySdkDir = " << m_cfg.agilitySdkDir << "\n";
    f << "\n[Plugin.OpenNR]\n";
    for (const auto& kv : m_pluginSettings) {
        f << kv.first << " = " << kv.second << "\n";
    }
    return true;
}

bool PluginHost::Initialize() {
    if (m_initialized) return true;
    LoadIni();

    // Unified single DLL: bind directly to our own in-process exports
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&GetModuleDir, &m_openNrMod);
    Log("Unified OpenNR module bound in-process: %p", (void*)m_openNrMod);

    if (m_openNrMod) {
        m_pfnPluginInit = (PFN_OptiPluginInit)GetProcAddress(m_openNrMod, OPTI_PLUGIN_INIT_NAME);
        m_ffxCreate = (PfnFfxCreateContext)GetProcAddress(m_openNrMod, "ffxCreateContext");
        m_ffxDispatch = (PfnFfxDispatch)GetProcAddress(m_openNrMod, "ffxDispatch");
        m_ffxDestroy = (PfnFfxDestroyContext)GetProcAddress(m_openNrMod, "ffxDestroyContext");

        if (m_pfnPluginInit) {
            bool ok = m_pfnPluginInit(&g_pluginApiV4.base, g_dummyPluginHandle);
            Log("OptiPluginInit returned %d (tabs=%zu)", (int)ok, m_tabs.size());
        } else {
            Log("Unified module missing OptiPluginInit export");
        }
    }

    m_initialized = true;
    return true;
}

void PluginHost::Shutdown() {
    DetachWindow();
    m_openNrMod = nullptr;
    m_initialized = false;
}


// ---- Overlay input capture hooks (blocks CryEngine/DirectInput/RawInput/ClipCursor while menu is open) ----
namespace {
    typedef BOOL(WINAPI* PFN_ClipCursor)(const RECT*);
    typedef BOOL(WINAPI* PFN_SetCursorPos)(int, int);
    typedef UINT(WINAPI* PFN_GetRawInputData)(HRAWINPUT, UINT, LPVOID, PUINT, UINT);
    typedef UINT(WINAPI* PFN_GetRawInputBuffer)(PRAWINPUT, PUINT, UINT);
    typedef HRESULT(STDMETHODCALLTYPE* PFN_DiGetDeviceState)(void*, DWORD, LPVOID);
    typedef HRESULT(STDMETHODCALLTYPE* PFN_DiGetDeviceData)(void*, DWORD, void*, LPDWORD, DWORD);

    PFN_ClipCursor        o_ClipCursor = nullptr;
    PFN_SetCursorPos      o_SetCursorPos = nullptr;
    PFN_GetRawInputData   o_GetRawInputData = nullptr;
    PFN_GetRawInputBuffer o_GetRawInputBuffer = nullptr;
    PFN_DiGetDeviceState  o_DiGetDeviceState = nullptr;
    PFN_DiGetDeviceData   o_DiGetDeviceData = nullptr;
    std::atomic<bool>     g_user32InputHooked{ false };
    std::atomic<bool>     g_dinputHooked{ false };

    BOOL WINAPI hk_ClipCursor(const RECT* lpRect) {
        if (PluginHost::Get().IsMenuOpen() && lpRect != nullptr) return TRUE;
        return o_ClipCursor(lpRect);
    }
    BOOL WINAPI hk_SetCursorPos(int X, int Y) {
        if (PluginHost::Get().IsMenuOpen()) return TRUE;
        return o_SetCursorPos(X, Y);
    }
    UINT WINAPI hk_GetRawInputData(HRAWINPUT hRawInput, UINT uiCommand, LPVOID pData, PUINT pcbSize, UINT cbSizeHeader) {
        if (PluginHost::Get().IsMenuOpen()) return 0;
        return o_GetRawInputData(hRawInput, uiCommand, pData, pcbSize, cbSizeHeader);
    }
    UINT WINAPI hk_GetRawInputBuffer(PRAWINPUT pData, PUINT pcbSize, UINT cbSizeHeader) {
        if (PluginHost::Get().IsMenuOpen()) return 0;
        return o_GetRawInputBuffer(pData, pcbSize, cbSizeHeader);
    }
    HRESULT STDMETHODCALLTYPE hk_DiGetDeviceState(void* self, DWORD cbData, LPVOID lpvData) {
        if (PluginHost::Get().IsMenuOpen()) {
            if (lpvData && cbData > 0) memset(lpvData, 0, cbData);
            return S_OK;
        }
        return o_DiGetDeviceState(self, cbData, lpvData);
    }
    HRESULT STDMETHODCALLTYPE hk_DiGetDeviceData(void* self, DWORD cbObjectData, void* rgdod, LPDWORD pdwInOut, DWORD dwFlags) {
        if (PluginHost::Get().IsMenuOpen()) {
            if (pdwInOut) *pdwInOut = 0;
            return S_OK;
        }
        return o_DiGetDeviceData(self, cbObjectData, rgdod, pdwInOut, dwFlags);
    }

    void InstallUser32InputHooks() {
        if (g_user32InputHooked.exchange(true)) return;
        HMODULE u32 = GetModuleHandleW(L"user32.dll");
        if (!u32) return;
        o_ClipCursor        = (PFN_ClipCursor)GetProcAddress(u32, "ClipCursor");
        o_SetCursorPos      = (PFN_SetCursorPos)GetProcAddress(u32, "SetCursorPos");
        o_GetRawInputData   = (PFN_GetRawInputData)GetProcAddress(u32, "GetRawInputData");
        o_GetRawInputBuffer = (PFN_GetRawInputBuffer)GetProcAddress(u32, "GetRawInputBuffer");
        DetourTransactionBegin();
        DetourUpdateThread(GetCurrentThread());
        if (o_ClipCursor)        DetourAttach(&(PVOID&)o_ClipCursor, hk_ClipCursor);
        if (o_SetCursorPos)      DetourAttach(&(PVOID&)o_SetCursorPos, hk_SetCursorPos);
        if (o_GetRawInputData)   DetourAttach(&(PVOID&)o_GetRawInputData, hk_GetRawInputData);
        if (o_GetRawInputBuffer) DetourAttach(&(PVOID&)o_GetRawInputBuffer, hk_GetRawInputBuffer);
        LONG r = DetourTransactionCommit();
        Log("Input hooks (user32) installed: err=%ld", r);
    }

    void TryInstallDirectInputHooks() {
        if (g_dinputHooked.load()) return;
        HMODULE hDi = GetModuleHandleW(L"dinput8.dll");
        if (!hDi) return;
        typedef HRESULT(WINAPI* PFN_DirectInput8Create)(HINSTANCE, DWORD, REFIID, LPVOID*, IUnknown*);
        auto pCreate = (PFN_DirectInput8Create)GetProcAddress(hDi, "DirectInput8Create");
        if (!pCreate) return;
        static const GUID kIID_IDirectInput8A = { 0xBF798030, 0x483A, 0x4DA2, { 0xAA, 0x99, 0x5D, 0x64, 0xED, 0x36, 0x97, 0x00 } };
        static const GUID kGUID_SysMouse      = { 0x6F1D2B60, 0xD5A0, 0x11CF, { 0xBF, 0xC7, 0x44, 0x45, 0x53, 0x54, 0x00, 0x00 } };
        IUnknown* di = nullptr;
        if (FAILED(pCreate(GetModuleHandleW(nullptr), 0x0800, kIID_IDirectInput8A, (LPVOID*)&di, nullptr)) || !di) return;
        // IDirectInput8::CreateDevice is vtable index 3
        typedef HRESULT(STDMETHODCALLTYPE* PFN_CreateDevice)(void*, REFGUID, void**, IUnknown*);
        void** diVt = *(void***)di;
        auto fnCreateDev = (PFN_CreateDevice)diVt[3];
        IUnknown* dev = nullptr;
        if (SUCCEEDED(fnCreateDev(di, kGUID_SysMouse, (void**)&dev, nullptr)) && dev) {
            void** devVt = *(void***)dev;
            if (!g_dinputHooked.exchange(true)) {
                o_DiGetDeviceState = (PFN_DiGetDeviceState)devVt[9];
                o_DiGetDeviceData  = (PFN_DiGetDeviceData)devVt[10];
                DetourTransactionBegin();
                DetourUpdateThread(GetCurrentThread());
                if (o_DiGetDeviceState) DetourAttach(&(PVOID&)o_DiGetDeviceState, hk_DiGetDeviceState);
                if (o_DiGetDeviceData)  DetourAttach(&(PVOID&)o_DiGetDeviceData, hk_DiGetDeviceData);
                LONG r = DetourTransactionCommit();
                Log("Input hooks (dinput8 GetDeviceState/Data) installed: err=%ld", r);
            }
            dev->Release();
        }
        di->Release();
    }
}

void PluginHost::AttachWindow(HWND hwnd) {
    if (!hwnd || m_hwnd == hwnd) return;
    DetachWindow();
    m_hwnd = hwnd;
    m_origWndProc = (WNDPROC)SetWindowLongPtrW(hwnd, GWLP_WNDPROC, (LONG_PTR)&PluginHost::HookedWndProc);
    Log("Attached WndProc hook to HWND %p (hotkey=0x%X)", (void*)hwnd, m_cfg.shortcutKey);
    InstallUser32InputHooks();
    TryInstallDirectInputHooks();
}

void PluginHost::DetachWindow() {
    if (m_hwnd && m_origWndProc) {
        SetWindowLongPtrW(m_hwnd, GWLP_WNDPROC, (LONG_PTR)m_origWndProc);
    }
    m_hwnd = nullptr;
    m_origWndProc = nullptr;
}

LRESULT CALLBACK PluginHost::HookedWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto& host = PluginHost::Get();
    if ((msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN) && wParam == host.m_cfg.shortcutKey && (lParam & (1 << 30)) == 0) {
        bool nowOpen = !host.m_menuOpen.load();
        host.m_menuOpen.store(nowOpen);
        if (nowOpen) {
            TryInstallDirectInputHooks();
            if (o_ClipCursor) o_ClipCursor(nullptr); else ClipCursor(nullptr);
            ReleaseCapture();
        }
        return 0;
    }
    if (host.m_menuOpen.load()) {
        if (ImGui::GetCurrentContext()) {
            ImGui_ImplWin32_WndProcHandler(hwnd, msg, wParam, lParam);
        }
        if (msg == WM_SETCURSOR) {
            SetCursor(LoadCursorW(nullptr, IDC_ARROW));
            return TRUE;
        }
        if (msg == WM_INPUT ||
            (msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST) ||
            (msg >= WM_KEYFIRST && msg <= WM_KEYLAST)) {
            return 0;
        }
    }
    return CallWindowProcW(host.m_origWndProc, hwnd, msg, wParam, lParam);
}

void PluginHost::DrawOverlay(const StandaloneStatus& st) {
    if (!m_menuOpen.load()) return;
    ImGui::GetIO().MouseDrawCursor = true;

    ImGui::SetNextWindowSize(ImVec2(640, 560), ImGuiCond_FirstUseEver);
    bool open = true;
    if (ImGui::Begin("OpenNR Standalone (End)", &open)) {
        if (ImGui::BeginTabBar("OpenNRStandaloneTabs")) {
            for (const auto& tab : m_tabs) {
                if (ImGui::BeginTabItem(tab.name.c_str())) {
                    m_inDrawCallback = true;
                    m_cardOpen = false;
                    m_disabledBlock = false;
                    if (tab.draw) tab.draw(tab.userData);
                    if (m_disabledBlock) { ImGui::EndDisabled(); m_disabledBlock = false; }
                    m_inDrawCallback = false;
                    ImGui::EndTabItem();
                }
            }

            if (ImGui::BeginTabItem("Standalone")) {
                ImGui::Text("API: %s | %ux%u | %.1f FPS | Frames: %llu",
                            st.apiName, st.width, st.height, st.fps, (unsigned long long)st.frameCount);
                ImGui::Text("OpenNR: %s | Dispatched: %s | Agility 621: %s | SharedFence: %s",
                            st.openNrLoaded ? "Unified In-Proc" : "MISSING",
                            st.openNrDispatched ? "Yes" : "No",
                            st.agilityLoaded ? "Yes" : "No",
                            st.bridgeSharedFence ? "Yes" : "No");
                ImGui::Separator();

                ImGui::Checkbox("Invert Depth (Reversed-Z)", &m_cfg.invertDepth);
                ImGui::Checkbox("Allow Non-Viewport Depth Buffers", &m_cfg.allowNonViewportDepth);
                ImGui::Checkbox("Copy Depth Before Clear", &m_cfg.copyDepthBeforeClear);
                if (ImGui::Button("Re-init OpenNR Context")) RequestReinit();
                ImGui::SameLine();
                if (ImGui::Button("Save Standalone INI")) SaveIni();

                ImGui::Separator();
                ImGui::Text("Tracked Depth Buffers (%zu):", st.depthCandidates.size());
                if (ImGui::RadioButton("Auto (Best Heuristic)", m_cfg.manualDepthIndex < 0))
                    m_cfg.manualDepthIndex = -1;
                for (const auto& d : st.depthCandidates) {
                    char lbl[160];
                    snprintf(lbl, sizeof(lbl), "#%u: %ux%u fmt=%u draws=%u clears=%u%s%s",
                             d.index, d.width, d.height, (unsigned)d.format, d.draws, d.clears,
                             d.fromPreClearSnapshot ? " [pre-clear]" : "",
                             d.selected ? " [ACTIVE]" : "");
                    if (ImGui::RadioButton(lbl, m_cfg.manualDepthIndex == (int)d.index))
                        m_cfg.manualDepthIndex = (int)d.index;
                }
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
    if (!open) m_menuOpen.store(false);
}

ffxReturnCode_t PluginHost::CreateFfxContext(ffxContext* ctx, ID3D12Device* dev, uint32_t w, uint32_t h,
                                             bool hdr, bool nonLinear, bool invertDepth) {
    if (!m_ffxCreate || !ctx || !dev) return FFX_API_RETURN_ERROR_PARAMETER;
    ffxCreateBackendDX12Desc be{};
    be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
    be.device = dev;

    ffxCreateContextDescUpscale up{};
    up.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    up.header.pNext = &be.header;
    up.maxRenderSize = { w, h };
    up.maxUpscaleSize = { w, h };
    up.flags = 0;
    if (hdr) up.flags |= FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
    if (nonLinear) up.flags |= FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
    if (invertDepth) up.flags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;

    return m_ffxCreate(ctx, &up.header, nullptr);
}

ffxReturnCode_t PluginHost::DispatchFfx(ffxContext* ctx, ID3D12GraphicsCommandList* cl,
                                        ID3D12Resource* colorIn, DXGI_FORMAT colorFmt,
                                        ID3D12Resource* depthIn, DXGI_FORMAT depthFmt,
                                        ID3D12Resource* colorOut, DXGI_FORMAT outFmt,
                                        uint32_t w, uint32_t h, float frameTimeMs, bool reset,
                                        ID3D12Resource* mvIn) {
    if (!m_ffxDispatch || !ctx || !*ctx || !cl || !colorIn || !colorOut)
        return FFX_API_RETURN_ERROR_PARAMETER;

    ffxDispatchDescUpscale u{};
    u.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    u.commandList = cl;

    u.color = ffxApiGetResourceDX12(colorIn, FFX_API_RESOURCE_STATE_COMPUTE_READ, 0);
    u.color.description.format = DxgiToFfxFormat(colorFmt);

    if (depthIn) {
        u.depth = ffxApiGetResourceDX12(depthIn, FFX_API_RESOURCE_STATE_COMPUTE_READ, 0);
        u.depth.description.format = DxgiToFfxFormat(depthFmt);
    }

    if (mvIn) {
        u.motionVectors = ffxApiGetResourceDX12(mvIn, FFX_API_RESOURCE_STATE_COMPUTE_READ, 0);
        u.motionVectors.description.format = FFX_API_SURFACE_FORMAT_R16G16_FLOAT;
    }

    u.output = ffxApiGetResourceDX12(colorOut, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, 0);
    u.output.description.format = DxgiToFfxFormat(outFmt);

    u.renderSize = { w, h };
    u.upscaleSize = { w, h };
    u.jitterOffset = { 0.0f, 0.0f };
    u.motionVectorScale = { 1.0f, 1.0f };
    u.frameTimeDelta = frameTimeMs > 0.1f ? frameTimeMs : 16.666f;
    u.preExposure = 1.0f;
    u.cameraNear = m_cfg.invertDepth ? 1000.0f : 0.1f;
    u.cameraFar = m_cfg.invertDepth ? 0.1f : 1000.0f;
    u.cameraFovAngleVertical = 1.0472f;
    u.reset = reset;

    return m_ffxDispatch(ctx, &u.header);
}

void PluginHost::DestroyFfxContext(ffxContext* ctx) {
    if (m_ffxDestroy && ctx && *ctx) {
        m_ffxDestroy(ctx, nullptr);
        *ctx = nullptr;
    }
}

bool PluginHost::RegisterTab(const char* name, const char* desc, OptiDrawTabFn draw, void* ud) {
    if (!name || !draw) return false;
    std::lock_guard<std::mutex> lk(m_mx);
    m_tabs.push_back({ name, desc ? desc : "", draw, ud });
    return true;
}

static std::string* FindKey(std::vector<std::pair<std::string, std::string>>& vec, const char* key) {
    for (auto& kv : vec) if (_stricmp(kv.first.c_str(), key) == 0) return &kv.second;
    return nullptr;
}

bool PluginHost::GetSettingBool(const char* key, bool def) {
    std::lock_guard<std::mutex> lk(m_mx);
    auto* v = FindKey(m_pluginSettings, key);
    if (!v || _stricmp(v->c_str(), "auto") == 0) return def;
    return (*v == "1" || _stricmp(v->c_str(), "true") == 0);
}

int32_t PluginHost::GetSettingInt(const char* key, int32_t def) {
    std::lock_guard<std::mutex> lk(m_mx);
    auto* v = FindKey(m_pluginSettings, key);
    if (!v || _stricmp(v->c_str(), "auto") == 0) return def;
    return (int32_t)strtol(v->c_str(), nullptr, 0);
}

float PluginHost::GetSettingFloat(const char* key, float def) {
    std::lock_guard<std::mutex> lk(m_mx);
    auto* v = FindKey(m_pluginSettings, key);
    if (!v || _stricmp(v->c_str(), "auto") == 0) return def;
    return (float)strtod(v->c_str(), nullptr);
}

bool PluginHost::GetSettingString(const char* key, char* buf, size_t bufSize, const char* def) {
    if (!buf || bufSize == 0) return false;
    std::lock_guard<std::mutex> lk(m_mx);
    auto* v = FindKey(m_pluginSettings, key);
    const char* src = (v && _stricmp(v->c_str(), "auto") != 0) ? v->c_str() : (def ? def : "");
    strncpy_s(buf, bufSize, src, _TRUNCATE);
    return v != nullptr;
}

void PluginHost::SetSettingBool(const char* key, bool v) { SetSettingString(key, v ? "true" : "false"); }
void PluginHost::SetSettingInt(const char* key, int32_t v) { char b[32]; snprintf(b, sizeof(b), "%d", v); SetSettingString(key, b); }
void PluginHost::SetSettingFloat(const char* key, float v) { char b[64]; snprintf(b, sizeof(b), "%.5g", v); SetSettingString(key, b); }

void PluginHost::SetSettingString(const char* key, const char* v) {
    if (!key) return;
    std::lock_guard<std::mutex> lk(m_mx);
    if (auto* cur = FindKey(m_pluginSettings, key)) *cur = v ? v : "";
    else m_pluginSettings.emplace_back(key, v ? v : "");
}

void PluginHost::ResetSetting(const char* key) {
    if (!key) return;
    std::lock_guard<std::mutex> lk(m_mx);
    m_pluginSettings.erase(
        std::remove_if(m_pluginSettings.begin(), m_pluginSettings.end(),
                       [&](const auto& kv) { return _stricmp(kv.first.c_str(), key) == 0; }),
        m_pluginSettings.end());
}

} // namespace onr_sa

