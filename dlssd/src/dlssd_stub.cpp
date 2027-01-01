// OpenNR dlssd: a custom OptiScaler ray-reconstruction provider (custom/OpenNR/dlssd/OpenNR_dlssd.dll).
// Purpose: RESEARCH PROBE. For an RR session it
//   1) logs which NGX parameters the game passes (resources with format/size, scalars, matrix pointers),
//   2) logs the camera matrices (WorldToViewMatrix, ViewToClipMatrix, ...) and derived camera data per frame to CSV,
//   3) optionally dumps one frame of every G-buffer resource to EXR on D:,
// and keeps the game working by producing the Output: it chains the existing OpenNR FFX provider
// (custom/OpenNR/ffx/OpenNR.dll = our net + FSR), and falls back to a bilinear upscale if that fails.
// No NVIDIA code or weights: only the NGX ABI (function signatures, parameter-name strings) is used.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <deque>
#include <d3dcompiler.h>
#include <string>
#include <vector>

struct ID3D11Resource;
#include "nvsdk_ngx_defs.h"
#include "nvsdk_ngx_params.h"

#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"

// [zt] 2026-12-11: zero-training temporal denoisers (A-SVGF 3x3 / FLR S8K8 SM6.10) live in zt_denoise.inc
#include "exr_write.h"
#include "../../src/legacy_model_names.h"
#include "dlssd_stub_shaders.h" // g_CSDumpF, g_CSDumpU, g_CSDumpI, g_CSBlit

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

// ------------------------------------------------------------------ settings (OpenNR_dlssd.ini next to the dll)
struct StubSettings {
    std::wstring outDir = L"OpenNR_dlssd_out";   // relative to the game folder; override with OutDir in OpenNR_dlssd.ini
    int logFrames = 0;       // camera CSV rows per session
    int probeFrame2 = 120;     // second full parameter report (first one is eval #1)
    int dumpFrame = 0;       // eval index of the G-buffer dump, 0 = off
    int dumpDelay = 8;         // frames to wait before reading the dump back
    int dumpSessions = 1;      // sessions that dump
    int maxSessions = 4;       // sessions that log at all
    int maxDumpMB = 1500;      // cap on dump staging memory
    std::wstring output = L"opennr"; // opennr | bilinear
    std::wstring openNRDll = L"..\\ffx\\OpenNR.dll";
    int ztEnable = 0;          // [zt] fallback when the OpenNR provider does not export the live toggle (OpenNR_ZtGet)
    int denoiser = 1;              // [OpenNR Denoiser] 1 = mode 3 (OpenNR Denoiser) available; 0 = mode 3 falls back to A-SVGF 3x3 (4p) [rrfix: no longer overrides modes 0-2]
    int ztForce = -1;          // [relax 2026-12-13] OpenNR_dlssd.ini ZtModeForce: -1 = dropdown decides; 0-4 forces a mode (4 = ReLAX (no train))
int ztMode = 3;            // [zt] 0 = A-SVGF 3x3 (3p), 1 = A-SVGF 3x3 (4p), 2 = FLR S8K8 (SM6.10, only if supported), 3 = OpenNR Denoiser (SM 6.10 coop-vec or HLSL, default) [rrfix]




};
static StubSettings g_set;
static std::wstring g_dllDir;
static HMODULE g_self = nullptr;

static std::wstring IniStr(const wchar_t* key, const std::wstring& def) {
    wchar_t b[1024] = {};
    GetPrivateProfileStringW(L"Stub", key, def.c_str(), b, 1024, (g_dllDir + L"\\OpenNR_dlssd.ini").c_str());
    return b;
}
static int IniInt(const wchar_t* key, int def) {
    return (int)GetPrivateProfileIntW(L"Stub", key, def, (g_dllDir + L"\\OpenNR_dlssd.ini").c_str());
}
static void LoadSettings() {
    g_set.outDir = IniStr(L"OutDir", g_set.outDir);
    g_set.logFrames = IniInt(L"LogFrames", g_set.logFrames);
    g_set.probeFrame2 = IniInt(L"ProbeFrame2", g_set.probeFrame2);
    g_set.dumpFrame = IniInt(L"DumpFrame", g_set.dumpFrame);
    g_set.dumpDelay = std::max(3, IniInt(L"DumpReadbackDelay", g_set.dumpDelay));
    g_set.dumpSessions = IniInt(L"DumpSessions", g_set.dumpSessions);
    g_set.maxSessions = IniInt(L"MaxSessions", g_set.maxSessions);
    g_set.maxDumpMB = IniInt(L"MaxDumpMB", g_set.maxDumpMB);
    g_set.output = IniStr(L"Output", g_set.output);
    g_set.openNRDll = IniStr(L"OpenNRDll", g_set.openNRDll);
    { static const volatile unsigned char legacyKey[] = { 0x11, 0x1b, 0x1f, 0xe3 }; const std::wstring legacyName = OpenNRLegacyDecodeWide(legacyKey, sizeof legacyKey); const int legacyValue = IniInt(legacyName.c_str(), g_set.denoiser); g_set.denoiser = IniInt(L"DenoiserEnabled", legacyValue); } g_set.ztEnable = IniInt(L"ZtEnable", g_set.ztEnable); g_set.ztMode = IniInt(L"ZtMode", g_set.ztMode); g_set.ztForce = IniInt(L"ZtModeForce", g_set.ztForce);   // [zt]







}

// ------------------------------------------------------------------ logging
static std::mutex g_logMx;
static std::wstring g_runDir; // OutDir\<yyyymmdd_hhmmss>
static bool FileOutputEnabled() {
    return g_set.dumpFrame > 0 || g_set.logFrames > 0;
}
static void Log(const char* fmt, ...) {
    char b[2048]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    if (!FileOutputEnabled() || g_runDir.empty()) return;
    std::lock_guard<std::mutex> l(g_logMx);
    FILE* f = _wfopen((g_runDir + L"\\dlssd.log").c_str(), L"a");
    if (f) { SYSTEMTIME t; GetLocalTime(&t); fprintf(f, "%02d:%02d:%02d.%03d %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, b); fclose(f); }
}
static void EnsureRunDir() {
    if (!FileOutputEnabled() || !g_runDir.empty()) return;
    SYSTEMTIME t; GetLocalTime(&t);
    wchar_t n[64]; swprintf(n, 64, L"%04d%02d%02d_%02d%02d%02d", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    std::error_code ec;
    fs::path p = fs::path(g_set.outDir) / n;
    fs::create_directories(p, ec);
    if (ec) { p = fs::path(g_dllDir) / L"OpenNR_dlssd_out" / n; fs::create_directories(p, ec); }
    g_runDir = p.wstring();
}

// ------------------------------------------------------------------ parameter catalogue
enum Kind { K_RES, K_PTR, K_MAT, K_F, K_I, K_UI, K_ULL, K_D, K_UNK };
struct ParamName { const char* name; Kind kind; };
static const ParamName kParams[] = {
#include "param_table.inc"
};
static const char* KindTag(Kind k) {
    switch (k) { case K_RES: return "res"; case K_PTR: return "ptr"; case K_MAT: return "mat"; case K_F: return "f32";
    case K_I: return "i32"; case K_UI: return "u32"; case K_ULL: return "u64"; case K_D: return "f64"; default: return "?"; }
}
static std::string Printable(const char* n) {
    std::string s;
    for (const char* p = n; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c < 32 || c > 126) { char b[8]; snprintf(b, sizeof b, "\\x%02x", c); s += b; } else s += char(c);
    }
    return s;
}

// SEH-guarded helpers (no C++ objects with destructors inside __try)
// [capfix 2026-12-13] Cyberpunk's crash reporter catches first-chance access violations (even inside __try), so a stale / non-D3D12 pointer
// from the NGX parameter block must never be dereferenced blindly. Checks: object + vtable committed and readable, GetDesc slot inside a
// loaded module image, then QueryInterface(ID3D12Resource).
static bool OnrReadable(const void* a, size_t n) {
    MEMORY_BASIC_INFORMATION mb{};
    if (!a || !VirtualQuery(a, &mb, sizeof mb) || mb.State != MEM_COMMIT || (mb.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return false;
    if (!(mb.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))) return false;
    return (const char*)a + n <= (const char*)mb.BaseAddress + mb.RegionSize;
}
static bool PlausibleRes(const void* p) {
    if (!p || (uintptr_t)p < 0x10000 || ((uintptr_t)p & 7) || !OnrReadable(p, 8)) return false;
    const void* const* vt = *(const void* const* const*)p;
    if (!vt || ((uintptr_t)vt & 7) || !OnrReadable(vt, 11 * sizeof(void*))) return false;
    for (int i : { 0, 2, 10 }) { HMODULE m = nullptr; if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)vt[i], &m) || !m) return false; }
    IUnknown* u = (IUnknown*)p; ID3D12Resource* r = nullptr;
    if (FAILED(u->QueryInterface(__uuidof(ID3D12Resource), (void**)&r)) || !r) return false;
    r->Release(); return true;
}
static bool SafeDesc(ID3D12Resource* r, D3D12_RESOURCE_DESC* out) {
    if (!PlausibleRes(r)) return false;   // [capfix]
    __try { *out = r->GetDesc(); return true; } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}
static bool SafeRead16(const void* p, float* out) {
    __try { memcpy(out, p, 16 * sizeof(float)); return true; } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

static const char* DxgiName(DXGI_FORMAT f) {
    switch (f) {
#define F(x) case DXGI_FORMAT_##x: return #x;
    F(UNKNOWN) F(R32G32B32A32_TYPELESS) F(R32G32B32A32_FLOAT) F(R32G32B32A32_UINT) F(R32G32B32A32_SINT) F(R32G32B32_TYPELESS)
    F(R32G32B32_FLOAT) F(R32G32B32_UINT) F(R32G32B32_SINT) F(R16G16B16A16_TYPELESS) F(R16G16B16A16_FLOAT) F(R16G16B16A16_UNORM)
    F(R16G16B16A16_UINT) F(R16G16B16A16_SNORM) F(R16G16B16A16_SINT) F(R32G32_TYPELESS) F(R32G32_FLOAT) F(R32G32_UINT) F(R32G32_SINT)
    F(R32G8X24_TYPELESS) F(D32_FLOAT_S8X24_UINT) F(R32_FLOAT_X8X24_TYPELESS) F(X32_TYPELESS_G8X24_UINT) F(R10G10B10A2_TYPELESS)
    F(R10G10B10A2_UNORM) F(R10G10B10A2_UINT) F(R11G11B10_FLOAT) F(R8G8B8A8_TYPELESS) F(R8G8B8A8_UNORM) F(R8G8B8A8_UNORM_SRGB)
    F(R8G8B8A8_UINT) F(R8G8B8A8_SNORM) F(R8G8B8A8_SINT) F(R16G16_TYPELESS) F(R16G16_FLOAT) F(R16G16_UNORM) F(R16G16_UINT)
    F(R16G16_SNORM) F(R16G16_SINT) F(R32_TYPELESS) F(D32_FLOAT) F(R32_FLOAT) F(R32_UINT) F(R32_SINT) F(R24G8_TYPELESS)
    F(D24_UNORM_S8_UINT) F(R24_UNORM_X8_TYPELESS) F(X24_TYPELESS_G8_UINT) F(R8G8_TYPELESS) F(R8G8_UNORM) F(R8G8_UINT)
    F(R8G8_SNORM) F(R8G8_SINT) F(R16_TYPELESS) F(R16_FLOAT) F(D16_UNORM) F(R16_UNORM) F(R16_UINT) F(R16_SNORM) F(R16_SINT)
    F(R8_TYPELESS) F(R8_UNORM) F(R8_UINT) F(R8_SNORM) F(R8_SINT) F(A8_UNORM) F(R9G9B9E5_SHAREDEXP) F(B8G8R8A8_UNORM)
    F(B8G8R8X8_UNORM) F(B8G8R8A8_TYPELESS) F(B8G8R8A8_UNORM_SRGB) F(B8G8R8X8_TYPELESS) F(B8G8R8X8_UNORM_SRGB)
#undef F
    default: return "other";
    }
}

// SRV format for reading a resource (typeless -> most common typed view), 0 = float, 1 = uint, 2 = sint; channels
struct ReadFmt { DXGI_FORMAT srv = DXGI_FORMAT_UNKNOWN; int type = 0; int ch = 0; const char* note = ""; };
static ReadFmt ReadFormat(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return { DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 4, "typeless->FLOAT" };
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return { f, 0, 4 };
    case DXGI_FORMAT_R32G32B32A32_UINT: return { f, 1, 4 };
    case DXGI_FORMAT_R32G32B32A32_SINT: return { f, 2, 4 };
    case DXGI_FORMAT_R32G32B32_TYPELESS: return { DXGI_FORMAT_R32G32B32_FLOAT, 0, 3, "typeless->FLOAT" };
    case DXGI_FORMAT_R32G32B32_FLOAT: return { f, 0, 3 };
    case DXGI_FORMAT_R32G32B32_UINT: return { f, 1, 3 };
    case DXGI_FORMAT_R32G32B32_SINT: return { f, 2, 3 };
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return { DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 4, "typeless->FLOAT" };
    case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_SNORM: return { f, 0, 4 };
    case DXGI_FORMAT_R16G16B16A16_UINT: return { f, 1, 4 };
    case DXGI_FORMAT_R16G16B16A16_SINT: return { f, 2, 4 };
    case DXGI_FORMAT_R32G32_TYPELESS: return { DXGI_FORMAT_R32G32_FLOAT, 0, 2, "typeless->FLOAT" };
    case DXGI_FORMAT_R32G32_FLOAT: return { f, 0, 2 };
    case DXGI_FORMAT_R32G32_UINT: return { f, 1, 2 };
    case DXGI_FORMAT_R32G32_SINT: return { f, 2, 2 };
    case DXGI_FORMAT_R32G8X24_TYPELESS: return { DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0, 1, "depth plane only" };
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return { DXGI_FORMAT_R10G10B10A2_UNORM, 0, 4, "typeless->UNORM" };
    case DXGI_FORMAT_R10G10B10A2_UNORM: return { f, 0, 4 };
    case DXGI_FORMAT_R10G10B10A2_UINT: return { f, 1, 4 };
    case DXGI_FORMAT_R11G11B10_FLOAT: return { f, 0, 3 };
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return { f, 0, 3 };
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return { DXGI_FORMAT_R8G8B8A8_UNORM, 0, 4, "typeless->UNORM" };
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_SNORM: return { f, 0, 4 };
    case DXGI_FORMAT_R8G8B8A8_UINT: return { f, 1, 4 };
    case DXGI_FORMAT_R8G8B8A8_SINT: return { f, 2, 4 };
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return { DXGI_FORMAT_B8G8R8A8_UNORM, 0, 4, "typeless->UNORM" };
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return { f, 0, 4 };
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: return { DXGI_FORMAT_B8G8R8X8_UNORM, 0, 3, "typeless->UNORM" };
    case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return { f, 0, 3 };
    case DXGI_FORMAT_R16G16_TYPELESS: return { DXGI_FORMAT_R16G16_FLOAT, 0, 2, "typeless->FLOAT" };
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UNORM: case DXGI_FORMAT_R16G16_SNORM: return { f, 0, 2 };
    case DXGI_FORMAT_R16G16_UINT: return { f, 1, 2 };
    case DXGI_FORMAT_R16G16_SINT: return { f, 2, 2 };
    case DXGI_FORMAT_R32_TYPELESS: return { DXGI_FORMAT_R32_FLOAT, 0, 1, "typeless->FLOAT" };
    case DXGI_FORMAT_R32_FLOAT: return { f, 0, 1 };
    case DXGI_FORMAT_R32_UINT: return { f, 1, 1 };
    case DXGI_FORMAT_R32_SINT: return { f, 2, 1 };
    case DXGI_FORMAT_R24G8_TYPELESS: return { DXGI_FORMAT_R24_UNORM_X8_TYPELESS, 0, 1, "depth plane only" };
    case DXGI_FORMAT_R8G8_TYPELESS: return { DXGI_FORMAT_R8G8_UNORM, 0, 2, "typeless->UNORM" };
    case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_SNORM: return { f, 0, 2 };
    case DXGI_FORMAT_R8G8_UINT: return { f, 1, 2 };
    case DXGI_FORMAT_R8G8_SINT: return { f, 2, 2 };
    case DXGI_FORMAT_R16_TYPELESS: return { DXGI_FORMAT_R16_FLOAT, 0, 1, "typeless->FLOAT (could be UNORM)" };
    case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R16_SNORM: return { f, 0, 1 };
    case DXGI_FORMAT_R16_UINT: return { f, 1, 1 };
    case DXGI_FORMAT_R16_SINT: return { f, 2, 1 };
    case DXGI_FORMAT_R8_TYPELESS: return { DXGI_FORMAT_R8_UNORM, 0, 1, "typeless->UNORM" };
    case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_SNORM: case DXGI_FORMAT_A8_UNORM: return { f, 0, 1 };
    case DXGI_FORMAT_R8_UINT: return { f, 1, 1 };
    case DXGI_FORMAT_R8_SINT: return { f, 2, 1 };
    default: return {}; // D32_FLOAT, D24S8, D16 etc. created with a depth format cannot be read through an SRV
    }
}

// ------------------------------------------------------------------ FFX chain into custom/OpenNR/ffx/OpenNR.dll
struct OpenNRFfx {
    HMODULE dll = nullptr;
    PfnFfxCreateContext create = nullptr; PfnFfxDestroyContext destroy = nullptr; PfnFfxDispatch dispatch = nullptr;
    int (*ztGet)(int*) = nullptr; void (*ztPublish)(int, int, float, const char*) = nullptr; // [zt] optional exports of the provider (denoiser toggle/mode/status in its tab)
    void (*ztInputs)(uint32_t) = nullptr; // [led 2026-12-13] optional export: RR input bitmask for the OpenNR Inputs LED panel
    bool tried = false;
    bool Load() {
        if (dll) return true;
        if (tried) return false;
        tried = true;
        fs::path p = g_set.openNRDll;
        if (p.is_relative()) p = fs::path(g_dllDir) / p;
        std::error_code ec;
        p = fs::weakly_canonical(p, ec);
        HMODULE m = GetModuleHandleW(p.c_str()); // already loaded by OptiScaler as the ffx provider (menu settings live)
        bool loadedHere = false;
        if (!m) { m = LoadLibraryExW(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); loadedHere = m != nullptr; }
        if (!m) { Log("OpenNR ffx dll %ls not loaded (err %lu)", p.c_str(), GetLastError()); return false; }
        create = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext");
        destroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
        dispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");
        if (!create || !destroy || !dispatch) { Log("OpenNR ffx dll %ls lacks ffx exports", p.c_str()); if (loadedHere) FreeLibrary(m); return false; }
        ztGet = (int (*)(int*))GetProcAddress(m, "OpenNR_ZtGet");
        ztPublish = (void (*)(int, int, float, const char*))GetProcAddress(m, "OpenNR_ZtPublish");
        Log("OpenNR provider denoiser hooks: %s", ztGet && ztPublish ? "present (toggle + mode in the OpenNR tab)" : "absent (ini ZtEnable/ZtMode only)");
        ztInputs = (void (*)(uint32_t))GetProcAddress(m, "OpenNR_ZtInputs");
        Log("OpenNR provider RR input LED hook (OpenNR_ZtInputs): %s", ztInputs ? "present" : "absent");
        dll = m;
        Log("OpenNR ffx chain: %ls (%s)", p.c_str(), loadedHere ? "loaded by the RR provider, env/default settings" : "already loaded by OptiScaler, menu settings");
        return true;
    }
} g_onr;

static uint32_t ResolveTypeless(uint32_t f) {
    switch (f) {
    case FFX_API_SURFACE_FORMAT_R10G10B10A2_TYPELESS: return FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM;
    case FFX_API_SURFACE_FORMAT_R32G32B32A32_TYPELESS: return FFX_API_SURFACE_FORMAT_R32G32B32A32_FLOAT;
    case FFX_API_SURFACE_FORMAT_R16G16B16A16_TYPELESS: return FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
    case FFX_API_SURFACE_FORMAT_R32G32_TYPELESS: return FFX_API_SURFACE_FORMAT_R32G32_FLOAT;
    case FFX_API_SURFACE_FORMAT_R8G8B8A8_TYPELESS: return FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    case FFX_API_SURFACE_FORMAT_B8G8R8A8_TYPELESS: return FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM;
    case FFX_API_SURFACE_FORMAT_R16G16_TYPELESS: return FFX_API_SURFACE_FORMAT_R16G16_FLOAT;
    case FFX_API_SURFACE_FORMAT_R16_TYPELESS: return FFX_API_SURFACE_FORMAT_R16_FLOAT;
    case FFX_API_SURFACE_FORMAT_R8_TYPELESS: return FFX_API_SURFACE_FORMAT_R8_UNORM;
    case FFX_API_SURFACE_FORMAT_R8G8_TYPELESS: return FFX_API_SURFACE_FORMAT_R8G8_UNORM;
    case FFX_API_SURFACE_FORMAT_R32_TYPELESS: return FFX_API_SURFACE_FORMAT_R32_FLOAT;
    default: return f;
    }
}

// ------------------------------------------------------------------ feature (one RR session)
struct PendingDump {
    std::string name; uint32_t w = 0, h = 0; int ch = 0; DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN; std::string note;
    ComPtr<ID3D12Resource> gpu, readback;
};

struct Feature {
    // NGX handle token. NVIDIA/DLSS 310.7.0+ declares NVSDK_NGX_Handle as an opaque struct, so the token is
    // our own id storage and the caller only ever receives its address (looked up by pointer, never by contents).
    unsigned int handleId = 0;
    int session = 0;
    bool logging = false, dumping = false;
    uint32_t createFlags = 0, maxRendW = 0, maxRendH = 0, outW = 0, outH = 0;
    uint64_t evals = 0;
    struct ZtDen* zt = nullptr; bool ztFailed = false, ztLoggedFirst = false, ztLoggedRelax = false;   // [zt] [relax]
    std::wstring dir;
    FILE* csv = nullptr;
    // output
    ffxContext ffx = nullptr; bool ffxOk = false, ffxFailed = false;
    // gpu
    bool gpuOk = false, gpuFailed = false;
    ComPtr<ID3D12RootSignature> rs;
    ComPtr<ID3D12PipelineState> psoDump[3], psoBlit;
    ComPtr<ID3D12DescriptorHeap> heap; UINT descSize = 0, heapNext = 0;
    std::vector<PendingDump> dumps; uint64_t dumpReadAt = 0;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), tPrev = t0;
};

static ComPtr<ID3D12Device> g_device;
static std::mutex g_featMx;
static std::map<const NVSDK_NGX_Handle*, Feature*> g_feats;
static unsigned int g_nextId = 0x4F4E0000; // "ON"
static std::atomic<int> g_sessions{ 0 };
// Released features are parked, not freed: their heap/PSOs/buffers may still be referenced by command lists in flight.
static std::vector<Feature*> g_parked;

static bool InitGpu(Feature* f) {
    if (f->gpuOk) return true;
    if (f->gpuFailed || !g_device) return false;
    f->gpuFailed = true;
    D3D12_DESCRIPTOR_RANGE r[2] = {};
    r[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; r[0].NumDescriptors = 1; r[0].BaseShaderRegister = 0; r[0].OffsetInDescriptorsFromTableStart = 0;
    r[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; r[1].NumDescriptors = 1; r[1].BaseShaderRegister = 0; r[1].OffsetInDescriptorsFromTableStart = 0;
    D3D12_ROOT_PARAMETER p[3] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 8; p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = { 1, &r[0] }; p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable = { 1, &r[1] }; p[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_STATIC_SAMPLER_DESC s = {};
    s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR; s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.MaxLOD = D3D12_FLOAT32_MAX; s.ShaderRegister = 0; s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = { 3, p, 1, &s, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) { Log("root sig: %s", err ? (char*)err->GetBufferPointer() : "?"); return false; }
    if (FAILED(g_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&f->rs)))) { Log("CreateRootSignature failed"); return false; }
    auto pso = [&](const BYTE* bc, size_t n, ComPtr<ID3D12PipelineState>& o) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = f->rs.Get(); pd.CS = { bc, n };
        HRESULT hr = g_device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&o));
        if (FAILED(hr)) Log("CreateComputePipelineState hr=0x%08lx", (unsigned long)hr);
        return SUCCEEDED(hr);
    };
    if (!pso(g_CSDumpF, sizeof g_CSDumpF, f->psoDump[0]) || !pso(g_CSDumpU, sizeof g_CSDumpU, f->psoDump[1]) ||
        !pso(g_CSDumpI, sizeof g_CSDumpI, f->psoDump[2]) || !pso(g_CSBlit, sizeof g_CSBlit, f->psoBlit)) return false;
    D3D12_DESCRIPTOR_HEAP_DESC hd = { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1024, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    if (FAILED(g_device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&f->heap)))) { Log("CreateDescriptorHeap failed"); return false; }
    f->descSize = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    f->gpuFailed = false; f->gpuOk = true;
    return true;
}
// two consecutive descriptors (SRV, UAV); returns index of the first
static UINT AllocPair(Feature* f) { UINT i = f->heapNext; f->heapNext = (f->heapNext + 2) % 1024; return i; }
static D3D12_CPU_DESCRIPTOR_HANDLE Cpu(Feature* f, UINT i) { auto h = f->heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * f->descSize; return h; }
static D3D12_GPU_DESCRIPTOR_HANDLE Gpu(Feature* f, UINT i) { auto h = f->heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * f->descSize; return h; }
static void Trans(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER br{}; br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    br.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b }; cl->ResourceBarrier(1, &br);
}

// ------------------------------------------------------------------ helpers reading params
template <typename T> static bool GetP(const NVSDK_NGX_Parameter* p, const char* n, T* v) { return p->Get(n, v) == NVSDK_NGX_Result_Success; }
static ID3D12Resource* GetRes(const NVSDK_NGX_Parameter* p, const char* n) {
    ID3D12Resource* r = nullptr;
    if (p->Get(n, &r) != NVSDK_NGX_Result_Success || !r) { void* v = nullptr; p->Get(n, &v); r = (ID3D12Resource*)v; }
    return PlausibleRes(r) ? r : nullptr;   // [capfix] stale / non-D3D12 pointers in the parameter block -> treated as absent
}
static float GetF(const NVSDK_NGX_Parameter* p, const char* n, float def) { float v = def; return GetP(p, n, &v) ? v : def; }
static unsigned GetU(const NVSDK_NGX_Parameter* p, const char* n, unsigned def) { unsigned v = def; return GetP(p, n, &v) ? v : def; }

// ------------------------------------------------------------------ full parameter report
static void ProbeReport(Feature* f, const NVSDK_NGX_Parameter* P, const char* when) {
    wchar_t fn[128]; swprintf(fn, 128, L"\\params_%hs.txt", when);
    FILE* o = _wfopen((f->dir + fn).c_str(), L"w");
    if (!o) return;
    fprintf(o, "# OpenNR dlssd, session %d, %s, eval %llu\n# kind: catalogue type (res/mat/ptr/f32/u32/i32/?); 'present' = Get(void**) succeeded\n",
            f->session, when, (unsigned long long)f->evals);
    int present = 0, nonNullRes = 0;
    for (auto& e : kParams) {
        void* vp = nullptr;
        if (P->Get(e.name, &vp) != NVSDK_NGX_Result_Success) continue;
        present++;
        unsigned long long u64 = 0; float f32 = 0; int i32 = 0; unsigned u32 = 0; double f64 = 0;
        P->Get(e.name, &u64); P->Get(e.name, &f32); P->Get(e.name, &i32); P->Get(e.name, &u32); P->Get(e.name, &f64);
        std::string nm = Printable(e.name);
        if (e.kind == K_RES) {
            ID3D12Resource* r = GetRes(P, e.name);
            D3D12_RESOURCE_DESC d{};
            if (!r) { fprintf(o, "%-52s res  NULL\n", nm.c_str()); continue; }
            if (!SafeDesc(r, &d)) { fprintf(o, "%-52s res  %p  (GetDesc faulted: not a D3D12 resource?)\n", nm.c_str(), (void*)r); continue; }
            nonNullRes++;
            auto rf = ReadFormat(d.Format);
            fprintf(o, "%-52s res  %p  %llux%u  %s(%d)  dim=%d mips=%u arr=%u msaa=%u flags=0x%x  %s%s\n", nm.c_str(), (void*)r,
                    (unsigned long long)d.Width, d.Height, DxgiName(d.Format), (int)d.Format, (int)d.Dimension, d.MipLevels,
                    d.DepthOrArraySize, d.SampleDesc.Count, (unsigned)d.Flags,
                    rf.srv == DXGI_FORMAT_UNKNOWN ? "NOT-DUMPABLE" : "dumpable", rf.note[0] ? (std::string(" (") + rf.note + ")").c_str() : "");
        } else if (e.kind == K_MAT) {
            float m[16];
            if (!vp) { fprintf(o, "%-52s mat  NULL\n", nm.c_str()); continue; }
            if (!SafeRead16(vp, m)) { fprintf(o, "%-52s mat  %p  (unreadable)\n", nm.c_str(), vp); continue; }
            fprintf(o, "%-52s mat  %p  [%g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g]\n", nm.c_str(), vp,
                    m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]);
        } else {
            // scalars: show every interpretation, the stored type is not visible through the interface
            fprintf(o, "%-52s %-4s ptr=%p u64=%llu f32=%g i32=%d u32=%u f64=%g\n", nm.c_str(), KindTag(e.kind), vp, u64, f32, i32, u32, f64);
        }
    }
    fprintf(o, "# %d catalogue names present, %d non-null resources\n", present, nonNullRes);
    fclose(o);
    Log("session %d: parameter report '%s' (%d present, %d resources)", f->session, when, present, nonNullRes);
}

// ------------------------------------------------------------------ camera CSV
static void Inverse4(const float* m, float* inv) { // general 4x4 inverse (row-major array)
    float a[16]; memcpy(a, m, sizeof a);
    float r[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
    for (int c = 0; c < 4; c++) {
        int piv = c; for (int i = c + 1; i < 4; i++) if (fabsf(a[i * 4 + c]) > fabsf(a[piv * 4 + c])) piv = i;
        if (fabsf(a[piv * 4 + c]) < 1e-12f) { memset(inv, 0, 64); return; }
        for (int j = 0; j < 4; j++) { std::swap(a[c * 4 + j], a[piv * 4 + j]); std::swap(r[c * 4 + j], r[piv * 4 + j]); }
        float d = a[c * 4 + c];
        for (int j = 0; j < 4; j++) { a[c * 4 + j] /= d; r[c * 4 + j] /= d; }
        for (int i = 0; i < 4; i++) if (i != c) { float k = a[i * 4 + c]; for (int j = 0; j < 4; j++) { a[i * 4 + j] -= k * a[c * 4 + j]; r[i * 4 + j] -= k * r[c * 4 + j]; } }
    }
    memcpy(inv, r, sizeof r);
}

static void CsvHeader(FILE* o) {
    fprintf(o, "session,eval,t_ms,dt_ms,rendW,rendH,outW,outH,jitX,jitY,mvScaleX,mvScaleY,reset,preExposure,exposureScale,frameTimeDeltaMs,"
               "hasW2V,hasV2C,hasInvVP,hasClipToPrev");
    for (int i = 0; i < 16; i++) fprintf(o, ",w2v%d", i);
    for (int i = 0; i < 16; i++) fprintf(o, ",v2c%d", i);
    for (int i = 0; i < 16; i++) fprintf(o, ",invvp%d", i);
    for (int i = 0; i < 16; i++) fprintf(o, ",c2p%d", i);
    fprintf(o, ",camPosRowVec_x,camPosRowVec_y,camPosRowVec_z,camPosColVec_x,camPosColVec_y,camPosColVec_z,"
               "axis0_x,axis0_y,axis0_z,axis1_x,axis1_y,axis1_z,axis2_x,axis2_y,axis2_z,vfov_deg,aspect,near_est,far_est,"
               "fsrNear,fsrFar,fsrVFov\n");
}

static void CsvRow(Feature* f, const NVSDK_NGX_Parameter* P, uint32_t rw, uint32_t rh, double tms, double dtms) {
    float w2v[16] = {}, v2c[16] = {}, ivp[16] = {}, c2p[16] = {};
    auto mat = [&](const char* n, float* m) { void* v = nullptr; return GetP(P, n, &v) && v && SafeRead16(v, m); };
    bool hW = mat("WorldToViewMatrix", w2v), hP = mat("ViewToClipMatrix", v2c), hI = mat("InvViewProjectionMatrix", ivp), hC = mat("ClipToPrevClipMatrix", c2p);
    fprintf(f->csv, "%d,%llu,%.3f,%.3f,%u,%u,%u,%u,%.6f,%.6f,%.6f,%.6f,%u,%.6f,%.6f,%.4f,%d,%d,%d,%d", f->session, (unsigned long long)f->evals, tms, dtms,
            rw, rh, f->outW, f->outH, GetF(P, "Jitter.Offset.X", 0), GetF(P, "Jitter.Offset.Y", 0), GetF(P, "MV.Scale.X", 1), GetF(P, "MV.Scale.Y", 1),
            GetU(P, "Reset", 0), GetF(P, "DLSS.Pre.Exposure", 0), GetF(P, "DLSS.Exposure.Scale", 0), GetF(P, "FrameTimeDeltaInMsec", 0), hW, hP, hI, hC);
    for (float v : w2v) fprintf(f->csv, ",%.9g", v);
    for (float v : v2c) fprintf(f->csv, ",%.9g", v);
    for (float v : ivp) fprintf(f->csv, ",%.9g", v);
    for (float v : c2p) fprintf(f->csv, ",%.9g", v);
    // Camera from the inverse of WorldToView. Row-vector convention (v' = v*M): position = inv row 3, axes = inv rows 0..2.
    // Column-vector convention (v' = M*v): position = inv column 3. Both are written; the analysis picks the one that moves.
    float inv[16] = {}; if (hW) Inverse4(w2v, inv);
    float vfov = 0, aspect = 0, nearE = 0, farE = 0;
    if (hP && fabsf(v2c[5]) > 1e-6f) {
        vfov = 2.0f * atanf(1.0f / fabsf(v2c[5])) * 57.2957795f;
        aspect = fabsf(v2c[0]) > 1e-6f ? fabsf(v2c[5] / v2c[0]) : 0;
        // The +-1 entry is the w <- z term; B is the other off-diagonal z entry (row-vec [3][2] or col-vec [2][3]).
        float A = v2c[10], B = fabsf(fabsf(v2c[11]) - 1.0f) < 1e-3f ? v2c[14] : (fabsf(fabsf(v2c[14]) - 1.0f) < 1e-3f ? v2c[11] : v2c[14]);
        if (fabsf(A) > 1e-9f) nearE = fabsf(B / A);
        if (fabsf(1.0f - A) > 1e-9f) farE = fabsf(B / (1.0f - A));
        if (nearE > farE && farE > 0) std::swap(nearE, farE); // reversed Z
    }
    fprintf(f->csv, ",%.6f,%.6f,%.6f,%.6f,%.6f,%.6f", inv[12], inv[13], inv[14], inv[3], inv[7], inv[11]);
    for (int i = 0; i < 9; i++) fprintf(f->csv, ",%.6f", inv[(i / 3) * 4 + (i % 3)]);
    fprintf(f->csv, ",%.4f,%.5f,%.6g,%.6g,%.6g,%.6g,%.6g\n", vfov, aspect, nearE, farE,
            GetF(P, "FSR.cameraNear", 0), GetF(P, "FSR.cameraFar", 0), GetF(P, "FSR.cameraFovAngleVertical", 0));
    if ((f->evals % 30) == 0) fflush(f->csv);
}

// ------------------------------------------------------------------ dump (record on the game's command list, read back later)
static void RecordDumps(Feature* f, ID3D12GraphicsCommandList* cl, const NVSDK_NGX_Parameter* P) {
    if (!InitGpu(f)) { Log("dump skipped: GPU init failed"); return; }
    uint64_t total = 0;
    std::map<ID3D12Resource*, std::string> seen;
    ID3D12DescriptorHeap* hs[] = { f->heap.Get() };
    cl->SetDescriptorHeaps(1, hs);
    cl->SetComputeRootSignature(f->rs.Get());
    FILE* idx = _wfopen((f->dir + L"\\dump_index.csv").c_str(), L"w");
    if (idx) fprintf(idx, "name,file,width,height,format,format_id,srv_format,channels,note\n");
    for (auto& e : kParams) {
        if (e.kind != K_RES) continue;
        if (!strcmp(e.name, "Output")) continue; // written by us
        ID3D12Resource* r = GetRes(P, e.name);
        if (!r) continue;
        D3D12_RESOURCE_DESC d{};
        if (!SafeDesc(r, &d)) continue;
        if (seen.count(r)) { if (idx) fprintf(idx, "%s,(same as %s),,,,,,,\n", e.name, seen[r].c_str()); continue; }
        seen[r] = e.name;
        auto rf = ReadFormat(d.Format);
        if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 || d.DepthOrArraySize != 1 || rf.srv == DXGI_FORMAT_UNKNOWN) {
            Log("dump: %s not dumpable (dim %d, msaa %u, arr %u, %s)", e.name, (int)d.Dimension, d.SampleDesc.Count, d.DepthOrArraySize, DxgiName(d.Format));
            if (idx) fprintf(idx, "%s,,%llu,%u,%s,%d,,0,not dumpable\n", e.name, (unsigned long long)d.Width, d.Height, DxgiName(d.Format), (int)d.Format);
            continue;
        }
        uint64_t bytes = d.Width * d.Height * 16ull;
        if ((total + bytes) / (1024 * 1024) > (uint64_t)g_set.maxDumpMB) { Log("dump: %s skipped, MaxDumpMB reached", e.name); continue; }
        PendingDump pd; pd.name = e.name; pd.w = (uint32_t)d.Width; pd.h = d.Height; pd.ch = rf.ch; pd.fmt = d.Format; pd.note = rf.note;
        D3D12_HEAP_PROPERTIES hpD{ D3D12_HEAP_TYPE_DEFAULT }, hpR{ D3D12_HEAP_TYPE_READBACK };
        D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = bytes; bd.Height = 1; bd.DepthOrArraySize = 1;
        bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        auto bdU = bd; bdU.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(g_device->CreateCommittedResource(&hpD, D3D12_HEAP_FLAG_NONE, &bdU, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&pd.gpu))) ||
            FAILED(g_device->CreateCommittedResource(&hpR, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&pd.readback)))) {
            Log("dump: %s buffer alloc failed (%llu bytes)", e.name, (unsigned long long)bytes); continue;
        }
        total += bytes;
        UINT i = AllocPair(f);
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = rf.srv; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        g_device->CreateShaderResourceView(r, &sd, Cpu(f, i));
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = DXGI_FORMAT_UNKNOWN; ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        ud.Buffer.NumElements = UINT(d.Width * d.Height); ud.Buffer.StructureByteStride = 16;
        g_device->CreateUnorderedAccessView(pd.gpu.Get(), nullptr, &ud, Cpu(f, i + 1));
        Trans(cl, pd.gpu.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        uint32_t c[8] = { pd.w, pd.h, 0, 0, 0, 0, 0, 0 };
        cl->SetPipelineState(f->psoDump[rf.type].Get());
        cl->SetComputeRoot32BitConstants(0, 8, c, 0);
        cl->SetComputeRootDescriptorTable(1, Gpu(f, i));
        cl->SetComputeRootDescriptorTable(2, Gpu(f, i + 1));
        cl->Dispatch((pd.w + 7) / 8, (pd.h + 7) / 8, 1);
        Trans(cl, pd.gpu.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cl->CopyBufferRegion(pd.readback.Get(), 0, pd.gpu.Get(), 0, bytes);
        std::string file = pd.name; for (auto& ch : file) if (ch == '.' || ch == ' ') ch = '_';
        if (idx) fprintf(idx, "%s,%s.exr,%u,%u,%s,%d,%s,%d,%s\n", e.name, file.c_str(), pd.w, pd.h, DxgiName(d.Format), (int)d.Format, DxgiName(rf.srv), rf.ch, rf.note);
        f->dumps.push_back(std::move(pd));
    }
    if (idx) fclose(idx);
    f->dumpReadAt = f->evals + g_set.dumpDelay;
    Log("session %d: recorded %zu G-buffer dumps (%.1f MB staging), readback at eval %llu", f->session, f->dumps.size(), total / 1048576.0, (unsigned long long)f->dumpReadAt);
}

static void ReadDumps(Feature* f) {
    fs::create_directories(fs::path(f->dir) / L"dump");
    for (auto& d : f->dumps) {
        void* p = nullptr; D3D12_RANGE rr{ 0, SIZE_T(d.w) * d.h * 16 };
        if (FAILED(d.readback->Map(0, &rr, &p)) || !p) { Log("dump %s: Map failed", d.name.c_str()); continue; }
        std::string file = d.name; for (auto& ch : file) if (ch == '.' || ch == ' ') ch = '_';
        std::wstring path = f->dir + L"\\dump\\" + std::wstring(file.begin(), file.end()) + L".exr";
        // quick stats so the log alone tells whether the content is plausible
        const float* px = (const float*)p; double mn[4] = { 1e30, 1e30, 1e30, 1e30 }, mx[4] = { -1e30, -1e30, -1e30, -1e30 }, sum[4] = {};
        size_t n = size_t(d.w) * d.h, nan = 0;
        for (size_t i = 0; i < n; i += 7) for (int c = 0; c < 4; c++) { float v = px[i * 4 + c]; if (v != v) { nan++; continue; } mn[c] = std::min(mn[c], (double)v); mx[c] = std::max(mx[c], (double)v); sum[c] += v; }
        bool ok = exrw::WriteFloat4(path.c_str(), px, (int)d.w, (int)d.h, d.ch);
        D3D12_RANGE none{ 0, 0 }; d.readback->Unmap(0, &none);
        double k = 1.0 / double((n + 6) / 7);
        Log("dump %-40s %ux%u %s ch=%d -> %s | min %.4g %.4g %.4g %.4g | max %.4g %.4g %.4g %.4g | mean %.4g %.4g %.4g %.4g | nan %zu",
            d.name.c_str(), d.w, d.h, DxgiName(d.fmt), d.ch, ok ? "ok" : "WRITE FAILED", mn[0], mn[1], mn[2], mn[3], mx[0], mx[1], mx[2], mx[3],
            sum[0] * k, sum[1] * k, sum[2] * k, sum[3] * k, nan);
    }
    f->dumps.clear(); // releases GPU + readback memory
}

// ------------------------------------------------------------------ output
static bool OutputViaOpenNR(Feature* f, ID3D12GraphicsCommandList* cl, const NVSDK_NGX_Parameter* P, ID3D12Resource* color,
                            ID3D12Resource* depth, ID3D12Resource* mv, ID3D12Resource* out, uint32_t rw, uint32_t rh, double dtms) {
    if (f->ffxFailed || !g_onr.Load()) return false;
    if (!f->ffx) {
        ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = g_device.Get();
        ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
        const uint32_t fl = f->createFlags;
        if (fl & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) cd.flags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
        if (fl & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) cd.flags |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
        if (fl & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) cd.flags |= FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
        if (fl & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) cd.flags |= FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
        if (!(fl & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes)) cd.flags |= FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS;
        cd.maxRenderSize = { std::max(f->maxRendW, rw), std::max(f->maxRendH, rh) };
        cd.maxUpscaleSize = { f->outW, f->outH };
        auto r = g_onr.create(&f->ffx, &cd.header, nullptr);
        if (r != FFX_API_RETURN_OK || !f->ffx) { Log("OpenNR ffxCreateContext failed (%u) -> bilinear", (unsigned)r); f->ffx = nullptr; f->ffxFailed = true; return false; }
        f->ffxOk = true;
        Log("session %d: OpenNR ffx context created, flags 0x%x, max render %ux%u -> %ux%u", f->session, cd.flags, cd.maxRenderSize.width, cd.maxRenderSize.height, f->outW, f->outH);
    }
    ffxDispatchDescUpscale u{}; u.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    u.commandList = cl;
    u.color = ffxApiGetResourceDX12(color, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    u.depth = ffxApiGetResourceDX12(depth, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    u.motionVectors = ffxApiGetResourceDX12(mv, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    if (auto e = GetRes(P, "ExposureTexture")) u.exposure = ffxApiGetResourceDX12(e, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    if (auto rm = GetRes(P, "DLSS.Input.Bias.Current.Color.Mask")) u.reactive = ffxApiGetResourceDX12(rm, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    u.output = ffxApiGetResourceDX12(out, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    for (FfxApiResource* res : { &u.color, &u.depth, &u.motionVectors, &u.exposure, &u.reactive, &u.output })
        res->description.format = ResolveTypeless(res->description.format);
    u.jitterOffset.x = GetF(P, "Jitter.Offset.X", 0); u.jitterOffset.y = GetF(P, "Jitter.Offset.Y", 0);
    u.motionVectorScale.x = GetF(P, "MV.Scale.X", 1); u.motionVectorScale.y = GetF(P, "MV.Scale.Y", 1);
    u.renderSize = { rw, rh };
    u.upscaleSize = { f->outW, f->outH };
    u.enableSharpening = false; u.sharpness = 0;
    float ftd = GetF(P, "FrameTimeDeltaInMsec", 0); u.frameTimeDelta = ftd >= 1.0f ? ftd : (float)dtms;
    u.preExposure = GetF(P, "DLSS.Pre.Exposure", 1.0f); if (u.preExposure <= 0) u.preExposure = 1.0f;
    u.reset = GetU(P, "Reset", 0) == 1;
    const bool inv = (f->createFlags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0;
    u.cameraNear = inv ? 100000.0f : 0.1f; u.cameraFar = inv ? 0.1f : 100000.0f; // OptiScaler defaults (FsrCameraNear/Far)
    u.cameraFovAngleVertical = 1.0471976f; // 60 deg, OptiScaler default
    u.viewSpaceToMetersFactor = 0.0f;
    auto r = g_onr.dispatch(&f->ffx, &u.header);
    if (r != FFX_API_RETURN_OK) { Log("OpenNR ffxDispatch failed (%u) on eval %llu -> bilinear from now", (unsigned)r, (unsigned long long)f->evals); f->ffxFailed = true; return false; }
    return true;
}

static bool OutputBilinear(Feature* f, ID3D12GraphicsCommandList* cl, ID3D12Resource* color, ID3D12Resource* out, uint32_t rw, uint32_t rh) {
    if (!InitGpu(f)) return false;
    D3D12_RESOURCE_DESC cd{}, od{};
    if (!SafeDesc(color, &cd) || !SafeDesc(out, &od)) return false;
    auto rc = ReadFormat(cd.Format), ro = ReadFormat(od.Format);
    if (rc.srv == DXGI_FORMAT_UNKNOWN || rc.type != 0 || ro.srv == DXGI_FORMAT_UNKNOWN || ro.type != 0) { Log("bilinear: unsupported formats %s -> %s", DxgiName(cd.Format), DxgiName(od.Format)); return false; }
    UINT i = AllocPair(f);
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = rc.srv; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
    g_device->CreateShaderResourceView(color, &sd, Cpu(f, i));
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = ro.srv == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ? DXGI_FORMAT_R8G8B8A8_UNORM : ro.srv;
    if (ud.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) ud.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    g_device->CreateUnorderedAccessView(out, nullptr, &ud, Cpu(f, i + 1));
    ID3D12DescriptorHeap* hs[] = { f->heap.Get() };
    cl->SetDescriptorHeaps(1, hs);
    cl->SetComputeRootSignature(f->rs.Get());
    cl->SetPipelineState(f->psoBlit.Get());
    float itw = 1.0f / float(cd.Width), ith = 1.0f / float(cd.Height);
    uint32_t c[8] = { rw, rh, f->outW, f->outH, 0, 0, 0, 0 }; memcpy(&c[4], &itw, 4); memcpy(&c[5], &ith, 4);
    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
    cl->SetComputeRootDescriptorTable(1, Gpu(f, i));
    cl->SetComputeRootDescriptorTable(2, Gpu(f, i + 1));
    cl->Dispatch((f->outW + 7) / 8, (f->outH + 7) / 8, 1);
    return true;
}

#include "zt_denoise.inc"

// ------------------------------------------------------------------ NGX exports
#define NGX_EXPORT extern "C" __declspec(dllexport)

// ---- OptiScaler plugin entry: when OptiScaler loads this DLL as the RR provider (RRUpscaler = OpenNR) it calls OptiPluginInit.
// Forward it to the OpenNR provider (..\ffx\OpenNR.dll) so the OpenNR tab (with the denoiser toggle) is registered and the ini settings are loaded
// even in RR-only sessions. The pointers are opaque here (same ABI as the provider's own export).
static std::string g_initNote;
extern "C" __declspec(dllexport) bool OptiPluginInit(const void* api, void* plugin) {
    static bool done = false; if (done) return true; done = true;
    LoadSettings();
    fs::path p = g_set.openNRDll; if (p.is_relative()) p = fs::path(g_dllDir) / p;
    std::error_code ec; p = fs::weakly_canonical(p, ec);
    HMODULE m = GetModuleHandleW(p.c_str());
    if (m) { g_initNote = "OptiPluginInit: OpenNR provider already loaded by the host - not forwarding (it registers its own tab)"; return true; }
    m = LoadLibraryExW(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!m) { g_initNote = "OptiPluginInit: cannot load " + p.string() + " err " + std::to_string(GetLastError()); return false; }
    auto fn = (bool (*)(const void*, void*))GetProcAddress(m, "OptiPluginInit");
    if (!fn) { g_initNote = "OptiPluginInit: provider has no OptiPluginInit"; return false; }
    bool ok = fn(api, plugin);
    g_initNote = std::string("OptiPluginInit forwarded to ") + p.string() + " -> " + (ok ? "tab registered" : "provider returned false");
    return ok;
}

static NVSDK_NGX_Result InitCommon(ID3D12Device* dev, const char* which, unsigned long long appId) {
    LoadSettings();
    EnsureRunDir();
    if (!dev) { Log("%s: null device", which); return NVSDK_NGX_Result_FAIL_InvalidParameter; }
    g_device = dev;
    if (!g_initNote.empty()) { Log("%s", g_initNote.c_str()); g_initNote.clear(); }
    Log("%s: app id %llu, device %p, out dir %ls, output %ls", which, appId, (void*)dev, g_runDir.c_str(), g_set.output.c_str());
    return NVSDK_NGX_Result_Success;
}

NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_Init_Ext(unsigned long long InApplicationId, const wchar_t*, ID3D12Device* InDevice,
                                                     NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*) {
    return InitCommon(InDevice, "D3D12_Init_Ext", InApplicationId);
}
NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_Init(unsigned long long InApplicationId, const wchar_t*, ID3D12Device* InDevice,
                                                 const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version) {
    return InitCommon(InDevice, "D3D12_Init", InApplicationId);
}
static void FreeParked() {
    std::lock_guard<std::mutex> l(g_featMx);
    for (auto* f : g_parked) delete f;
    g_parked.clear();
}
NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_Shutdown() { Log("D3D12_Shutdown"); FreeParked(); return NVSDK_NGX_Result_Success; }
NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) { Log("D3D12_Shutdown1"); FreeParked(); return NVSDK_NGX_Result_Success; }
NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_GetScratchBufferSize(NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, size_t* OutSizeInBytes) {
    if (OutSizeInBytes) *OutSizeInBytes = 0;
    return NVSDK_NGX_Result_Success;
}
NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter*, const NVSDK_NGX_FeatureDiscoveryInfo*, NVSDK_NGX_FeatureRequirement* OutSupported) {
    if (!OutSupported) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    OutSupported->FeatureSupported = NVSDK_NGX_FeatureSupportResult_Supported;
    OutSupported->MinHWArchitecture = 0;
    strcpy_s(OutSupported->MinOSVersion, "10.0.10240.16384");
    return NVSDK_NGX_Result_Success;
}

NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature InFeatureID,
                                                          NVSDK_NGX_Parameter* InParameters, NVSDK_NGX_Handle** OutHandle) {
    if (!OutHandle || !InParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    if (InFeatureID != NVSDK_NGX_Feature_RayReconstruction) { Log("CreateFeature: feature %d is not ray reconstruction", (int)InFeatureID); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    EnsureRunDir();
    auto* f = new Feature();
    f->session = ++g_sessions;
    f->logging = f->session <= g_set.maxSessions;
    f->dumping = f->logging && g_set.dumpFrame > 0 && f->session <= g_set.dumpSessions;
    unsigned v = 0;
    if (GetP(InParameters, "DLSS.Feature.Create.Flags", &v)) f->createFlags = v; else { int iv = 0; if (GetP(InParameters, "DLSS.Feature.Create.Flags", &iv)) f->createFlags = (uint32_t)iv; }
    f->maxRendW = GetU(InParameters, "Width", 0); f->maxRendH = GetU(InParameters, "Height", 0);
    f->outW = GetU(InParameters, "OutWidth", 0); f->outH = GetU(InParameters, "OutHeight", 0);
    {
        std::lock_guard<std::mutex> l(g_featMx);
        f->handleId = ++g_nextId;
        g_feats[reinterpret_cast<const NVSDK_NGX_Handle*>(&f->handleId)] = f;
    }
    *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(&f->handleId);
    if (f->logging && FileOutputEnabled() && !g_runDir.empty()) {
        wchar_t n[32]; swprintf(n, 32, L"\\session_%02d", f->session);
        f->dir = g_runDir + n;
        std::error_code ec; fs::create_directories(f->dir, ec);
        ProbeReport(f, InParameters, "create");
        f->csv = _wfopen((f->dir + L"\\camera.csv").c_str(), L"w");
        if (f->csv) CsvHeader(f->csv);
    }
    Log("CreateFeature RR: session %d, handle %u, flags 0x%x (HDR %d, MVLowRes %d, MVJittered %d, DepthInverted %d, AutoExposure %d), render %ux%u -> %ux%u, logging %d, dump %d",
        f->session, f->handleId, f->createFlags, !!(f->createFlags & 1), !!(f->createFlags & 2), !!(f->createFlags & 4), !!(f->createFlags & 8), !!(f->createFlags & 64),
        f->maxRendW, f->maxRendH, f->outW, f->outH, (int)f->logging, (int)f->dumping);
    return NVSDK_NGX_Result_Success;
}

// [led 2026-12-13] Report which RR guides the game really passes this frame to the OpenNR Inputs LED panel (OpenNR_ZtInputs in ffx/OpenNR.dll).
// Called on every RR eval, also when the denoiser is off. Bits: 1 diffuse albedo, 2 specular albedo, 4 normals, 8 roughness, 16 specular hit distance.
static void ReportRrInputs(const NVSDK_NGX_Parameter* P) {
    g_onr.Load();   // cached after the first attempt; the provider is usually already loaded by OptiScaler
    void (*fn)(uint32_t) = g_onr.ztInputs;
    if (!fn) { HMODULE om = GetModuleHandleA("OpenNR.dll"); if (om) fn = g_onr.ztInputs = (void (*)(uint32_t))GetProcAddress(om, "OpenNR_ZtInputs"); }
    if (!fn) return;
    uint32_t mask = 0;
    if (GetRes(P, "DLSS.Input.DiffuseAlbedo") || GetRes(P, "GBuffer.Albedo")) mask |= 1u;
    if (GetRes(P, "DLSS.Input.SpecularAlbedo") || GetRes(P, "GBuffer.SpecularAlbedo")) mask |= 2u;
    ID3D12Resource* nrm = GetRes(P, "GBuffer.Normals"); if (!nrm) nrm = GetRes(P, "DLSS.Input.Normals");
    if (nrm) mask |= 4u;
    // Roughness: a separate roughness texture, or NGX packed mode (DLSS.Roughness.Mode == 1: roughness in the normals alpha channel).
    ID3D12Resource* rgh = GetRes(P, "GBuffer.Roughness"); if (!rgh) rgh = GetRes(P, "DLSS.Input.Roughness");
    const unsigned rmode = GetU(P, "DLSS.Roughness.Mode", 0);
    if (rgh || (nrm && rmode == 1u)) mask |= 8u;
    if (GetRes(P, "DLSSD.SpecularHitDistance") || GetRes(P, "RayTracingHitDistance")) mask |= 16u;
    fn(mask);
    static uint32_t last = 0xFFFFFFFFu;
    if (mask != last) { last = mask; Log("RR inputs LED mask 0x%X: diffuse=%u specular=%u normals=%u roughness=%u (tex=%d mode=%u) hitdist=%u", mask, mask & 1u, (mask >> 1) & 1u, (mask >> 2) & 1u, (mask >> 3) & 1u, rgh ? 1 : 0, rmode, (mask >> 4) & 1u); }
}

// [capch 2026-12-13] Hand the RR G-buffer of this eval to the OpenNR plugin capture (OpenNR_CapGBuffer in ffx/OpenNR.dll) right before our
// ffxDispatch into it, so the Capture page can record albedo / normals / roughness / hit distance into the same EXR. Pointers only, no GPU work here.
struct OpenNRCapGb { uint32_t version, roughMode; void* diffuse; void* specular; void* normals; void* roughness; void* hitDist; };
static void CapGBuffer(const NVSDK_NGX_Parameter* P) {
    static void (*fn)(const OpenNRCapGb*) = nullptr; static bool logged = false;
    if (!fn) { HMODULE om = GetModuleHandleA("OpenNR.dll"); if (om) fn = (void (*)(const OpenNRCapGb*))GetProcAddress(om, "OpenNR_CapGBuffer");
               if (!logged && om) { logged = true; Log("OpenNR capture G-buffer hook (OpenNR_CapGBuffer): %s", fn ? "present" : "absent"); } }
    if (!fn) return;
    OpenNRCapGb g{}; g.version = 1;
    ID3D12Resource* r = GetRes(P, "DLSS.Input.DiffuseAlbedo"); if (!r) r = GetRes(P, "GBuffer.Albedo"); g.diffuse = r;
    r = GetRes(P, "DLSS.Input.SpecularAlbedo"); if (!r) r = GetRes(P, "GBuffer.SpecularAlbedo"); g.specular = r;
    r = GetRes(P, "GBuffer.Normals"); if (!r) r = GetRes(P, "DLSS.Input.Normals"); g.normals = r;
    r = GetRes(P, "GBuffer.Roughness"); if (!r) r = GetRes(P, "DLSS.Input.Roughness"); g.roughness = r;
    r = GetRes(P, "DLSSD.SpecularHitDistance"); if (!r) r = GetRes(P, "RayTracingHitDistance"); g.hitDist = r;
    g.roughMode = GetU(P, "DLSS.Roughness.Mode", 0);
    fn(&g);
}

NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* InCmdList, const NVSDK_NGX_Handle* InFeatureHandle,
                                                            NVSDK_NGX_Parameter* InParameters, void* /*PFN_NVSDK_NGX_ProgressCallback*/) {
    if (!InCmdList || !InFeatureHandle || !InParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    Feature* f = nullptr;
    { std::lock_guard<std::mutex> l(g_featMx); auto it = g_feats.find(InFeatureHandle); if (it != g_feats.end()) f = it->second; }
    if (!f) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    const NVSDK_NGX_Parameter* P = InParameters;
    f->evals++;
    auto now = std::chrono::steady_clock::now();
    double tms = std::chrono::duration<double, std::milli>(now - f->t0).count();
    double dtms = std::chrono::duration<double, std::milli>(now - f->tPrev).count();
    f->tPrev = now;

    uint32_t rw = GetU(P, "DLSS.Render.Subrect.Dimensions.Width", 0), rh = GetU(P, "DLSS.Render.Subrect.Dimensions.Height", 0);
    if (!rw || !rh) { rw = GetU(P, "Width", f->maxRendW); rh = GetU(P, "Height", f->maxRendH); }
    ID3D12Resource* color = GetRes(P, "Color");
    ID3D12Resource* depth = GetRes(P, "Depth");
    ID3D12Resource* mv = GetRes(P, "MotionVectors");
    ID3D12Resource* out = GetRes(P, "Output");
    if (!f->outW || !f->outH) { D3D12_RESOURCE_DESC od{}; if (out && SafeDesc(out, &od)) { f->outW = (uint32_t)od.Width; f->outH = od.Height; } }
    if (!rw || !rh) { D3D12_RESOURCE_DESC cd{}; if (color && SafeDesc(color, &cd)) { rw = (uint32_t)cd.Width; rh = cd.Height; } }

    if (f->logging) {
        if (f->evals == 1 && !f->dir.empty()) ProbeReport(f, P, "eval_first");
        if (g_set.probeFrame2 > 1 && f->evals == (uint64_t)g_set.probeFrame2 && !f->dir.empty()) ProbeReport(f, P, "eval_later");
        if (f->csv && f->evals <= (uint64_t)g_set.logFrames) {
            CsvRow(f, P, rw, rh, tms, dtms);
            if (f->evals == (uint64_t)g_set.logFrames) { fclose(f->csv); f->csv = nullptr; Log("session %d: camera.csv complete (%d rows)", f->session, g_set.logFrames); }
        }
        if (f->evals == 1) {
            uint32_t sx = GetU(P, "DLSS.Input.Color.Subrect.Base.X", 0), sy = GetU(P, "DLSS.Input.Color.Subrect.Base.Y", 0);
            uint32_t ox = GetU(P, "DLSS.Output.Subrect.Base.X", 0), oy = GetU(P, "DLSS.Output.Subrect.Base.Y", 0);
            if (sx || sy || ox || oy) Log("WARNING: non-zero subrects (colour %u,%u output %u,%u); the RR provider output ignores them", sx, sy, ox, oy);
        }
    }
    if (!color || !out) { Log("eval %llu: Color %p Output %p missing", (unsigned long long)f->evals, (void*)color, (void*)out); return NVSDK_NGX_Result_FAIL_InvalidParameter; }

    // Dumps are read before anything else this frame touches our heap (they only need the readback buffers).
    if (!f->dumps.empty() && f->evals >= f->dumpReadAt) ReadDumps(f);
    if (f->dumping && !f->dir.empty() && f->evals == (uint64_t)g_set.dumpFrame) RecordDumps(f, InCmdList, P); // before Output is written

    ReportRrInputs(P); // [led] every RR eval, also when the denoiser is off
    ID3D12Resource* colorIn = ZtProcess(f, InCmdList, P, color, depth, mv, rw, rh); // [zt] optional zero-training denoiser (lag 0), else the original colour
    bool ok = false;
    CapGBuffer(P); // [capch] RR G-buffer -> OpenNR capture (consumed by the very next ffxDispatch on this thread)
    if (_wcsicmp(g_set.output.c_str(), L"bilinear") != 0 && depth && mv) ok = OutputViaOpenNR(f, InCmdList, P, colorIn, depth, mv, out, rw, rh, dtms);
    if (!ok) ok = OutputBilinear(f, InCmdList, colorIn, out, rw, rh);
    if (!ok) { Log("eval %llu: no output path worked", (unsigned long long)f->evals); return NVSDK_NGX_Result_Fail; }
    if (f->evals == 1) Log("session %d: first eval ok, render %ux%u -> %ux%u, output via %s", f->session, rw, rh, f->outW, f->outH, f->ffxOk && !f->ffxFailed ? "OpenNR ffx (net + chained upscaler)" : "bilinear");
    return NVSDK_NGX_Result_Success;
}

NGX_EXPORT NVSDK_NGX_Result NVSDK_NGX_D3D12_ReleaseFeature(NVSDK_NGX_Handle* InHandle) {
    if (!InHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    Feature* f = nullptr;
    { std::lock_guard<std::mutex> l(g_featMx); auto it = g_feats.find(InHandle); if (it != g_feats.end()) { f = it->second; g_feats.erase(it); } }
    if (!f) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    Log("ReleaseFeature: session %d after %llu evals%s", f->session, (unsigned long long)f->evals, f->dumps.empty() ? "" : " (pending dumps dropped: released before readback)");
    if (f->csv) fclose(f->csv);
    ZtDestroy(f);
    if (f->ffx && g_onr.destroy) g_onr.destroy(&f->ffx, nullptr);
    { std::lock_guard<std::mutex> l(g_featMx); g_parked.push_back(f); } // freed at shutdown (a few KB each)
    return NVSDK_NGX_Result_Success;
}

BOOL APIENTRY DllMain(HMODULE h, DWORD reason, LPVOID lpvReserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = h;
        DisableThreadLibraryCalls(h);
        wchar_t b[MAX_PATH] = {}; GetModuleFileNameW(h, b, MAX_PATH);
        g_dllDir = fs::path(b).parent_path().wstring();
    } else if (reason == DLL_PROCESS_DETACH && lpvReserved != nullptr) {
        // Process termination: D3D12Core.dll and GPU UMD may already be torn down.
        // Detach static COM/D3D12 pointers so CRT atexit destructors never call Release() on dead D3D12 objects.
        g_device.Detach();
        g_sm610Sac.Detach();
        for (auto& kv : g_sm610Rs) kv.second.Detach();
    }
    return TRUE;
}

