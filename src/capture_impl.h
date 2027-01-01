// [capture 2026-11-27] RT-pair capture inside the OpenNR provider (Phase 1 of owr_capture_plan/PLAN.md).
// Included by opennr_provider.cpp after HdrExport / MvExport (uses Log, g_api, g_plugin, Srv, Trans, MakeBuffer,
// FfxStateToD3D12, Settings). Pure D3D12 on the device/command list OptiScaler hands to ffxDispatch, so the same code runs
// in Vulkan games through OptiScaler's VK-on-12 bridge (FFX_on12). No ReShade, no backbuffer, no window/present hooks.
// Data source = the upscaler inputs of the dispatch: render-res colour (pre-tonemap, jittered, pre-UI), raw depth, game MV.
// Everything is recorded BEFORE the net touches anything. Output format follows the RTPairCapture add-on (fix20261127_mvexport2).
// [posecap 2026-12-02] + camera pose per frame (Streamline constants, sl_pose.h), pose-matched raster selection against a
// PT reference run (CapturePoseRef), two MV chains for the held candidate, runtime ring size (CaptureSlots), sRGB LUT, throughput stats.
#include "exr_write.h"
#include "sl_pose.h"
#include <fstream>
#include <sstream>
#include "capture_shaders.h"   // g_CSCapAcc, g_CSCapSum, g_CSCapOut, g_CSCapGb (dxc -Fh)
#include <deque>
#include <unordered_map>
#include <ctime>
#include <cctype>
#include <cstring>

namespace cap {

static constexpr double kMinFreeGB = 5.0;     // disk guard: do not start / stop below this (D: rule)
static constexpr double kMinFreeRamGB = 4.0;  // RAM guard: do not start / stop below this
static constexpr int kMaxSlots = 64;          // readback ring upper bound (runtime: CaptureSlots, default 24)
static constexpr int kHeapRing = 64;          // descriptor ring entries (3 SRVs each)
static const char* kTagDef[3] = { "rt_off", "rt_on", "pt_on" };
enum { A_PAIR0 = 0, A_PAIR1, A_PAIR2, A_NEXT, A_BURST, A_TAG, A_COUNT };
static const char* kActName[A_COUNT] = { "Pair rt_off", "Pair rt_on", "Pair pt_on", "Next pair", "Burst start/stop", "Burst tag cycle" };
static const char* kKeyIni[A_COUNT] = { "CaptureKeyPair1", "CaptureKeyPair2", "CaptureKeyPair3", "CaptureKeyNextPair", "CaptureKeyBurst", "CaptureKeyTag" };
static const char* kKeyDef[A_COUNT] = { "Ctrl+Alt+7", "Ctrl+Alt+8", "Ctrl+Alt+9", "Ctrl+Alt+0", "Ctrl+Alt+B", "Ctrl+Alt+T" };
// [capch 2026-12-13] user-selectable capture channels (Capture page): LED = the game supplies it now, checkbox = write it to the EXR.
// Every channel is ON by default (zero setup); a burst/pair records (selected AND supplied on its first frame), fixed for the whole run.
enum { CH_COLOR = 0, CH_DEPTH, CH_MV, CH_EXPO, CH_REACT, CH_TRANSP, CH_DIFF, CH_SPEC, CH_NRM, CH_RGH, CH_HIT, CH_COUNT };
static const char* kChLabel[CH_COUNT] = { "Color (HDR)", "Depth", "Motion vectors", "Exposure", "Reactive", "Transparency",
                                          "Diffuse albedo", "Specular albedo", "Normals", "Roughness", "Hit distance" };
static const char* kChExr[CH_COUNT] = { "hdr.R/G/B + R/G/B preview", "Z, depth.linear", "mv.x/y/valid", "exposure", "reactive", "transparency",
                                        "albedo.R/G/B", "spec_albedo.R/G/B", "normal.X/Y/Z", "roughness", "hit_dist" };
static const char* kChIni[CH_COUNT] = { "CaptureChColor", "CaptureChDepth", "CaptureChMotionVectors", "CaptureChExposure", "CaptureChReactive", "CaptureChTransparency",
                                        "CaptureChDiffuseAlbedo", "CaptureChSpecularAlbedo", "CaptureChNormals", "CaptureChRoughness", "CaptureChHitDistance" };
static constexpr uint32_t kChMinimal = (1u << CH_COLOR) | (1u << CH_DEPTH) | (1u << CH_MV);
// G-buffer pack (CSCapGb, capture_gb.hlsl): bit i = texture slot t<i>. Mapping to the channel list:
enum : uint32_t { GB_DIFF = 1, GB_SPEC = 2, GB_NRM = 4, GB_RGH = 8, GB_HIT = 16, GB_REACT = 32, GB_TRANSP = 64, GB_EXPO = 128 };
static const int kGbCh[8] = { CH_DIFF, CH_SPEC, CH_NRM, CH_RGH, CH_HIT, CH_REACT, CH_TRANSP, CH_EXPO };
static const char* kGbSrc[8] = { "DLSS.Input.DiffuseAlbedo / GBuffer.Albedo (RR, OpenNR dlssd stub)", "DLSS.Input.SpecularAlbedo / GBuffer.SpecularAlbedo (RR, OpenNR dlssd stub)",
                                 "GBuffer.Normals / DLSS.Input.Normals (RR, OpenNR dlssd stub), raw texture values", "GBuffer.Roughness / DLSS.Input.Roughness .r, or normals .a when DLSS.Roughness.Mode = 1 (RR)",
                                 "DLSSD.SpecularHitDistance / RayTracingHitDistance .r (RR)", "ffxDispatch reactive mask .r", "ffxDispatch transparency & composition mask .r", "ffxDispatch exposure texture (1x1) .r, constant per frame" };
static constexpr uint32_t kGbStride = 32;        // bytes per pixel of the G-buffer pack (8 x 2 half)
static constexpr double kGbRingBytes = 1.6e9;    // readback ring budget while G-buffer channels are recorded (slots are reduced to fit)
struct OpenNRCapGb { uint32_t version, roughMode; void* diffuse; void* specular; void* normals; void* roughness; void* hitDist; };   // filled by OpenNR_dlssd.dll each RR eval (OpenNR_CapGBuffer)
static std::mutex g_gbMx; static OpenNRCapGb g_gbPend{}; static DWORD g_gbTid = 0; static uint64_t g_gbTick = 0;
static DXGI_FORMAT GbSrvFormat(DXGI_FORMAT f) {   // float-readable SRV format, or UNKNOWN (integer / unsupported -> channel treated as not supplied)
    f = SrvFormat(f);
    switch (f) {
    case DXGI_FORMAT_R8G8_TYPELESS: return DXGI_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_R8_TYPELESS: return DXGI_FORMAT_R8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R32G32B32_TYPELESS: return DXGI_FORMAT_R32G32B32_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_UINT: case DXGI_FORMAT_R32G32B32A32_SINT: case DXGI_FORMAT_R32G32B32_UINT: case DXGI_FORMAT_R32G32B32_SINT:
    case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SINT: case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_UINT: case DXGI_FORMAT_R16G16_SINT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8_UINT: case DXGI_FORMAT_R8G8_SINT: case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT: case DXGI_FORMAT_R8_UINT: case DXGI_FORMAT_R8_SINT:
    case DXGI_FORMAT_UNKNOWN: return DXGI_FORMAT_UNKNOWN;
    default: return f;
    }
}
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
static bool GbReadable(ID3D12Resource* r) {
    if (!r || !PlausibleRes(r)) return false; const D3D12_RESOURCE_DESC d = r->GetDesc();   // [capfix]
    return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.SampleDesc.Count == 1 && GbSrvFormat(d.Format) != DXGI_FORMAT_UNKNOWN;
}
static void GbSrv(ID3D12Device* d, ID3D12Resource* r, D3D12_CPU_DESCRIPTOR_HANDLE h) {
    D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Texture2D.MipLevels = 1;
    if (r) { v.Format = GbSrvFormat(r->GetDesc().Format); d->CreateShaderResourceView(r, &v, h); }
    else { v.Format = DXGI_FORMAT_R8G8B8A8_UNORM; d->CreateShaderResourceView(nullptr, &v, h); }
}

struct Cfg {
    char outDir[260] = "captures";   // resolved under the OpenNR data folder when unset
    int burstTag = 0, intervalMs = 250, scale = 1, avgFrames = 8, zipLevel = 1, workers = 0, startDelayS = 3;
    bool half = true, mvExtra = false, disableNet = true, osd = true, hotkeys = true;
    float mvMul = 1.0f;                       // extra multiplier on the game MV (1 = metadata as given)
    char keys[A_COUNT][32] = {};
    char scene[128] = "", note[256] = "";
    int slots = 24, denseSeg = 4; bool multiRun = true;
    char poseRef[260] = "auto";               // raster/rt_on bursts: PT reference run (burst dir or its burst.csv), "auto" = newest pt_on burst with pose, "" = off
    float selMaxPx = 4.0f, selPassPx = 1.0f, jitSign = 1.0f;
    bool ch[CH_COUNT] = { true, true, true, true, true, true, true, true, true, true, true };   // [capch] all ON by default
};
static std::mutex g_cfgMx;
static Cfg g_cfg;
static Cfg GetCfg() { std::lock_guard<std::mutex> l(g_cfgMx); return g_cfg; }

static std::mutex g_statusMx; static std::string g_status = "idle";
static void SetStatus(const std::string& s) { { std::lock_guard<std::mutex> l(g_statusMx); g_status = s; } Log("capture: %s", s.c_str()); }
static std::string Status() { std::lock_guard<std::mutex> l(g_statusMx); return g_status; }

static double NowMs() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER t; QueryPerformanceCounter(&t); return double(t.QuadPart) * 1000.0 / double(f.QuadPart); }
static std::string ExeName() { wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH); return fs::path(p).stem().string(); }
static std::string StampCompact() { char ts[32]; std::time_t t = std::time(nullptr); std::tm lt{}; localtime_s(&lt, &t); std::strftime(ts, sizeof ts, "%Y%m%d_%H%M%S", &lt); return ts; }
static std::string StampIso() { char ts[32]; std::time_t t = std::time(nullptr); std::tm lt{}; localtime_s(&lt, &t); std::strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt); return ts; }
// Query the nearest existing directory without creating the capture folder. Relative paths resolve against the current directory.
static double DiskFreeGB(const fs::path& p) {
    if (p.empty()) return -1.0;
    std::error_code e;
    fs::path cur = fs::absolute(p, e);
    if (e || cur.empty()) cur = p;
    while (!cur.empty()) {
        const bool dir = fs::is_directory(cur, e);
        if (!e && dir) {
            const auto sp = fs::space(cur, e);
            if (!e) return double(sp.available) / 1073741824.0;
        }
        fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = std::move(parent);
    }
    return -1.0;
}
static double RamFreeGB() { MEMORYSTATUSEX m{ sizeof m }; return GlobalMemoryStatusEx(&m) ? double(m.ullAvailPhys) / 1073741824.0 : -1.0; }
static std::string JsonEsc(const std::string& s) { std::string o; for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if ((unsigned char)c < 0x20) o += ' '; else o += c; } return o; }
static float F16(uint16_t h) { uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) { if (m == 0) x = s; else { float f = std::ldexp(float(m), -24); return (h & 0x8000) ? -f : f; } }
    else if (e == 31) x = s | 0x7f800000u | (m << 13); else x = s | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f; }
static float Srgb(float x) { x = std::clamp(x, 0.f, 1.f); return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f; }
// [posecap] preview only: sRGB(Reinhard(c)) through a 4096-entry LUT + lerp (|err| < 2e-4 vs pow; 3 pow per pixel were ~30% of the writer time)
static float SrgbReinhard(float c) {
    static const std::vector<float> L = [] { std::vector<float> v(4097); for (int i = 0; i <= 4096; i++) v[i] = Srgb(float(i) / 4096.f); return v; }();
    c = c > 0.f ? (c < 1e30f ? c : 1e30f) : 0.f; const float t = c / (1.f + c) * 4096.f; const int i = (int)t; if (i >= 4096) return L[4096];
    const float f = t - float(i); return L[i] + (L[i + 1] - L[i]) * f;
}
// [posecap] view-space depth (game units, metres in CP) from raw device depth with the game projection (Streamline cameraViewToClip, row major).
// Row-vector convention (clip = v * M): w = z*M23 + M33; column-vector: w = M32*z + M33 (transposed). Returns false if not a perspective matrix.
static bool ViewZ(const float* m, float raw, float& z) {
    float a, b, c, d;   // ndc = (a*z + b) / (c*z + d)
    if (std::fabs(std::fabs(m[11]) - 1.f) < 1e-3f && std::fabs(m[15]) < 1e-3f) { a = m[10]; b = m[14]; c = m[11]; d = m[15]; }
    else if (std::fabs(std::fabs(m[14]) - 1.f) < 1e-3f && std::fabs(m[15]) < 1e-3f) { a = m[10]; b = m[11]; c = m[14]; d = m[15]; }
    else return false;
    const float den = raw * c - a; if (std::fabs(den) < 1e-12f) return false;
    z = std::fabs((b - raw * d) / den); return std::isfinite(z) && z > 0.f;
}

// ------------------------------------------------------------------ hotkeys
struct Hotkey { int vk = 0; bool ctrl = false, alt = false, shift = false, win = false; bool ok = false; };
static Hotkey ParseKey(const char* s) {
    Hotkey h; std::string t; std::vector<std::string> parts; for (const char* p = s; ; ++p) { if (*p == '+' || !*p) { if (!t.empty()) parts.push_back(t); t.clear(); if (!*p) break; } else if (*p != ' ') t += (char)toupper((unsigned char)*p); }
    for (auto& w : parts) {
        if (w == "CTRL" || w == "CONTROL") h.ctrl = true; else if (w == "ALT" || w == "OPTION") h.alt = true; else if (w == "SHIFT") h.shift = true;
        else if (w == "WIN" || w == "CMD") h.win = true;
        else if (w.size() == 1 && ((w[0] >= '0' && w[0] <= '9') || (w[0] >= 'A' && w[0] <= 'Z'))) h.vk = w[0];
        else if (w.size() >= 2 && w[0] == 'F' && isdigit((unsigned char)w[1])) { int n = atoi(w.c_str() + 1); if (n >= 1 && n <= 24) h.vk = VK_F1 + n - 1; }
        else if (w.rfind("NUMPAD", 0) == 0 && w.size() == 7 && isdigit((unsigned char)w[6])) h.vk = VK_NUMPAD0 + (w[6] - '0');
        else if (w == "HOME") h.vk = VK_HOME; else if (w == "END") h.vk = VK_END; else if (w == "INSERT") h.vk = VK_INSERT; else if (w == "DELETE") h.vk = VK_DELETE;
        else if (w == "PAGEUP") h.vk = VK_PRIOR; else if (w == "PAGEDOWN") h.vk = VK_NEXT; else if (w == "PAUSE") h.vk = VK_PAUSE;
        else return h;   // unknown token -> invalid
    }
    h.ok = h.vk != 0; return h;
}
static bool Down(int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; }
static bool Pressed(const Hotkey& h) {
    if (!h.ok || !Down(h.vk)) return false;
    if (h.ctrl && !Down(VK_CONTROL)) return false; if (h.alt && !Down(VK_MENU)) return false;
    if (h.shift && !Down(VK_SHIFT)) return false; if (h.win && !(Down(VK_LWIN) || Down(VK_RWIN))) return false;
    if (!h.ctrl && Down(VK_CONTROL) && !h.alt) return false;   // plain keys must not fire with Ctrl (AltGr = Ctrl+Alt is allowed only when asked)
    return true;
}

// ------------------------------------------------------------------ requests (UI / hotkeys / test export -> dispatch thread)
static std::atomic<int> g_reqBurst{ 0 };     // 1 start, 2 stop, 3 toggle
static std::atomic<int> g_reqPair{ 0 };      // tag + 1
static std::atomic<double> g_reqAt{ 0.0 };   // NowMs when a delayed request becomes active
static std::atomic<int> g_pairId{ 0 };
static std::atomic<bool> g_recording{ false };    // burst on or pair averaging: net disabled (if configured), OSD on
static std::atomic<bool> g_busy{ false };         // recording or still writing
static std::string g_lastDir;
static std::mutex g_lastMx;

static fs::path SessionDir(const Cfg& c) { return fs::path(c.outDir) / ExeName(); }
static void InitPairId(const Cfg& c) {
    if (g_pairId.load() > 0) return;
    int mx = 0; std::error_code ec;
    for (auto& e : fs::directory_iterator(SessionDir(c), ec)) { int id = 0; if (sscanf(e.path().filename().string().c_str(), "pair_%d_", &id) == 1) mx = std::max(mx, id); }
    g_pairId = mx + 1;
}

// ------------------------------------------------------------------ GPU state (one per device)
enum SlotState { S_FREE = 0, S_PENDING, S_READY, S_WORK, S_HOLD };   // S_HOLD: selection candidate, not yet committed
struct Meta {   // everything a worker needs besides the pixels
    int kind = 0;   // 0 burst frame, 1 pair
    int frame = 0, seq = 0; double tMs = 0; uint64_t present = 0; uint32_t f = 0, cf = 0;
    int accRef = -1, accSpan = 0, accResets = 0; bool accNoMv = false;
    uint32_t rendW = 0, rendH = 0, dispW = 0, dispH = 0, mvW = 0, mvH = 0, capW = 0, capH = 0, S = 1;
    float mvScaleX = 0, mvScaleY = 0, jitX = 0, jitY = 0, dt = 0, cNear = 0, cFar = 0, fovY = 0, preExp = 1, mul = 1, farPlane = 1000;
    uint32_t createFlags = 0, mvFmt = 0, mvState = 0, colFmt = 0, depFmt = 0; bool haveMv = false, netRun = false; int tonemap = 1; float expMul = 1;
    int pairTag = 0, pairId = 0, avgN = 1;
    slpose::DispatchPose pose; float projFx = 0, projFy = 0; int selRef = -1, selMode = 0; float selTot = -1, selCam = -1; uint64_t dispIdx = 0;
    uint32_t chMask = (1u << CH_COLOR) | (1u << CH_DEPTH) | (1u << CH_MV), chMiss = 0, gbBits = 0, gbFmt[8] = {}; int roughMode = 0;   // [capch]
};
struct Slot {
    ComPtr<ID3D12Resource> rb; const uint8_t* p = nullptr; uint64_t bytes = 0;
    std::atomic<int> state{ S_FREE }; Meta m; double tRec = 0;
};
struct Gpu {
    ID3D12Device* dev = nullptr;
    ComPtr<ID3D12RootSignature> rs; ComPtr<ID3D12PipelineState> psoAcc, psoSum, psoOut;
    ComPtr<ID3D12DescriptorHeap> heap; UINT incr = 0; uint32_t ring = 0;
    ComPtr<ID3D12Resource> acc[2], accB[2], sum, out, marker; volatile uint32_t* markerPtr = nullptr;   // acc = chain A (since last committed frame), accB = chain B (since the held candidate)
    uint32_t w = 0, h = 0, capW = 0, capH = 0, S = 0; int cur = 0, curB = 0, nSlots = 0;
    Slot slots[kMaxSlots];
    bool ok = false, cl2Warned = false;
    ComPtr<ID3D12RootSignature> rsGb; ComPtr<ID3D12PipelineState> psoGb; ComPtr<ID3D12Resource> outGb;   // [capch] G-buffer pack
    bool gbOk = false, gb = false; uint64_t obBase = 0, obGb = 0;
};
static std::mutex g_gpuMx;
static std::unique_ptr<Gpu> g_gpu;

static bool CreatePipelines(Gpu* g) {
    ID3D12Device* d = g->dev;
    D3D12_DESCRIPTOR_RANGE r{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0 };
    D3D12_ROOT_PARAMETER p[6] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants = { 0, 0, 16 };
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = { 1, &r };
    for (int i = 0; i < 4; i++) { p[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[2 + i].Descriptor = { (UINT)i, 0 }; }
    D3D12_ROOT_SIGNATURE_DESC rsd{ 6, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) { Log("capture: root sig: %s", err ? (char*)err->GetBufferPointer() : "?"); return false; }
    if (FAILED(d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&g->rs)))) { Log("capture: CreateRootSignature failed"); return false; }
    auto pso = [&](const BYTE* bc, size_t n, ComPtr<ID3D12PipelineState>& o) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = g->rs.Get(); pd.CS = { bc, n };
        return SUCCEEDED(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&o)));
    };
    if (!pso(g_CSCapAcc, sizeof g_CSCapAcc, g->psoAcc) || !pso(g_CSCapSum, sizeof g_CSCapSum, g->psoSum) || !pso(g_CSCapOut, sizeof g_CSCapOut, g->psoOut)) { Log("capture: PSO failed"); return false; }
    {   // [capch] G-buffer pack: 16 constants, 8 SRVs (t0..t7), 1 root UAV. Optional: failure only disables the G-buffer channels.
        D3D12_DESCRIPTOR_RANGE r8{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 8, 0, 0, 0 };
        D3D12_ROOT_PARAMETER q[3] = {};
        q[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; q[0].Constants = { 0, 0, 16 };
        q[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; q[1].DescriptorTable = { 1, &r8 };
        q[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; q[2].Descriptor = { 0, 0 };
        D3D12_ROOT_SIGNATURE_DESC rg{ 3, q, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        ComPtr<ID3DBlob> b2, e2;
        g->gbOk = SUCCEEDED(D3D12SerializeRootSignature(&rg, D3D_ROOT_SIGNATURE_VERSION_1, &b2, &e2)) && SUCCEEDED(d->CreateRootSignature(0, b2->GetBufferPointer(), b2->GetBufferSize(), IID_PPV_ARGS(&g->rsGb)));
        if (g->gbOk) { D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = g->rsGb.Get(); pd.CS = { g_CSCapGb, sizeof g_CSCapGb }; g->gbOk = SUCCEEDED(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g->psoGb))); }
        Log("capture: G-buffer pack pipeline %s", g->gbOk ? "ok" : "FAILED (G-buffer channels disabled)");
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 11 * kHeapRing, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };   // [capch] 3 base + 8 G-buffer SRVs per ring entry
    if (FAILED(d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g->heap)))) { Log("capture: descriptor heap failed"); return false; }
    g->incr = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0 };
    D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 256, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g->marker)))) { Log("capture: marker failed"); return false; }
    D3D12_RANGE rr{ 0, 0 }; void* mp = nullptr; if (FAILED(g->marker->Map(0, &rr, &mp))) return false;
    g->markerPtr = (volatile uint32_t*)mp; g->markerPtr[0] = 0;
    return true;
}
// (re)allocates the size-dependent buffers. Only called while no slot is pending (start of a burst / pair).
static bool EnsureSize(Gpu* g, uint32_t w, uint32_t h, uint32_t S, int nSlots, bool gb) {
    nSlots = std::clamp(nSlots, 4, kMaxSlots);
    const uint32_t cw = std::max(1u, w / S), ch = std::max(1u, h / S);
    gb = gb && g->gbOk;
    if (gb) { const double per = double(cw) * ch * (24.0 + kGbStride); nSlots = std::clamp(std::min(nSlots, int(kGbRingBytes / per)), 4, kMaxSlots); }   // [capch] RAM budget
    if (g->w == w && g->h == h && g->S == S && g->nSlots == nSlots && g->out && g->gb == gb) return true;
    for (auto& s : g->slots) if (s.state.load() != S_FREE) return false;
    for (auto& s : g->slots) { if (s.rb && s.p) s.rb->Unmap(0, nullptr); s.rb.Reset(); s.p = nullptr; }
    g->acc[0].Reset(); g->acc[1].Reset(); g->accB[0].Reset(); g->accB[1].Reset(); g->sum.Reset(); g->out.Reset(); g->outGb.Reset(); g->nSlots = 0; g->gb = false;
    const UINT64 n = UINT64(w) * h, obBase = UINT64(cw) * ch * 24, obGb = gb ? UINT64(cw) * ch * kGbStride : 0, ob = obBase + obGb;
    if (!MakeBuffer(g->dev, n * 16, g->acc[0]) || !MakeBuffer(g->dev, n * 16, g->acc[1]) || !MakeBuffer(g->dev, n * 16, g->accB[0]) || !MakeBuffer(g->dev, n * 16, g->accB[1]) || !MakeBuffer(g->dev, n * 16, g->sum) || !MakeBuffer(g->dev, obBase, g->out) || (gb && !MakeBuffer(g->dev, obGb, g->outGb))) { Log("capture: buffers %ux%u failed", w, h); g->w = 0; return false; }
    g->acc[0]->SetName(L"OpenNR capture acc0"); g->acc[1]->SetName(L"OpenNR capture acc1"); g->sum->SetName(L"OpenNR capture sum"); g->out->SetName(L"OpenNR capture out");
    D3D12_HEAP_PROPERTIES rh{ D3D12_HEAP_TYPE_READBACK };
    D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, ob, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    for (int si = 0; si < nSlots; si++) { Slot& s = g->slots[si];
        if (FAILED(g->dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&s.rb)))) { Log("capture: readback failed"); g->w = 0; return false; }
        void* p = nullptr; if (FAILED(s.rb->Map(0, nullptr, &p))) { g->w = 0; return false; }
        s.p = (const uint8_t*)p; s.bytes = ob;
    }
    g->w = w; g->h = h; g->S = S; g->capW = cw; g->capH = ch; g->cur = 0; g->curB = 0; g->nSlots = nSlots; g->gb = gb; g->obBase = obBase; g->obGb = obGb;
    if (g->outGb) g->outGb->SetName(L"OpenNR capture gbuffer");
    Log("capture: buffers render %ux%u, capture %ux%u (scale %u), ring %d x %.1f MB%s", w, h, cw, ch, S, nSlots, ob / 1e6, gb ? " (incl. G-buffer pack)" : "");
    return true;
}

// ------------------------------------------------------------------ [posecap] pose-matched selection helpers
struct RefPose { int frame = -1; float pos[3]{}, R[3]{}, U[3]{}, F[3]{}; float fx = 0, fy = 0, jx = 0, jy = 0, dNear = -1, dMed = -1; uint32_t W = 0, H = 0; };
struct Resid { float tot = 1e9f, cam = 1e9f; };
static float Dot3(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static void Norm3(float* a) { const float l = std::sqrt(Dot3(a, a)); if (l > 1e-12f) { a[0] /= l; a[1] /= l; a[2] /= l; } }
// focal length in render pixels from the game projection (|M00|*W/2, |M11|*H/2: same element in both matrix conventions), else from the FOV
static void ProjFocal(const slpose::Pose& p, uint32_t W, uint32_t H, float fovFfx, float& fx, float& fy) {
    const float a = std::fabs(p.v2c[0]), b = std::fabs(p.v2c[5]);
    if (std::isfinite(a) && std::isfinite(b) && a > 0.05f && b > 0.05f && a < 100.f && b < 100.f) { fx = a * W * 0.5f; fy = b * H * 0.5f; return; }
    const float fov = (std::isfinite(p.fov) && p.fov > 0.05f && p.fov < 3.1f) ? p.fov : fovFfx;
    fy = (fov > 0.05f && fov < 3.1f) ? H * 0.5f / std::tan(fov * 0.5f) : H * 0.5f; fx = fy;
}
// worst image-space displacement (render px) between the reference camera and the current one, over a 3x3 grid of reference pixels at the
// reference frame's near (p10) and median view depth and at infinity (pure rotation). tot adds the sub-pixel jitter difference (jitter
// shifts the rendered content; sign = CapturePoseJitterSign, the offline tool posepair.py --selfcheck fits it), cam is camera only.
static Resid PoseResid(const RefPose& r, const float* cpos, const float* cR, const float* cU, const float* cF, float cfx, float cfy, float cjx, float cjy, uint32_t W, uint32_t H, float js) {
    static const float g[3] = { 0.1f, 0.5f, 0.9f };
    const float dep[3] = { r.dNear > 0.05f ? r.dNear : 2.f, r.dMed > 0.05f ? r.dMed : 10.f, -1.f };
    Resid o{ 0.f, 0.f };
    for (float d : dep) for (float gy : g) for (float gx : g) {
        const float u = gx * r.W, v = gy * r.H, x = (u - r.W * 0.5f) / r.fx, y = -(v - r.H * 0.5f) / r.fy;
        float q[3]; for (int i = 0; i < 3; i++) { const float dir = x * r.R[i] + y * r.U[i] + r.F[i]; q[i] = d > 0.f ? r.pos[i] + d * dir - cpos[i] : dir; }
        const float zr = Dot3(q, cF); if (zr <= 1e-6f) return Resid{};
        const float u2 = W * 0.5f + cfx * Dot3(q, cR) / zr, v2 = H * 0.5f - cfy * Dot3(q, cU) / zr;
        const float dx = u2 - u, dy = v2 - v, tx = dx + js * (cjx - r.jx), ty = dy + js * (cjy - r.jy);
        o.cam = std::max(o.cam, std::sqrt(dx * dx + dy * dy)); o.tot = std::max(o.tot, std::sqrt(tx * tx + ty * ty));
    }
    return o;
}
static std::vector<std::string> SplitCsv(const std::string& l) {
    std::vector<std::string> o; std::string c; bool q = false;
    for (char ch : l) { if (ch == '"') q = !q; else if (ch == ',' && !q) { o.push_back(c); c.clear(); } else if (ch != '\r' && ch != '\n') c += ch; }
    o.push_back(c); return o;
}
// reads a burst.csv of a pose-capable run: valid rows (pose_source sl_*) -> refs. Returns number of refs.
static int LoadRefCsv(const fs::path& csv, std::vector<RefPose>& out) {
    out.clear(); std::ifstream f(csv); if (!f) return 0;
    std::string line; if (!std::getline(f, line)) return 0;
    const auto hd = SplitCsv(line); std::map<std::string, int> ix; for (int i = 0; i < (int)hd.size(); i++) ix[hd[i]] = i;
    const char* need[] = { "frame", "pose_source", "cam_px", "cam_rx", "cam_ux", "cam_fx", "proj_fx_px", "proj_fy_px", "mvx_jitter_x", "mvx_jitter_y", "mvx_render", "depth_p10_m", "depth_med_m" };
    for (auto* n : need) if (!ix.count(n)) return 0;
    while (std::getline(f, line)) {
        const auto v = SplitCsv(line); if (v.size() < hd.size()) continue;
        const std::string& src = v[ix["pose_source"]]; if (src.rfind("sl_", 0) != 0 || src == "sl_invalid") continue;
        RefPose r; r.frame = atoi(v[ix["frame"]].c_str());
        auto f3 = [&](const char* k, float* o) { const int i0 = ix[k]; for (int i = 0; i < 3; i++) o[i] = (float)atof(v[i0 + i].c_str()); };
        f3("cam_px", r.pos); f3("cam_rx", r.R); f3("cam_ux", r.U); f3("cam_fx", r.F); Norm3(r.R); Norm3(r.U); Norm3(r.F);
        r.fx = (float)atof(v[ix["proj_fx_px"]].c_str()); r.fy = (float)atof(v[ix["proj_fy_px"]].c_str());
        r.jx = (float)atof(v[ix["mvx_jitter_x"]].c_str()); r.jy = (float)atof(v[ix["mvx_jitter_y"]].c_str());
        r.dNear = (float)atof(v[ix["depth_p10_m"]].c_str()); r.dMed = (float)atof(v[ix["depth_med_m"]].c_str());
        if (sscanf(v[ix["mvx_render"]].c_str(), "%ux%u", &r.W, &r.H) != 2 || !(r.fx > 1.f) || !(r.fy > 1.f)) continue;
        out.push_back(r);
    }
    return (int)out.size();
}

// ------------------------------------------------------------------ burst / pair session (dispatch thread owns it)
struct Session {
    int kind = -1;              // -1 none, 0 burst, 1 pair
    bool stopping = false;
    std::string dir, tag; FILE* csv = nullptr; Cfg cfg;
    double t0 = 0, nextMs = 0, stopT = 0, diskT = 0, freeStart = -1, freeEnd = -1, firstDropT = -1, firstDropGB = 0;
    uint64_t presents = 0; int nextFrame = 0, lastSaved = -1, seqPush = 0; bool accReset = true; int accSpan = 0, accResets = 0; bool accNoMv = false;
    bool diskStop = false, ramStop = false, sizeStop = false;
    int pairTag = 0, pairDone = 0, pairId = 0;
    uint32_t rendW = 0, rendH = 0;
    // [posecap] 0 interval (PT reference / plain), 1 pose selection against refs, 2 dense-segment fallback (no ref or no pose)
    int selMode = 0; std::vector<RefPose> refs; std::vector<float> bestDone; std::string refDir; int priorRuns = 0, priorMatched = 0;
    bool holdOn = false; int holdSlot = -1, holdRef = -1, holdFrames = 0; float holdTot = 1e9f, holdCam = 1e9f;
    bool accResetB = true; int accSpanB = 0, accResetsB = 0; bool accNoMvB = false;
    int segLeft = 0, maxInflight = 0; uint64_t disp = 0, poseOk = 0, poseEval = 0, poseNone = 0, replaced = 0, committed = 0, holdDrop = 0;
    std::vector<float> selRes; float lastRes = -1.f; int lastRef = -1;
    bool chFixed = false; uint32_t chMask = 0, gbBits = 0;   // [capch] channels of this run (selected AND supplied on the first frame)
};
static std::atomic<const char*> g_lastPoseSrc{ "none" };
static std::atomic<int> g_refsN{ 0 };
static Session g_s;
static std::atomic<int> g_saved{ 0 }, g_dropped{ 0 }, g_failed{ 0 }, g_nodepth{ 0 }, g_noInput{ 0 };
static std::atomic<long long> g_bytes{ 0 };
static std::atomic<int> g_inflight{ 0 };   // slots not FREE
static uint32_t g_cf = 0;                  // capture-own dispatch counter (marker value; contexts have their own frame numbers)
static std::mutex g_csvMx; static std::map<int, std::string> g_csvPend; static int g_csvNext = 0;
static std::mutex g_wsMx; static std::vector<float> g_wsWrite, g_wsProc; static std::vector<long long> g_wsBytes;
static std::string g_lastSummary;

// workers
static std::mutex g_qMx; static std::condition_variable g_qCv; static std::deque<int> g_q; static bool g_quit = false;
static std::vector<std::thread> g_workers;
static void ProcessSlot(int si);
static void WorkerMain() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    for (;;) {
        int si = -1;
        { std::unique_lock<std::mutex> l(g_qMx); g_qCv.wait(l, [] { return g_quit || !g_q.empty(); }); if (g_q.empty()) return; si = g_q.front(); g_q.pop_front(); }
        ProcessSlot(si);
    }
}
static void StartWorkers(int cfgN) {
    unsigned hc = std::thread::hardware_concurrency(); int n = std::clamp(int(hc / 2), 2, 8);
    if (cfgN > 0) n = std::clamp(cfgN, 1, 16);
    { std::lock_guard<std::mutex> l(g_qMx); g_quit = false; g_q.clear(); }
    for (int i = 0; i < n; i++) g_workers.emplace_back(WorkerMain);
    Log("capture: %d writer threads (%u hw threads)", n, hc);
}
static void StopWorkers() {
    { std::lock_guard<std::mutex> l(g_qMx); g_quit = true; } g_qCv.notify_all();
    for (auto& t : g_workers) if (t.joinable()) t.join();
    g_workers.clear();
}

static const char* kCsvHeader =
    "frame,t_ms,present_frame,depth_ok,depth_lin_mean,luma_mean,exr_ok,exr_bytes,write_ms,file,"
    "mv_ok,mv_ref_frame,mv_span,mv_span_fresh,mv_valid_frac,mv_reproj_err,id_reproj_err,mv_err_ratio,mv_abs_mean_px,"
    "mv1_ok,mv_cand,mv_conv,mv1_fresh,mv1_moving,mv1_reproj_err,id1_reproj_err,mv1_err_ratio,mv1_abs_mean_px,mv_locked,mv_cands,"
    "hdr_ok,hdr_frame,hdr_w,hdr_h,hdr_ev,hdr_ev_valid,hdr_net_run,hdr_tonemap,hdr_exposure_mul,hdr_pre_exposure,hdr_max,mv_gpu_steps,mv_cand_res,render_res,"
    "mv_source,mvx_frame,mvx_res,mvx_fmt,mvx_scale_x,mvx_scale_y,mvx_jitter_x,mvx_jitter_y,mvx_render,mvx_display,mvx_create_flags,mvx_reset,mvx_ffx_state,mvx_frame_dt_ms,mvx_mul_x,mvx_mul_y,mvx_scale_mode,proc_ms,"
    "cam_near,cam_far,cam_fov_y,preview_ev,writer,"
    "pose_source,sl_frame,sl_eval_frame,sl_feature,pose_age_ms,cam_px,cam_py,cam_pz,cam_rx,cam_ry,cam_rz,cam_ux,cam_uy,cam_uz,cam_fx,cam_fy,cam_fz,"
    "v2c_00,v2c_01,v2c_02,v2c_03,v2c_10,v2c_11,v2c_12,v2c_13,v2c_20,v2c_21,v2c_22,v2c_23,v2c_30,v2c_31,v2c_32,v2c_33,"
    "sl_jitter_x,sl_jitter_y,sl_mvscale_x,sl_mvscale_y,sl_near,sl_far,sl_fov,sl_aspect,sl_depth_inv,sl_reset,proj_fx_px,proj_fy_px,depth_p10_m,depth_med_m,"
    "sel_mode,sel_ref_frame,sel_resid_px,sel_cam_px,dispatch_index,ch_mask,ch_missing\n";

// decode one slot into planes
struct Planes { std::vector<float> r, g, b, hr, hg, hb, zr, zl, mx, my, mv, cnt, m1x, m1y, sd, gb[14]; /* [capch] gb: albedo RGB, spec RGB, normal XYZ, roughness, hit_dist, reactive, transparency, exposure */ double lumMean = 0, dMean = 0, mvAbs = 0, m1Abs = 0, validFrac = 0, steps = 0; float hmax = 0, ev = 1; bool depthOk = false; };
static void Decode(const Slot& s, Planes& P) {
    const Meta& m = s.m; const size_t n = size_t(m.capW) * m.capH;
    for (auto* v : { &P.r, &P.g, &P.b, &P.hr, &P.hg, &P.hb, &P.zr, &P.zl, &P.mx, &P.my, &P.mv, &P.cnt, &P.m1x, &P.m1y, &P.sd }) v->resize(n);
    const uint32_t* w = (const uint32_t*)s.p; double logSum = 0; size_t logN = 0;
    for (size_t i = 0; i < n; i++, w += 6) {
        P.hr[i] = F16(w[0] & 0xffff); P.hg[i] = F16(w[0] >> 16); P.hb[i] = F16(w[1] & 0xffff); P.mv[i] = F16(w[1] >> 16);
        float z; memcpy(&z, &w[2], 4); P.zr[i] = std::isfinite(z) ? z : 0.f;
        P.mx[i] = F16(w[3] & 0xffff); P.my[i] = F16(w[3] >> 16); P.cnt[i] = F16(w[4] & 0xffff); P.m1x[i] = F16(w[4] >> 16); P.m1y[i] = F16(w[5] & 0xffff); P.sd[i] = F16(w[5] >> 16);
        const float l = 0.2126f * P.hr[i] + 0.7152f * P.hg[i] + 0.0722f * P.hb[i];
        if (std::isfinite(l) && l > 0.f) { logSum += std::log(std::max(l, 1e-4f)); logN++; }
        P.hmax = std::max({ P.hmax, P.hr[i], P.hg[i], P.hb[i] });
        float d = (m.createFlags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) ? 1.f - P.zr[i] : P.zr[i];
        P.zl[i] = std::clamp(d / (m.farPlane - d * (m.farPlane - 1.f)), 0.f, 1.f); P.dMean += P.zl[i];
        P.mvAbs += std::fabs(P.mx[i]) + std::fabs(P.my[i]); P.m1Abs += std::fabs(P.m1x[i]) + std::fabs(P.m1y[i]); P.validFrac += P.mv[i]; P.steps += P.cnt[i];
    }
    // preview R,G,B: Reinhard(hdr * ev), sRGB encoded; ev = 0.18 / exp(mean log luma) of this frame (documented in burst.json)
    P.ev = logN ? 0.18f / std::max((float)std::exp(logSum / double(logN)), 1e-4f) : 1.f;
    for (size_t i = 0; i < n; i++) {
        float c[3] = { P.hr[i] * P.ev, P.hg[i] * P.ev, P.hb[i] * P.ev };
        P.r[i] = SrgbReinhard(c[0]); P.g[i] = SrgbReinhard(c[1]); P.b[i] = SrgbReinhard(c[2]);
        P.lumMean += 0.2126 * P.r[i] + 0.7152 * P.g[i] + 0.0722 * P.b[i];
    }
    if (n) { P.lumMean /= n; P.dMean /= n; P.mvAbs /= 2.0 * n; P.m1Abs /= 2.0 * n; P.validFrac /= n; P.steps /= n; }
    if (m.gbBits) {   // [capch] G-buffer pack after the base pack: 8 dwords per pixel, 2 halves each
        for (int k = 0; k < 12; k++) P.gb[k].resize(n);
        const uint32_t* q = (const uint32_t*)(s.p + n * 24);
        for (size_t i = 0; i < n; i++, q += 8) {
            float v[12] = { F16(q[0] & 0xffff), F16(q[0] >> 16), F16(q[1] & 0xffff), F16(q[1] >> 16), F16(q[2] & 0xffff), F16(q[2] >> 16),
                            F16(q[3] & 0xffff), F16(q[3] >> 16), F16(q[4] & 0xffff), F16(q[4] >> 16), F16(q[5] & 0xffff), F16(q[5] >> 16) };
            for (int k = 0; k < 12; k++) P.gb[k][i] = std::isfinite(v[k]) ? v[k] : 0.f;
        }
        P.gb[12].resize(n); P.gb[13].resize(n); q = (const uint32_t*)(s.p + n * 24);
        for (size_t i = 0; i < n; i++, q += 8) { const float a = F16(q[6] & 0xffff), b = F16(q[6] >> 16); P.gb[12][i] = std::isfinite(a) ? a : 0.f; P.gb[13][i] = std::isfinite(b) ? b : 0.f; }
    }
    P.depthOk = P.dMean > 1e-6 && P.dMean < 0.999999;
}

// [capch] EXR channel list of a frame (same function for the EXR and burst.json / pair json, so both always agree)
static std::vector<std::string> ChanNames(const Meta& m, bool pair, bool mvExtra) {
    std::vector<std::string> n; const uint32_t c = m.chMask, g = m.gbBits;
    if (c & (1u << CH_COLOR)) n.insert(n.end(), { "R", "G", "B" });
    if (c & (1u << CH_DEPTH)) n.insert(n.end(), { "Z", "depth.linear" });
    if (pair) { if (c & (1u << CH_COLOR)) n.push_back("noise.std"); }
    else if (c & (1u << CH_MV)) { n.insert(n.end(), { "mv.x", "mv.y", "mv.valid" }); if (mvExtra) n.insert(n.end(), { "mv.count", "mv1.x", "mv1.y" }); }
    if (c & (1u << CH_COLOR)) n.insert(n.end(), { "hdr.R", "hdr.G", "hdr.B" });
    if (g & GB_EXPO) n.push_back("exposure");
    if (g & GB_REACT) n.push_back("reactive");
    if (g & GB_TRANSP) n.push_back("transparency");
    if (g & GB_DIFF) n.insert(n.end(), { "albedo.R", "albedo.G", "albedo.B" });
    if (g & GB_SPEC) n.insert(n.end(), { "spec_albedo.R", "spec_albedo.G", "spec_albedo.B" });
    if (g & GB_NRM) n.insert(n.end(), { "normal.X", "normal.Y", "normal.Z" });
    if (g & GB_RGH) n.push_back("roughness");
    if (g & GB_HIT) n.push_back("hit_dist");
    return n;
}
static const float* ChanData(const Planes& P, const std::string& s) {
    static const char* kGbN[12] = { "albedo.R", "albedo.G", "albedo.B", "spec_albedo.R", "spec_albedo.G", "spec_albedo.B", "normal.X", "normal.Y", "normal.Z", "roughness", "hit_dist", "reactive" };
    for (int k = 0; k < 12; k++) if (s == kGbN[k]) return P.gb[k].data();
    if (s == "transparency") return P.gb[12].data(); if (s == "exposure") return P.gb[13].data();
    if (s == "R") return P.r.data(); if (s == "G") return P.g.data(); if (s == "B") return P.b.data();
    if (s == "Z") return P.zr.data(); if (s == "depth.linear") return P.zl.data(); if (s == "noise.std") return P.sd.data();
    if (s == "mv.x") return P.mx.data(); if (s == "mv.y") return P.my.data(); if (s == "mv.valid") return P.mv.data();
    if (s == "mv.count") return P.cnt.data(); if (s == "mv1.x") return P.m1x.data(); if (s == "mv1.y") return P.m1y.data();
    if (s == "hdr.R") return P.hr.data(); if (s == "hdr.G") return P.hg.data(); if (s == "hdr.B") return P.hb.data();
    return nullptr;
}
static std::string ChanJsonList(const std::vector<std::string>& n) { std::string o; for (size_t i = 0; i < n.size(); i++) { if (i) o += ","; o += "\"" + n[i] + "\""; } return o; }
static std::string ChanInfoJson(const Meta& m, uint32_t selected) {
    std::string o = "{\"selected\": ["; bool f = true;
    for (int i = 0; i < CH_COUNT; i++) if (selected & (1u << i)) { o += std::string(f ? "" : ",") + "\"" + kChLabel[i] + "\""; f = false; }
    o += "], \"recorded\": ["; f = true;
    for (int i = 0; i < CH_COUNT; i++) if (m.chMask & (1u << i)) { o += std::string(f ? "" : ",") + "\"" + kChLabel[i] + "\""; f = false; }
    o += "], \"selected_but_not_supplied\": ["; f = true;
    for (int i = 0; i < CH_COUNT; i++) if ((selected & ~m.chMask) & (1u << i)) { o += std::string(f ? "" : ",") + "\"" + kChLabel[i] + "\""; f = false; }
    o += "], \"gbuffer\": {"; f = true;
    static const char* kGbE[8] = { "albedo.R/G/B", "spec_albedo.R/G/B", "normal.X/Y/Z", "roughness", "hit_dist", "reactive", "transparency", "exposure" };
    for (int i = 0; i < 8; i++) if (m.gbBits & (1u << i)) {
        char b[512]; snprintf(b, sizeof b, "%s\"%s\": {\"source\": \"%s\", \"texture_format_id\": %u, \"pixel_type\": \"half\", \"sampling\": \"render res, 1:1 pixel, no filtering\"%s}",
            f ? "" : ", ", kGbE[i], kGbSrc[i], m.gbFmt[i], (i == 3 && m.roughMode == 1) ? ", \"packed\": \"normals alpha (DLSS.Roughness.Mode 1)\"" : "");
        o += b; f = false;
    }
    o += "}, \"note\": \"channels are fixed for the run: selected AND supplied by the game on the first captured frame; burst.csv ch_missing = channels missing on that frame (written as 0)\"}";
    return o;
}
static uint32_t CfgChMask(const Cfg& c) { uint32_t m = 0; for (int i = 0; i < CH_COUNT; i++) if (c.ch[i]) m |= 1u << i; return m; }

static void ProcessSlot(int si) {
    Gpu* g = g_gpu.get(); Slot& s = g->slots[si]; const Meta& m = s.m; const Cfg c = g_s.cfg;
    const double tp = NowMs();
    Planes P; Decode(s, P);
    const hairfinish::ExrPixel ct = c.half ? hairfinish::ExrPixel::Half : hairfinish::ExrPixel::Float;
    const size_t n = size_t(m.capW) * m.capH;
    if (m.kind == 1) {   // single pair: N-frame average, full set of channels, FLOAT like the add-on
        const fs::path dir = SessionDir(c); std::error_code ec; fs::create_directories(dir, ec);
        char stemb[64]; snprintf(stemb, sizeof stemb, "pair_%05d_%s", m.pairId, kTagDef[m.pairTag]); const std::string stem = stemb;
        const std::vector<std::string> names = ChanNames(m, true, false);   // [capch]
        std::vector<hairfinish::ExrChannelT> ch;
        for (auto& nm : names) if (const float* d = ChanData(P, nm)) ch.push_back({ nm.c_str(), d, hairfinish::ExrPixel::Float });
        const std::string chList = ChanJsonList(names), chInfo = ChanInfoJson(m, CfgChMask(c));
        const std::string exr = (dir / (stem + ".exr")).string();
        const bool ok = hairfinish::write_exr(exr.c_str(), int(m.capW), int(m.capH), ch, true, std::max(1, c.zipLevel));
        double sdm = 0; for (float v : P.sd) sdm += v; sdm = n ? sdm / n : 0;
        if (FILE* f = fopen((dir / (stem + ".json")).string().c_str(), "wb")) {
            fprintf(f, "{\n  \"pair_id\": %d,\n  \"tag\": \"%s\",\n  \"exr\": \"%s\",\n  \"timestamp_local\": \"%s\",\n  \"game_exe\": \"%s\",\n  \"width\": %u,\n  \"height\": %u,\n"
                "  \"writer\": \"OpenNR plugin %s (built %s)\",\n  \"color_source\": \"upscaler input colour in ffxDispatch (render res %ux%u, pre-tonemap, jittered, pre-UI, before the OpenNR net), area mean %ux%u\",\n"
                "  \"color_encoding\": \"R,G,B = preview: sRGB(Reinhard(hdr * ev)), ev = 0.18/exp(mean log luma) = %.6g; hdr.R/G/B = linear game colour incl. pre-exposure %.6g\",\n"
                "  \"frames_averaged\": %d,\n  \"color_temporal_std_luma_mean\": %.6g,\n  \"exr_channels\": [%s],\n  \"capture_channels\": %s,\n"
                "  \"depth\": {\"ok\": %s, \"source\": \"upscaler depth input (raw device depth)\", \"reversed\": %d, \"far_plane\": %g, \"camera_near\": %g, \"camera_far\": %g, \"filter\": \"nearest-of-block\"},\n"
                "  \"scene\": \"%s\",\n  \"note\": \"%s\"\n}\n",
                m.pairId, kTagDef[m.pairTag], JsonEsc(stem + ".exr").c_str(), StampIso().c_str(), JsonEsc(ExeName()).c_str(), m.capW, m.capH, kBuildTag, kBuildDate,
                m.rendW, m.rendH, m.S, m.S, P.ev, m.preExp, m.avgN, sdm, chList.c_str(), chInfo.c_str(), P.depthOk ? "true" : "false", (m.createFlags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) ? 1 : 0, m.farPlane, m.cNear, m.cFar,
                JsonEsc(c.scene).c_str(), JsonEsc(c.note).c_str());
            fclose(f);
        }
        SetStatus(std::string(ok ? "saved " : "WRITE FAILED ") + stem + (P.depthOk ? "" : "  (NO DEPTH!)"));
        if (ok) g_saved++; else g_failed++;
        s.state = S_FREE; g_inflight--;
        return;
    }
    // burst frame
    const bool first = m.frame == 0 || m.accRef < 0;
    if (first) { std::fill(P.mx.begin(), P.mx.end(), 0.f); std::fill(P.my.begin(), P.my.end(), 0.f); std::fill(P.mv.begin(), P.mv.end(), 0.f); std::fill(P.cnt.begin(), P.cnt.end(), 0.f);
                 std::fill(P.m1x.begin(), P.m1x.end(), 0.f); std::fill(P.m1y.begin(), P.m1y.end(), 0.f); P.mvAbs = P.m1Abs = P.validFrac = P.steps = 0; }
    char fnm[64]; snprintf(fnm, sizeof fnm, "f_%06d.exr", m.frame);
    const std::string path = (fs::path(g_s.dir) / fnm).string();
    const std::vector<std::string> names = ChanNames(m, false, c.mvExtra);   // [capch] only the channels of this run
    std::vector<hairfinish::ExrChannelT> chs;
    for (auto& nm : names) if (const float* d = ChanData(P, nm)) {
        const hairfinish::ExrPixel t = nm == "Z" ? hairfinish::ExrPixel::Float : (nm == "mv.x" || nm == "mv.y" || nm == "mv.count" || nm == "mv1.x" || nm == "mv1.y") ? hairfinish::ExrPixel::Half : ct;
        chs.push_back({ nm.c_str(), d, t });
    }
    const double tw = NowMs();
    const bool ok = hairfinish::write_exr(path.c_str(), int(m.capW), int(m.capH), chs, c.zipLevel > 0, std::max(1, c.zipLevel));
    const double wms = NowMs() - tw;
    std::error_code ec; const long long fsz = ok ? (long long)fs::file_size(path, ec) : 0;
    if (ok) { g_saved++; g_bytes += fsz; } else g_failed++;
    if (!P.depthOk) g_nodepth++;
    const double pms = NowMs() - tp;
    { std::lock_guard<std::mutex> l(g_wsMx); g_wsWrite.push_back(float(wms)); g_wsProc.push_back(float(pms)); g_wsBytes.push_back(fsz); }
    // [posecap] depth percentiles (view z) for the pose-residual depths of the selection, from the raw Z of this frame
    float dP10 = -1.f, dMed = -1.f;
    if (m.pose.p.ok) {
        std::vector<float> zs; zs.reserve(n / 64 + 16);
        for (uint32_t y = 0; y < m.capH; y += 8) for (uint32_t x = 0; x < m.capW; x += 8) { float z; const float raw = P.zr[size_t(y) * m.capW + x]; if (raw > 0.f && raw < 1.f && ViewZ(m.pose.p.v2c, raw, z) && z < 1e5f) zs.push_back(z); }
        if (zs.size() > 32) { auto at = [&](double q) { size_t k = std::min(zs.size() - 1, size_t(q * zs.size())); std::nth_element(zs.begin(), zs.begin() + k, zs.end()); return zs[k]; }; dP10 = at(0.10); dMed = at(0.50); }
    }
    std::string poseCsv;
    {
        const slpose::Pose& q = m.pose.p; char pb[1400]; int k = 0;
        k += snprintf(pb + k, sizeof pb - k, "%s,%u,%u,%d,%.2f", m.pose.src, q.slFrame, m.pose.evalFrame, m.pose.evalFeature == 0xffffffffu ? -1 : (int)m.pose.evalFeature, m.pose.ageMs);
        const float* v3[4] = { q.pos, q.right, q.up, q.fwd };
        for (auto* v : v3) k += snprintf(pb + k, sizeof pb - k, ",%.7g,%.7g,%.7g", v[0], v[1], v[2]);
        for (int i = 0; i < 16; i++) k += snprintf(pb + k, sizeof pb - k, ",%.7g", q.v2c[i]);
        k += snprintf(pb + k, sizeof pb - k, ",%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d,%.6g,%.6g,%.5g,%.5g,%d,%d,%.4f,%.4f,%llu",
                      q.jit[0], q.jit[1], q.mvs[0], q.mvs[1], q.nearZ, q.farZ, q.fov, q.aspect, q.depthInv, q.reset, m.projFx, m.projFy, dP10, dMed,
                      m.selMode, m.selRef, m.selTot, m.selCam, (unsigned long long)m.dispIdx);
        poseCsv = pb;
    }
    const int mvOk = (!first && m.haveMv && !m.accNoMv && m.accResets == 0 && m.accSpan > 0) ? 1 : 0;
    const int mv1Ok = (!first && m.haveMv) ? 1 : 0;
    char row[8192];
    snprintf(row, sizeof row,
        "%d,%.3f,%llu,%d,%.6f,%.6f,%d,%lld,%.1f,%s,"
        "%d,%d,%d,%d,%.4f,%.6f,%.6f,%.4f,%.3f,"
        "%d,%d,\"%s\",%d,%d,%.6f,%.6f,%.4f,%.3f,%d,\"%s\","
        "%d,%u,%u,%u,%.6g,%d,%d,%d,%.4g,%.6g,%.6g,%.2f,\"%ux%u\",\"%ux%u\","
        "%s,%u,\"%ux%u\",%u,%.6g,%.6g,%.5f,%.5f,\"%ux%u\",\"%ux%u\",%u,%u,%u,%.3f,%.4f,%.4f,%s,%.1f,"
        "%.6g,%.6g,%.6g,%.6g,plugin,%s,%u,%u\n",
        m.frame, m.tMs, (unsigned long long)m.present, P.depthOk ? 1 : 0, P.dMean, P.lumMean, ok ? 1 : 0, fsz, wms, fnm,
        mvOk, first ? -1 : m.accRef, first ? 0 : m.accSpan, first ? 0 : m.accSpan, P.validFrac, -1.0, -1.0, -1.0, P.mvAbs,
        mv1Ok, -1, "ffx backward prev = p + mv", first ? 0 : 1, (P.m1Abs > 0.05) ? 1 : 0, -1.0, -1.0, -1.0, P.m1Abs, m.haveMv ? 1 : 0, "plugin",
        1, m.f, m.rendW, m.rendH, 0.0, 0, m.netRun ? 1 : 0, m.tonemap, m.expMul, m.preExp, double(P.hmax), P.steps, m.mvW, m.mvH, m.rendW, m.rendH,
        first ? "none_first_frame" : (m.haveMv ? "openNR_plugin" : "none_no_mv"), m.f, m.mvW, m.mvH, m.mvFmt, m.mvScaleX, m.mvScaleY, m.jitX, m.jitY, m.rendW, m.rendH, m.dispW, m.dispH,
        m.createFlags, (unsigned)m.accResets, m.mvState, m.dt, m.mul, m.mul, m.mul == 1.0f ? "metadata" : "ini", pms,
        m.cNear, m.cFar, m.fovY, P.ev, poseCsv.c_str(), m.chMask, m.chMiss);
    {
        std::lock_guard<std::mutex> l(g_csvMx);
        g_csvPend[m.seq] = row;
        for (auto it = g_csvPend.find(g_csvNext); it != g_csvPend.end(); it = g_csvPend.find(g_csvNext)) { if (g_s.csv) fputs(it->second.c_str(), g_s.csv); g_csvPend.erase(it); g_csvNext++; }
        if (g_s.csv) fflush(g_s.csv);
    }
    s.state = S_FREE; g_inflight--;
}

static void WriteBurstJson(const Session& s, const Meta& m) {
    const std::string chList = ChanJsonList(ChanNames(m, false, s.cfg.mvExtra)), chInfo = ChanInfoJson(m, CfgChMask(s.cfg));   // [capch]
    if (FILE* f = fopen((fs::path(s.dir) / "burst.json").string().c_str(), "wb")) {
        fprintf(f,
            "{\n  \"mode\": \"burst\",\n  \"writer\": \"OpenNR plugin %s (built %s)\",\n  \"tag\": \"%s\",\n  \"start_local\": \"%s\",\n  \"game_exe\": \"%s\",\n"
            "  \"source_width\": %u,\n  \"source_height\": %u,\n  \"scale\": %u,\n  \"width\": %u,\n  \"height\": %u,\n  \"interval_ms\": %d,\n"
            "  \"color_source\": \"upscaler input colour in ffxDispatch (render res, pre-tonemap, jittered, pre-UI, before the OpenNR net)\",\n"
            "  \"color_encoding\": \"R,G,B = preview only: sRGB(Reinhard(hdr * preview_ev)), preview_ev per frame in burst.csv; training data = hdr.R/G/B\",\n"
            "  \"color_format_id\": %u,\n  \"color_filter\": \"area mean %ux%u\",\n  \"color_and_depth_linear_pixel_type\": \"%s\",\n  \"z_raw_pixel_type\": \"float\",\n"
            "  \"depth_filter\": \"nearest-of-block: min depth.linear over %ux%u, Z raw from the same pixel\",\n  \"depth_timing\": \"same dispatch as colour\",\n"
            "  \"exr_channels\": [%s],\n  \"capture_channels\": %s,\n  \"compression\": \"%s\",\n  \"zip_level\": %d,\n"
            "  \"depth\": {\"source\": \"upscaler depth input\", \"format_id\": %u, \"reversed\": %d, \"upside_down\": 0, \"logarithmic\": 0, \"far_plane\": %g, \"camera_near\": %g, \"camera_far\": %g},\n"
            "  \"gpu_sync\": \"WriteBufferImmediate marker on the game command list\",\n  \"scene\": \"%s\",\n  \"note\": \"%s\",\n  \"create_flags\": %u,\n"
            "  \"mv\": {\"channels\": [\"mv.x\",\"mv.y\",\"mv.valid\"], \"extra_channels_with_CaptureMvExtraChannels_1\": [\"mv.count\",\"mv1.x\",\"mv1.y\"], \"pixel_type\": \"half\",\n"
            "         \"scale\": \"game MV * motionVectorScale / MV texture size * render size * CaptureMvMultiplier (%g), then / scale\", \"units\": \"pixels at capture resolution (this EXR)\",\n"
            "         \"mv\": \"ACCUMULATED over all upscaler dispatches since the previous SAVED frame (burst.csv mv_ref_frame, mv_span): position of pixel (x,y) in frame mv_ref_frame = (x + mv.x, y + mv.y); GPU backward chaining acc_t(p) = m_t(p) + acc_t-1(p + m_t(p)), bilinear, render res, block mean\",\n"
            "         \"mv.valid\": \"1 = chain stayed on screen for every composed frame, 0 = left the screen, game reset or missing MV in the span\",\n"
            "         \"mv1\": \"single-frame game MV at the block centre\", \"direction\": \"backward; +x right, +y down\",\n"
            "         \"source\": \"the MV the game passes to the upscaler (OpenNR plugin capture, no add-on)\", \"jitter\": \"as written by the game (not removed), burst.csv mvx_jitter_x/y\",\n"
            "         \"mv_ok\": \"frame > 0, game MV present for the whole span, no game reset in the span (no warp test in the plugin: Phase 2 script checks it offline)\"}\n}\n",
            kBuildTag, kBuildDate, JsonEsc(s.tag).c_str(), StampIso().c_str(), JsonEsc(ExeName()).c_str(), m.rendW, m.rendH, m.S, m.capW, m.capH, s.cfg.intervalMs,
            m.colFmt, m.S, m.S, s.cfg.half ? "half" : "float", m.S, m.S, chList.c_str(), chInfo.c_str(), s.cfg.zipLevel > 0 ? "zip" : "none", s.cfg.zipLevel,
            m.depFmt, (m.createFlags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) ? 1 : 0, m.farPlane, m.cNear, m.cFar, JsonEsc(s.cfg.scene).c_str(), JsonEsc(s.cfg.note).c_str(), m.createFlags, s.cfg.mvMul);
        fclose(f);
    }
    if (FILE* f = fopen((fs::path(s.dir) / "hdr.json").string().c_str(), "wb")) {
        fprintf(f, "{\n  \"hdr_capture\": 1,\n  \"source\": \"OpenNR plugin capture: the game colour the upscaler receives (render res, jittered, pre-tonemap, pre-UI, before the OpenNR net)\",\n"
                   "  \"channels\": [\"hdr.R\",\"hdr.G\",\"hdr.B\"],\n  \"filter\": \"area mean render res -> capture res\",\n"
                   "  \"units\": \"game linear scene colour incl. game pre-exposure (burst.csv hdr_pre_exposure); hdr_ev_valid=0 always (capture runs before/without the net) -> recompute offline\",\n"
                   "  \"hdr_ok\": \"1 = every saved frame (same dispatch as depth and MV)\"\n}\n");
        fclose(f);
    }
}
static std::string PoseDoneJson(const Session& s, long long bsum) {   // [posecap] pose / selection / throughput block of burst_done.json
    std::vector<float> r = s.selRes; std::sort(r.begin(), r.end());
    auto pc = [&](double q) { return r.empty() ? -1.f : r[std::min(r.size() - 1, size_t(q * r.size()))]; };
    int le05 = 0, le1 = 0; for (float v : r) { le05 += v <= 0.5f; le1 += v <= 1.0f; }
    const double dur = std::max(1.0, s.stopT - s.t0) / 1000.0;
    char b[1600];
    snprintf(b, sizeof b, "  \"pose\": {\"hook\": \"%s\", \"dispatches\": %llu, \"pose_ok\": %llu, \"pose_sl_eval\": %llu, \"pose_missing\": %llu},\n"
        "  \"selection\": {\"mode\": %d, \"mode_names\": \"0 interval, 1 pose selection, 2 dense-segment fallback\", \"ref_dir\": \"%s\", \"refs\": %zu, \"committed\": %llu, \"replaced_in_hold\": %llu, \"hold_dropped_ring_full\": %llu,"
        " \"prior_runs\": %d, \"prior_refs_matched\": %d, \"resid_px_median\": %.3f, \"resid_px_p90\": %.3f, \"resid_le_0_5\": %d, \"resid_le_1\": %d, \"max_px\": %.2f, \"pass_px\": %.2f, \"jitter_sign\": %.0f},\n"
        "  \"throughput\": {\"slots\": %d, \"max_inflight\": %d, \"write_mb_per_s\": %.1f, \"frames_per_s\": %.2f, \"zip_level\": %d}\n",
        JsonEsc(slpose::g_hookMsg).c_str(), (unsigned long long)s.disp, (unsigned long long)s.poseOk, (unsigned long long)s.poseEval, (unsigned long long)s.poseNone,
        s.selMode, JsonEsc(s.refDir).c_str(), s.refs.size(), (unsigned long long)s.committed, (unsigned long long)s.replaced, (unsigned long long)s.holdDrop,
        s.priorRuns, s.priorMatched, pc(0.5), pc(0.9), le05, le1, s.cfg.selMaxPx, s.cfg.selPassPx, s.cfg.jitSign,
        g_gpu ? g_gpu->nSlots : 0, s.maxInflight, bsum / 1e6 / dur, g_saved.load() / dur, s.cfg.zipLevel);
    return b;
}
static void WriteDoneJson(Session& s) {
    s.freeEnd = DiskFreeGB(s.dir);
    float wmean = 0; size_t wn = 0; long long bsum = 0;
    { std::lock_guard<std::mutex> l(g_wsMx); for (float v : g_wsWrite) wmean += v; wn = g_wsWrite.size(); for (auto b : g_wsBytes) bsum += b; }
    if (FILE* f = fopen((fs::path(s.dir) / "burst_done.json").string().c_str(), "wb")) {
        fprintf(f, "{\n  \"frames_requested\": %d,\n  \"saved\": %d,\n  \"dropped_ring_full\": %d,\n  \"no_depth\": %d,\n  \"write_failed\": %d,\n  \"bytes\": %lld,\n"
                   "  \"duration_ms\": %.1f,\n  \"hdr_saved\": %d,\n  \"hdr_stale_or_missing\": 0,\n  \"mv_check_skipped\": 0,\n  \"workers\": %d,\n  \"slots\": %d,\n"
                   "  \"disk_free_gb_start\": %.2f,\n  \"disk_free_gb_end\": %.2f,\n  \"first_drop_s\": %.2f,\n  \"first_drop_gb_written\": %.3f,\n  \"disk_stop\": %d,\n"
                   "  \"ram_stop\": %d,\n  \"render_size_stop\": %d,\n  \"no_input_dispatches\": %d,\n  \"presents\": %llu,\n"
                   "  \"mv_source\": \"openNR_plugin\",\n  \"writer\": {\"name\": \"OpenNR plugin %s\", \"write_ms_mean\": %.1f, \"mb_per_exr\": %.2f},\n%s}\n",
                s.nextFrame, g_saved.load(), g_dropped.load(), g_nodepth.load(), g_failed.load(), g_bytes.load(), s.stopT - s.t0, g_saved.load(), (int)g_workers.size(), g_gpu ? g_gpu->nSlots : 0,
                s.freeStart, s.freeEnd, s.firstDropT < 0 ? -1.0 : s.firstDropT / 1000.0, s.firstDropGB, s.diskStop ? 1 : 0, s.ramStop ? 1 : 0, s.sizeStop ? 1 : 0, g_noInput.load(),
                (unsigned long long)s.presents, kBuildTag, wn ? wmean / wn : 0.f, wn ? bsum / 1e6 / wn : 0.0, PoseDoneJson(s, bsum).c_str());
        fclose(f);
    }
}
static bool StartBurst(uint32_t rendW, uint32_t rendH) {
    Cfg c = GetCfg();
    const fs::path sd = SessionDir(c);
    std::error_code ec; fs::create_directories(sd, ec);
    const double fg = DiskFreeGB(sd);
    if (fg >= 0 && fg < kMinFreeGB) { char b[160]; snprintf(b, sizeof b, "burst NOT started: capture disk almost full (%.1f GB free < %.0f GB)", fg, kMinFreeGB); SetStatus(b); return false; }
    const double rf = RamFreeGB();
    if (rf >= 0 && rf < kMinFreeRamGB) { char b[160]; snprintf(b, sizeof b, "burst NOT started: free RAM %.1f GB < %.0f GB", rf, kMinFreeRamGB); SetStatus(b); return false; }
    Session s; s.kind = 0; s.cfg = c; s.tag = kTagDef[std::clamp(c.burstTag, 0, 2)];
    s.dir = (sd / ("burst_" + s.tag + "_" + StampCompact())).string(); fs::create_directories(s.dir, ec);
    s.csv = fopen((fs::path(s.dir) / "burst.csv").string().c_str(), "wb");
    if (!s.csv) { SetStatus("burst: cannot create " + s.dir); return false; }
    fputs(kCsvHeader, s.csv); fflush(s.csv);
    s.t0 = NowMs(); s.nextMs = 0; s.freeStart = fg; s.rendW = rendW; s.rendH = rendH;
    g_saved = 0; g_dropped = 0; g_failed = 0; g_nodepth = 0; g_noInput = 0; g_bytes = 0;
    { std::lock_guard<std::mutex> l(g_csvMx); g_csvPend.clear(); g_csvNext = 0; }
    { std::lock_guard<std::mutex> l(g_wsMx); g_wsWrite.clear(); g_wsProc.clear(); g_wsBytes.clear(); }
    // [posecap] selection setup: every non-PT burst looks for a PT reference run (CapturePoseRef)
    if (c.burstTag != 2 && c.poseRef[0]) {
        fs::path rp; std::error_code e2;
        if (_stricmp(c.poseRef, "auto") == 0) {
            std::vector<fs::path> cand; for (auto& d : fs::directory_iterator(sd, e2)) if (d.is_directory() && d.path().filename().string().rfind("burst_pt_on_", 0) == 0) cand.push_back(d.path());
            std::sort(cand.rbegin(), cand.rend());
            for (auto& d : cand) { std::vector<RefPose> t; if (LoadRefCsv(d / "burst.csv", t) >= 10) { rp = d; s.refs = std::move(t); break; } }
        } else { rp = fs::path(c.poseRef); if (fs::is_regular_file(rp, e2)) rp = rp.parent_path(); LoadRefCsv(rp / "burst.csv", s.refs); }
        s.refDir = rp.string();
        if (s.refs.size() >= 10) {
            s.selMode = 1; s.bestDone.assign(s.refs.size(), 1e9f);
            std::map<int, int> byFrame; for (int i = 0; i < (int)s.refs.size(); i++) byFrame[s.refs[i].frame] = i;
            if (c.multiRun) for (auto& d : fs::directory_iterator(sd, e2)) {   // earlier raster runs against the same reference: only improvements are saved
                if (!d.is_directory() || d.path() == fs::path(s.dir)) continue;
                std::ifstream pr(d.path() / "pose_ref.txt"); std::string ref; if (!pr || !std::getline(pr, ref) || ref != s.refDir) continue;
                std::ifstream f(d.path() / "burst.csv"); std::string line; if (!std::getline(f, line)) continue;
                const auto hd = SplitCsv(line); int iR = -1, iT = -1; for (int i = 0; i < (int)hd.size(); i++) { if (hd[i] == "sel_ref_frame") iR = i; if (hd[i] == "sel_resid_px") iT = i; }
                if (iR < 0 || iT < 0) continue; s.priorRuns++;
                while (std::getline(f, line)) { const auto v = SplitCsv(line); if ((int)v.size() <= std::max(iR, iT)) continue; auto it = byFrame.find(atoi(v[iR].c_str())); if (it == byFrame.end()) continue;
                    const float t = (float)atof(v[iT].c_str()); if (t >= 0.f && t < s.bestDone[it->second]) s.bestDone[it->second] = t; }
            }
            for (float v : s.bestDone) s.priorMatched += v < 1e8f;
            if (FILE* f = fopen((fs::path(s.dir) / "pose_ref.txt").string().c_str(), "wb")) { fputs(s.refDir.c_str(), f); fputs("\n", f); fclose(f); }
        } else { s.selMode = 2; s.refs.clear(); }
        char b[400]; snprintf(b, sizeof b, "pose selection: %s, ref %s (%zu refs), prior runs %d (%d refs already matched)", s.selMode == 1 ? "ON" : "NO REFERENCE -> dense segments", s.refDir.empty() ? "-" : s.refDir.c_str(), s.refs.size(), s.priorRuns, s.priorMatched);
        Log("capture: %s", b);
    }
    // ring size vs RAM guard: readback ring = slots x render px x 24 B / scale^2
    {
        const double ringGB = double(c.slots) * rendW * rendH * 24.0 / double(c.scale * c.scale) / 1073741824.0;
        if (rf >= 0 && rf - ringGB < kMinFreeRamGB + 1.0) { const int fit = std::max(8, int(c.slots * std::max(0.0, rf - kMinFreeRamGB - 1.0) / std::max(ringGB, 1e-6))); Log("capture: ring %d -> %d slots (free RAM %.1f GB)", c.slots, fit, rf); s.cfg.slots = fit; }
    }
    g_refsN = (int)s.refs.size();
    g_s = s;
    StartWorkers(c.workers);
    { std::lock_guard<std::mutex> l(g_lastMx); g_lastDir = s.dir; }
    g_recording = true; g_busy = true;
    SetStatus("burst REC " + s.tag + (s.selMode == 1 ? " (POSE SELECTION)" : s.selMode == 2 ? " (NO POSE REF: dense segments)" : "") + " -> " + s.dir);
    return true;
}
static void WriteBurstJson(const Session& s, const Meta& m);
// [posecap] commit the held selection candidate: it becomes the next saved frame; chain B (started right after it) becomes chain A
static void CommitHold(Session& S, Gpu* g) {
    if (!S.holdOn || !g) return;
    Slot& s = g->slots[S.holdSlot]; Meta& m = s.m;
    m.frame = S.nextFrame; m.accRef = S.lastSaved; m.seq = S.seqPush++;
    if (S.nextFrame == 0) WriteBurstJson(S, m);
    S.lastSaved = S.nextFrame; S.nextFrame++;
    S.bestDone[S.holdRef] = S.holdTot; S.committed++; S.selRes.push_back(S.holdTot); S.lastRes = S.holdTot; S.lastRef = S.refs[S.holdRef].frame;
    s.state = S_PENDING;   // the service loop hands it to a writer once the GPU marker passed m.cf
    std::swap(g->acc[0], g->accB[0]); std::swap(g->acc[1], g->accB[1]); std::swap(g->cur, g->curB);
    std::swap(S.accReset, S.accResetB); std::swap(S.accSpan, S.accSpanB); std::swap(S.accResets, S.accResetsB); std::swap(S.accNoMv, S.accNoMvB);
    S.accResetB = true; S.holdOn = false; S.holdSlot = -1; S.holdRef = -1; S.holdFrames = 0; S.holdTot = S.holdCam = 1e9f;
}
static void BeginStop(const char* why) {
    if (g_s.kind != 0 || g_s.stopping) return;
    if (g_s.holdOn) CommitHold(g_s, g_gpu.get());
    g_s.stopping = true; g_s.stopT = NowMs(); g_recording = false;
    SetStatus(std::string("burst stopping (") + why + "), flushing writes ...");
}
static void FinishIfDone() {   // dispatch thread
    if (g_s.kind == 0 && g_s.stopping && g_inflight.load() == 0) {
        StopWorkers();
        { std::lock_guard<std::mutex> l(g_csvMx); for (auto& kv : g_csvPend) if (g_s.csv) fputs(kv.second.c_str(), g_s.csv); g_csvPend.clear(); }
        if (g_s.csv) { fclose(g_s.csv); g_s.csv = nullptr; }
        WriteDoneJson(g_s);
        char b[400]; snprintf(b, sizeof b, "burst done: %d saved, %d dropped, %d no depth, %d failed, %.1f MB -> %s%s%s%s",
            g_saved.load(), g_dropped.load(), g_nodepth.load(), g_failed.load(), g_bytes.load() / 1e6, g_s.dir.c_str(),
            g_s.diskStop ? " (DISK GUARD STOP)" : "", g_s.ramStop ? " (RAM GUARD STOP)" : "", g_s.sizeStop ? " (render size changed)" : "");
        SetStatus(b); g_lastSummary = b;
        g_s = Session{}; g_busy = false;
    }
    if (g_s.kind == 1 && g_s.stopping && g_inflight.load() == 0) { StopWorkers(); g_s = Session{}; g_busy = false; }
}

// Called from ffxDispatch on the game's command list, before the net. Returns nothing; never fails the dispatch.
static void OnDispatch(ID3D12GraphicsCommandList* cl, ID3D12Device* dev, const ffxDispatchDescUpscale* u, ID3D12Resource* color, ID3D12Resource* depth, ID3D12Resource* mv,
                       uint32_t rendW, uint32_t rendH, uint32_t mvW, uint32_t mvH, uint32_t dispW, uint32_t dispH, uint32_t createFlags, uint32_t f, const Settings& st, bool netWillRun) {
    std::lock_guard<std::mutex> gl(g_gpuMx);
    slpose::Install([](const char* m) { Log("capture: %s", m); });   // [posecap] idempotent (smoke harness has no OptiScaler Init)
    const double now = NowMs();
    const uint32_t cf = ++g_cf;
    // [capch] RR G-buffer handed over by OpenNR_dlssd.dll right before this ffxDispatch (same thread, same eval). Always consumed, so a later
    // plain upscaler dispatch never sees stale RR textures.
    OpenNRCapGb gbIn{}; bool gbHave = false;
    { std::lock_guard<std::mutex> l(g_gbMx); if (g_gbTid == GetCurrentThreadId() && GetTickCount64() - g_gbTick < 1000) { gbIn = g_gbPend; gbHave = true; } g_gbTid = 0; g_gbPend = OpenNRCapGb{}; }
    // completion marker (MARKER_OUT: written after all preceding work of this command list). Written on every dispatch while
    // anything is pending, so readbacks finish even after the session stopped recording.
    struct MarkGuard { ID3D12GraphicsCommandList* cl; uint32_t cf; ~MarkGuard() {
        Gpu* g = g_gpu.get();
        if (!g || !g->ok || !g->markerPtr || (g_s.kind == -1 && g_inflight.load() == 0)) return;
        ComPtr<ID3D12GraphicsCommandList2> cl2;
        if (SUCCEEDED(cl->QueryInterface(IID_PPV_ARGS(&cl2)))) {
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER wp{ g->marker->GetGPUVirtualAddress(), cf };
            D3D12_WRITEBUFFERIMMEDIATE_MODE md = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
            cl2->WriteBufferImmediate(1, &wp, &md);
        } else if (!g->cl2Warned) { g->cl2Warned = true; Log("capture: no ID3D12GraphicsCommandList2 -> readback after 4 dispatches (no marker)"); }
    } } markGuard{ cl, cf };
    // service: completed readbacks -> workers
    if (g_gpu && g_gpu->ok) {
        Gpu* g = g_gpu.get();
        for (int i = 0; i < g->nSlots; i++) {
            Slot& s = g->slots[i];
            if (s.state.load() != S_PENDING) continue;
            const bool done = g->markerPtr && g->markerPtr[0] >= s.m.cf && g->markerPtr[0] != 0;
            if (done || (g->cl2Warned && g_cf >= s.m.cf + 4)) { s.state = S_READY; { std::lock_guard<std::mutex> l(g_qMx); g_q.push_back(i); } g_qCv.notify_one(); }
        }
    }
    FinishIfDone();
    // requests
    if (now >= g_reqAt.load()) {
        const int rb = g_reqBurst.exchange(0);
        if (rb) {
            const bool on = g_s.kind == 0 && !g_s.stopping;
            if ((rb == 1 || rb == 3) && !on && g_s.kind == -1) StartBurst(rendW, rendH);
            else if ((rb == 2 || rb == 3) && on) BeginStop("user");
            else if (g_s.kind != -1) SetStatus("busy: previous capture still writing");
        }
        const int rp = g_reqPair.exchange(0);
        if (rp && g_s.kind == -1) {
            Cfg c = GetCfg(); InitPairId(c);
            const double rf = RamFreeGB(), fg = DiskFreeGB(SessionDir(c));
            if (fg >= 0 && fg < kMinFreeGB) SetStatus("pair NOT captured: disk almost full");
            else if (rf >= 0 && rf < kMinFreeRamGB) SetStatus("pair NOT captured: free RAM < 4 GB");
            else {
                Session s; s.kind = 1; s.cfg = c; s.pairTag = std::clamp(rp - 1, 0, 2); s.pairId = g_pairId.load(); s.pairDone = 0; s.rendW = rendW; s.rendH = rendH; s.t0 = now;
                g_s = s; StartWorkers(1); g_recording = true; g_busy = true;
                char b[96]; snprintf(b, sizeof b, "capturing pair_%05d_%s (%d frames) ...", s.pairId, kTagDef[s.pairTag], std::max(1, c.avgFrames)); SetStatus(b);
            }
        } else if (rp) SetStatus("busy: burst running / writing");
    }
    if (g_s.kind == -1 || (g_s.kind == 0 && g_s.stopping) || (g_s.kind == 1 && g_s.stopping)) return;
    Session& S = g_s;
    S.presents++;
    if (!color || !depth) { g_noInput++; S.accNoMv = true; return; }
    if (rendW != S.rendW || rendH != S.rendH) { if (S.kind == 0) { S.sizeStop = true; BeginStop("render size changed"); } else { S.stopping = true; g_recording = false; SetStatus("pair aborted: render size changed"); } return; }
    // guards (every 2 s)
    if (S.kind == 0 && now - S.diskT > 2000.0) {
        S.diskT = now; const double fg = DiskFreeGB(S.dir), rf = RamFreeGB();
        if (fg >= 0 && fg < kMinFreeGB) { S.diskStop = true; BeginStop("disk guard"); return; }
        if (rf >= 0 && rf < kMinFreeRamGB) { S.ramStop = true; BeginStop("RAM guard"); return; }
    }
    // GPU objects
    if (!g_gpu || g_gpu->dev != dev) {
        if (g_gpu && g_inflight.load() > 0) return;
        g_gpu = std::make_unique<Gpu>(); g_gpu->dev = dev; g_gpu->ok = CreatePipelines(g_gpu.get());
        Log("capture: GPU init %s", g_gpu->ok ? "ok" : "FAILED");
    }
    Gpu* g = g_gpu.get();
    if (!g->ok) { SetStatus("capture GPU init failed (see OpenNR.log)"); S.kind == 0 ? BeginStop("gpu init") : (void)(S.stopping = true); g_recording = false; return; }
    const uint32_t Sc = S.kind == 1 ? 1u : (uint32_t)std::clamp(S.cfg.scale, 1, 8);
    // [capch] what the game supplies on THIS dispatch (G-buffer slots t0..t7 of CSCapGb) and the channel set of the run (fixed on its first frame)
    ID3D12Resource* gbr[8] = { gbHave ? (ID3D12Resource*)gbIn.diffuse : nullptr, gbHave ? (ID3D12Resource*)gbIn.specular : nullptr, gbHave ? (ID3D12Resource*)gbIn.normals : nullptr,
                               gbHave ? (ID3D12Resource*)gbIn.roughness : nullptr, gbHave ? (ID3D12Resource*)gbIn.hitDist : nullptr,
                               (ID3D12Resource*)u->reactive.resource, (ID3D12Resource*)u->transparencyAndComposition.resource, (ID3D12Resource*)u->exposure.resource };
    for (auto*& r : gbr) if (r && !GbReadable(r)) r = nullptr;
    const int roughMode = (!gbr[3] && gbr[2] && gbHave && gbIn.roughMode == 1) ? 1 : 0;
    uint32_t gbAvail = 0; for (int i = 0; i < 8; i++) if (gbr[i]) gbAvail |= 1u << i;
    if (roughMode) gbAvail |= GB_RGH;
    uint32_t avail = (1u << CH_COLOR) | (1u << CH_DEPTH) | (mv ? (1u << CH_MV) : 0u);
    for (int i = 0; i < 8; i++) if (gbAvail & (1u << i)) avail |= 1u << kGbCh[i];
    if (!S.chFixed) {
        S.chMask = CfgChMask(S.cfg) & avail;
        if (!S.chMask) S.chMask = 1u << CH_COLOR;   // never an empty EXR
        S.gbBits = 0; for (int i = 0; i < 8; i++) if (S.chMask & (1u << kGbCh[i])) S.gbBits |= 1u << i;
        if (S.gbBits && !g->gbOk) { Log("capture: G-buffer pack pipeline unavailable -> G-buffer channels skipped"); for (int i = 0; i < 8; i++) S.chMask &= ~(1u << kGbCh[i]); S.gbBits = 0; }
        S.chFixed = true;
        Log("capture: channels selected 0x%X, supplied 0x%X, recorded 0x%X (G-buffer pack 0x%X, rough mode %d, RR report %s)", CfgChMask(S.cfg), avail, S.chMask, S.gbBits, roughMode, gbHave ? "yes" : "no");
    }
    if (!EnsureSize(g, rendW, rendH, Sc, S.cfg.slots, S.gbBits != 0)) { if (g->w == 0) { SetStatus("capture buffers failed"); if (S.kind == 0) BeginStop("buffers"); else { S.stopping = true; g_recording = false; } } return; }
    // constants
    struct { uint32_t rendW, rendH, mvW, mvH; float mvSX, mvSY, mul, farPlane; uint32_t flags, capW, capH, S, avgN, frameId, pad0, pad1; } P{};
    P.rendW = rendW; P.rendH = rendH; P.mvW = mvW ? mvW : rendW; P.mvH = mvH ? mvH : rendH;
    P.mvSX = u->motionVectorScale.x / float(P.mvW); P.mvSY = u->motionVectorScale.y / float(P.mvH); P.mul = S.cfg.mvMul; P.farPlane = st.farPlane;
    P.capW = g->capW; P.capH = g->capH; P.S = Sc; P.avgN = (uint32_t)std::max(1, S.cfg.avgFrames); P.frameId = f;
    const uint32_t base = (createFlags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) ? 1u : 0u;
    // descriptors
    const uint32_t e = (g->ring++ % kHeapRing) * 3;
    auto cpu = g->heap->GetCPUDescriptorHandleForHeapStart(); cpu.ptr += SIZE_T(e) * g->incr;
    auto gpu = g->heap->GetGPUDescriptorHandleForHeapStart(); gpu.ptr += UINT64(e) * g->incr;
    auto at = [&](uint32_t i) { auto h = cpu; h.ptr += SIZE_T(i) * g->incr; return h; };
    Srv(dev, color, at(0)); Srv(dev, depth, at(1));
    if (mv) Srv(dev, mv, at(2)); else { D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Texture2D.MipLevels = 1; v.Format = DXGI_FORMAT_R16G16_FLOAT; dev->CreateShaderResourceView(nullptr, &v, at(2)); }
    ID3D12DescriptorHeap* hs[] = { g->heap.Get() };
    cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(g->rs.Get()); cl->SetComputeRootDescriptorTable(1, gpu);
    ID3D12Resource* allAcc[6] = { g->acc[0].Get(), g->acc[1].Get(), g->accB[0].Get(), g->accB[1].Get(), g->sum.Get(), g->out.Get() };
    for (ID3D12Resource* r : allAcc) Trans(cl, r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cl->SetComputeRootUnorderedAccessView(4, g->sum->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(5, g->out->GetGPUVirtualAddress());
    auto uavB = [&]() { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b.UAV.pResource = nullptr; cl->ResourceBarrier(1, &b); };
    const bool haveMv = mv != nullptr;
    // 1) MV accumulation, chain A (since the previous SAVED frame) on every dispatch of the session
    cl->SetComputeRootUnorderedAccessView(2, g->acc[g->cur]->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(3, g->acc[1 - g->cur]->GetGPUVirtualAddress());
    P.flags = base | (S.accReset ? 2u : 0u) | ((u->reset || !haveMv) ? 4u : 0u) | (haveMv ? 32u : 0u);
    if (S.accReset) { S.accSpan = 0; S.accResets = 0; S.accNoMv = false; S.accReset = false; }
    S.accSpan++; if (u->reset) S.accResets++; if (!haveMv) S.accNoMv = true;
    cl->SetComputeRoot32BitConstants(0, 16, &P, 0); cl->SetPipelineState(g->psoAcc.Get());
    cl->Dispatch((rendW + 7) / 8, (rendH + 7) / 8, 1);
    bool accumA = true, accumB = false;
    // [posecap] chain B (since the held candidate) while a candidate is held: becomes chain A when the candidate is committed
    if (S.kind == 0 && S.holdOn) {
        cl->SetComputeRootUnorderedAccessView(2, g->accB[g->curB]->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(3, g->accB[1 - g->curB]->GetGPUVirtualAddress());
        P.flags = base | (S.accResetB ? 2u : 0u) | ((u->reset || !haveMv) ? 4u : 0u) | (haveMv ? 32u : 0u);
        if (S.accResetB) { S.accSpanB = 0; S.accResetsB = 0; S.accNoMvB = false; S.accResetB = false; }
        S.accSpanB++; if (u->reset) S.accResetsB++; if (!haveMv) S.accNoMvB = true;
        cl->SetComputeRoot32BitConstants(0, 16, &P, 0);
        cl->Dispatch((rendW + 7) / 8, (rendH + 7) / 8, 1);
        accumB = true;
    }
    uavB();
    // [posecap] camera pose of THIS dispatch (Streamline constants of its own frame token when called inside slEvaluateFeature)
    const slpose::DispatchPose dp = slpose::ForDispatch();
    const bool poseOk = dp.p.ok; g_lastPoseSrc = dp.src;
    float cfx = 0, cfy = 0, cR[3], cU[3], cF[3];
    if (poseOk) { ProjFocal(dp.p, rendW, rendH, u->cameraFovAngleVertical, cfx, cfy); memcpy(cR, dp.p.right, 12); memcpy(cU, dp.p.up, 12); memcpy(cF, dp.p.fwd, 12); Norm3(cR); Norm3(cU); Norm3(cF); }
    if (S.kind == 0) { S.disp++; if (poseOk) { S.poseOk++; if (!strcmp(dp.src, "sl_eval")) S.poseEval++; } else S.poseNone++; }
    // 2) decide whether this dispatch is saved. action: 0 none, 1 save now (interval / dense / pair), 2 start a held candidate, 3 replace the held candidate
    int action = 0, newRef = -1, frameSelMode = S.selMode; Resid newRes;
    if (S.kind == 0) {
        const double t = now - S.t0;
        if (S.selMode == 1 && poseOk) {
            const float js = S.cfg.jitSign, jx = u->jitterOffset.x, jy = u->jitterOffset.y;
            auto resid = [&](int k) { return PoseResid(S.refs[k], dp.p.pos, cR, cU, cF, cfx, cfy, jx, jy, rendW, rendH, js); };
            // nearest reference: cheap pre-score (translation at the near depth + view-direction angle), full residual for the best 6
            std::vector<std::pair<float, int>> pre; pre.reserve(S.refs.size());
            for (int k = 0; k < (int)S.refs.size(); k++) { const RefPose& r = S.refs[k]; float d[3] = { r.pos[0] - dp.p.pos[0], r.pos[1] - dp.p.pos[1], r.pos[2] - dp.p.pos[2] };
                const float ang = std::acos(std::clamp(Dot3(r.F, cF), -1.f, 1.f)); pre.push_back({ std::sqrt(Dot3(d, d)) * cfy / std::max(r.dNear > 0.f ? r.dNear : 2.f, 0.5f) + ang * cfy, k }); }
            const size_t nb = std::min<size_t>(6, pre.size()); std::partial_sort(pre.begin(), pre.begin() + nb, pre.end());
            int kb = -1; Resid rb; for (size_t i = 0; i < nb; i++) { const Resid r = resid(pre[i].second); if (r.tot < rb.tot) { rb = r; kb = pre[i].second; } }
            bool commitNow = false;
            if (S.holdOn) {
                S.holdFrames++;
                const Resid rh = resid(S.holdRef);
                if (rh.tot + 0.005f < S.holdTot) { action = 3; newRef = S.holdRef; newRes = rh; }
                else if (rh.cam > S.holdCam + S.cfg.selPassPx || S.holdFrames > 240 ||
                         (kb >= 0 && kb != S.holdRef && rb.tot + 0.005f < rh.tot && rb.tot <= S.cfg.selMaxPx && rb.tot + 0.005f < S.bestDone[kb])) commitNow = true;
            }
            if (commitNow) CommitHold(S, g);
            if (!S.holdOn && kb >= 0 && rb.tot <= S.cfg.selMaxPx && rb.tot + 0.005f < S.bestDone[kb]) { action = 2; newRef = kb; newRes = rb; }
            if (commitNow) std::swap(accumA, accumB);   // buffers swapped together with the chain roles
        } else if (S.selMode != 0) {   // selection requested but no reference / no pose on this frame: dense segments (CaptureDenseSegFrames every interval)
            frameSelMode = 2;
            if (S.holdOn) { CommitHold(S, g); std::swap(accumA, accumB); }
            if (t >= S.nextMs) { S.segLeft = std::max(1, S.cfg.denseSeg); S.nextMs += S.cfg.intervalMs; if (S.nextMs < t) S.nextMs = t + S.cfg.intervalMs; }
            if (S.segLeft > 0) { S.segLeft--; action = 1; }
        } else if (t >= S.nextMs) { action = 1; S.nextMs += S.cfg.intervalMs; if (S.nextMs < t) S.nextMs = t + S.cfg.intervalMs; }
    } else {
        P.flags = base | (S.pairDone == 0 ? 16u : 0u) | (haveMv ? 32u : 0u);
        cl->SetComputeRoot32BitConstants(0, 16, &P, 0); cl->SetPipelineState(g->psoSum.Get());
        cl->Dispatch((rendW + 7) / 8, (rendH + 7) / 8, 1);
        uavB();
        S.pairDone++;
        if (S.pairDone >= (int)P.avgN) action = 1;
    }
    int slot = -1;
    if (action == 3) slot = S.holdSlot;
    else if (action == 1 || action == 2) {
        for (int i = 0; i < g->nSlots; i++) if (g->slots[i].state.load() == S_FREE) { slot = i; break; }
        if (slot < 0) {
            if (S.kind == 0) { g_dropped++; if (action == 2) S.holdDrop++; if (S.firstDropT < 0) { S.firstDropT = now - S.t0; S.firstDropGB = g_bytes.load() / 1073741824.0; } if (action == 1) S.nextFrame++; }
            else S.pairDone--;   // pair: retry next dispatch
        }
    }
    if (slot >= 0) {
        cl->SetComputeRootUnorderedAccessView(3, g->acc[1 - g->cur]->GetGPUVirtualAddress());   // chain A of this frame (after a possible commit swap)
        P.flags = base | (S.kind == 1 ? 8u : 0u) | (haveMv ? 32u : 0u);
        cl->SetComputeRoot32BitConstants(0, 16, &P, 0); cl->SetPipelineState(g->psoOut.Get());
        cl->Dispatch((g->capW + 7) / 8, (g->capH + 7) / 8, 1);
        uavB();
        Slot& s = g->slots[slot];
        Trans(cl, g->out.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cl->CopyBufferRegion(s.rb.Get(), 0, g->out.Get(), 0, g->obBase);
        Trans(cl, g->out.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const bool gbPass = S.gbBits && g->gb && g->outGb;
        if (gbPass) {   // [capch] G-buffer pack at full render res (1:1, CaptureScale 1), read straight from the game textures (SRV state, like the stub's own passes)
            const uint32_t frameGb = S.gbBits & gbAvail;
            const uint32_t ge = 3 * kHeapRing + (e / 3) * 8;
            auto c0 = g->heap->GetCPUDescriptorHandleForHeapStart(); auto g0 = g->heap->GetGPUDescriptorHandleForHeapStart();
            for (uint32_t i = 0; i < 8; i++) { auto h = c0; h.ptr += SIZE_T(ge + i) * g->incr; GbSrv(dev, (frameGb & (1u << i)) ? gbr[i] : nullptr, h); }
            g0.ptr += UINT64(ge) * g->incr;
            struct { uint32_t rendW, rendH, capW, capH, S, mask, roughMode, pad[9]; } G{};
            G.rendW = rendW; G.rendH = rendH; G.capW = g->capW; G.capH = g->capH; G.S = Sc; G.mask = frameGb; G.roughMode = roughMode;
            cl->SetComputeRootSignature(g->rsGb.Get()); cl->SetComputeRoot32BitConstants(0, 16, &G, 0); cl->SetComputeRootDescriptorTable(1, g0);
            Trans(cl, g->outGb.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cl->SetComputeRootUnorderedAccessView(2, g->outGb->GetGPUVirtualAddress()); cl->SetPipelineState(g->psoGb.Get());
            cl->Dispatch((g->capW + 7) / 8, (g->capH + 7) / 8, 1);
            uavB();
            Trans(cl, g->outGb.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cl->CopyBufferRegion(s.rb.Get(), g->obBase, g->outGb.Get(), 0, g->obGb);
            Trans(cl, g->outGb.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            cl->SetComputeRootSignature(g->rs.Get());   // back to the base capture signature for anything after this
        }
        Meta& m = s.m; m = Meta{};
        m.kind = S.kind; m.frame = (S.kind == 0 && action == 1) ? S.nextFrame : (action >= 2 ? -1 : 0); m.tMs = now - S.t0; m.present = S.presents; m.f = f; m.cf = cf;
        m.accRef = S.lastSaved; m.accSpan = S.accSpan; m.accResets = S.accResets; m.accNoMv = S.accNoMv;
        m.rendW = rendW; m.rendH = rendH; m.dispW = dispW; m.dispH = dispH; m.mvW = P.mvW; m.mvH = P.mvH; m.capW = g->capW; m.capH = g->capH; m.S = Sc;
        m.mvScaleX = u->motionVectorScale.x; m.mvScaleY = u->motionVectorScale.y; m.jitX = u->jitterOffset.x; m.jitY = u->jitterOffset.y; m.dt = u->frameTimeDelta;
        m.cNear = u->cameraNear; m.cFar = u->cameraFar; m.fovY = u->cameraFovAngleVertical; m.preExp = u->preExposure; m.mul = S.cfg.mvMul; m.farPlane = st.farPlane;
        m.createFlags = createFlags; m.mvFmt = mv ? (uint32_t)mv->GetDesc().Format : 0; m.mvState = u->motionVectors.state; m.colFmt = (uint32_t)color->GetDesc().Format; m.depFmt = (uint32_t)depth->GetDesc().Format;
        m.haveMv = haveMv && S.accSpan > 0; m.netRun = netWillRun; m.tonemap = st.tonemap; m.expMul = st.exposure;
        m.pairTag = S.pairTag; m.pairId = S.pairId; m.avgN = (int)P.avgN;
        m.pose = dp; m.projFx = cfx; m.projFy = cfy; m.selMode = frameSelMode; m.dispIdx = S.presents;
        m.chMask = S.chMask; m.chMiss = S.chMask & ~avail; m.gbBits = gbPass ? S.gbBits : 0; m.roughMode = roughMode;   // [capch]
        for (int i = 0; i < 8; i++) m.gbFmt[i] = gbr[i] ? (uint32_t)gbr[i]->GetDesc().Format : 0u;
        if (!gbPass) for (int i = 0; i < 8; i++) m.chMask &= ~(1u << kGbCh[i]);
        if (action >= 2) { m.selRef = S.refs[newRef].frame; m.selTot = newRes.tot; m.selCam = newRes.cam; }
        s.tRec = now;
        if (action == 1) {
            m.seq = S.seqPush++; s.state = S_PENDING; g_inflight++;
            if (S.kind == 0) {
                if (S.nextFrame == 0) WriteBurstJson(S, m);
                S.lastSaved = S.nextFrame; S.nextFrame++; S.accReset = true;
            } else { S.stopping = true; g_recording = false; }
        } else {   // held candidate: not written until committed; chain B restarts right after it
            if (action == 2) { s.state = S_HOLD; g_inflight++; S.holdOn = true; S.holdSlot = slot; S.holdRef = newRef; S.holdFrames = 0; } else S.replaced++;
            S.holdTot = newRes.tot; S.holdCam = newRes.cam; S.accResetB = true;
        }
    }
    if (S.kind == 0) S.maxInflight = std::max(S.maxInflight, g_inflight.load());
    for (ID3D12Resource* r : allAcc) Trans(cl, r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    if (accumA) g->cur = 1 - g->cur;
    if (accumB) g->curB = 1 - g->curB;
}
// OSD line drawn by the existing status-text pass (after the upscaler, never captured)
static bool OsdActive() { return GetCfg().osd && g_busy.load(); }
static std::string OsdText() {
    if (g_s.kind == 0 && !g_s.stopping) {
        char b[200]; const char* ps = g_lastPoseSrc.load(); const bool pok = ps && strncmp(ps, "sl_", 3) == 0 && strcmp(ps, "sl_invalid") != 0;
        if (g_s.selMode == 1) snprintf(b, sizeof b, "REC %s SEL %llu/%zu ref  last %.2f px  %d saved  %d drop  ring %d  %.0f s%s", g_s.tag.c_str(), (unsigned long long)g_s.committed, (size_t)g_refsN.load(), g_s.lastRes, g_saved.load(), g_dropped.load(), g_inflight.load(), (NowMs() - g_s.t0) / 1000.0, pok ? "" : "  NO POSE");
        else snprintf(b, sizeof b, "REC %s%s  %d saved  %d drop  ring %d  %.0f s  %s", g_s.tag.c_str(), g_s.selMode == 2 ? " NO REF" : "", g_saved.load(), g_dropped.load(), g_inflight.load(), (NowMs() - g_s.t0) / 1000.0, pok ? "POSE ok" : "NO POSE");
        return b;
    }
    if (g_s.kind == 1) { char b[96]; snprintf(b, sizeof b, "PAIR %s #%d", kTagDef[g_s.pairTag], g_s.pairId); return b; }
    return "CAPTURE writing ...";
}

// ------------------------------------------------------------------ hotkey thread
static std::thread g_hkThread; static std::atomic<bool> g_hkRun{ false };
static void Request(int act, bool delayed) {
    const double at = delayed ? NowMs() + 1000.0 * GetCfg().startDelayS : 0.0;
    switch (act) {
    case A_PAIR0: case A_PAIR1: case A_PAIR2: g_reqAt = at; g_reqPair = act - A_PAIR0 + 1; break;
    case A_NEXT: { Cfg c = GetCfg(); InitPairId(c); g_pairId++; char b[64]; snprintf(b, sizeof b, "next pair: pair_%05d", g_pairId.load()); SetStatus(b); break; }
    case A_BURST: g_reqAt = at; g_reqBurst = 3; break;
    case A_TAG: { std::lock_guard<std::mutex> l(g_cfgMx); g_cfg.burstTag = (g_cfg.burstTag + 1) % 3; } SetStatus(std::string("burst tag: ") + kTagDef[GetCfg().burstTag]); break;
    }
}
static void HotkeyMain() {
    bool was[A_COUNT] = {};
    while (g_hkRun.load()) {
        Sleep(10);
        Cfg c = GetCfg();
        if (!c.hotkeys) { memset(was, 0, sizeof was); continue; }
        DWORD pid = 0; HWND fg = GetForegroundWindow(); if (fg) GetWindowThreadProcessId(fg, &pid);
        const bool focus = pid == GetCurrentProcessId();
        const bool menu = g_api && g_api->IsMenuOpen && g_api->IsMenuOpen();
        for (int a = 0; a < A_COUNT; a++) {
            const bool now = focus && !menu && Pressed(ParseKey(c.keys[a]));
            if (now && !was[a]) Request(a, false);
            was[a] = now;
        }
    }
}

// ------------------------------------------------------------------ settings + tab
static void LoadSettings() {
    if (!g_api) return;
    Cfg c;
    {
        std::string def = g_dllDir.empty() ? std::string("captures") : (fs::path(g_dllDir) / "captures").string();
        g_api->GetString(g_plugin, "CaptureOutputDir", c.outDir, sizeof c.outDir, def.c_str());
        if (c.outDir[0] == '\0' || strcmp(c.outDir, "OpenNR_captures") == 0) snprintf(c.outDir, sizeof c.outDir, "%s", def.c_str());
    }
    c.burstTag = std::clamp(g_api->GetInt(g_plugin, "CaptureBurstTag", 0), 0, 2);
    c.intervalMs = std::clamp(g_api->GetInt(g_plugin, "CaptureIntervalMs", 250), 16, 10000);
    c.scale = std::clamp(g_api->GetInt(g_plugin, "CaptureScale", 1), 1, 8);
    c.avgFrames = std::clamp(g_api->GetInt(g_plugin, "CaptureAverageFrames", 8), 1, 256);
    c.zipLevel = std::clamp(g_api->GetInt(g_plugin, "CaptureZipLevel", 1), 0, 9);
    c.workers = std::clamp(g_api->GetInt(g_plugin, "CaptureWorkers", 0), 0, 16);
    c.startDelayS = std::clamp(g_api->GetInt(g_plugin, "CaptureStartDelayS", 3), 0, 30);
    c.half = g_api->GetBool(g_plugin, "CaptureHalf", true); c.mvExtra = g_api->GetBool(g_plugin, "CaptureMvExtraChannels", false);
    c.disableNet = g_api->GetBool(g_plugin, "CaptureDisableNet", true); c.osd = g_api->GetBool(g_plugin, "CaptureOSD", true); c.hotkeys = g_api->GetBool(g_plugin, "CaptureHotkeys", true);
    c.mvMul = g_api->GetFloat(g_plugin, "CaptureMvMultiplier", 1.0f); if (!(c.mvMul > 0.01f && c.mvMul < 100.f)) c.mvMul = 1.0f;
    for (int a = 0; a < A_COUNT; a++) { g_api->GetString(g_plugin, kKeyIni[a], c.keys[a], sizeof c.keys[a], kKeyDef[a]); if (!ParseKey(c.keys[a]).ok) { Log("capture: invalid %s '%s' -> %s", kKeyIni[a], c.keys[a], kKeyDef[a]); snprintf(c.keys[a], sizeof c.keys[a], "%s", kKeyDef[a]); } }
    g_api->GetString(g_plugin, "CaptureScene", c.scene, sizeof c.scene, ""); g_api->GetString(g_plugin, "CaptureNote", c.note, sizeof c.note, "");
    c.slots = std::clamp(g_api->GetInt(g_plugin, "CaptureSlots", 24), 4, kMaxSlots);   // [posecap]
    g_api->GetString(g_plugin, "CapturePoseRef", c.poseRef, sizeof c.poseRef, "auto");
    c.selMaxPx = g_api->GetFloat(g_plugin, "CaptureSelectMaxPx", 4.0f); if (!(c.selMaxPx > 0.05f && c.selMaxPx < 50.f)) c.selMaxPx = 4.0f;
    c.selPassPx = g_api->GetFloat(g_plugin, "CaptureSelectPassPx", 1.0f); if (!(c.selPassPx > 0.05f && c.selPassPx < 50.f)) c.selPassPx = 1.0f;
    c.jitSign = g_api->GetFloat(g_plugin, "CapturePoseJitterSign", 1.0f) < 0.f ? -1.0f : 1.0f;
    c.denseSeg = std::clamp(g_api->GetInt(g_plugin, "CaptureDenseSegFrames", 4), 1, 64); c.multiRun = g_api->GetBool(g_plugin, "CaptureSelectMultiRun", true);
    for (int i = 0; i < CH_COUNT; i++) c.ch[i] = g_api->GetBool(g_plugin, kChIni[i], true);   // [capch] all ON by default
    std::lock_guard<std::mutex> l(g_cfgMx); g_cfg = c;
}
static void SaveSettings(const Cfg& c) {
    g_api->SetString(g_plugin, "CaptureOutputDir", c.outDir); g_api->SetInt(g_plugin, "CaptureBurstTag", c.burstTag); g_api->SetInt(g_plugin, "CaptureIntervalMs", c.intervalMs);
    g_api->SetInt(g_plugin, "CaptureScale", c.scale); g_api->SetInt(g_plugin, "CaptureAverageFrames", c.avgFrames); g_api->SetInt(g_plugin, "CaptureZipLevel", c.zipLevel);
    g_api->SetInt(g_plugin, "CaptureWorkers", c.workers); g_api->SetInt(g_plugin, "CaptureStartDelayS", c.startDelayS); g_api->SetBool(g_plugin, "CaptureHalf", c.half);
    g_api->SetBool(g_plugin, "CaptureMvExtraChannels", c.mvExtra); g_api->SetBool(g_plugin, "CaptureDisableNet", c.disableNet); g_api->SetBool(g_plugin, "CaptureOSD", c.osd);
    g_api->SetBool(g_plugin, "CaptureHotkeys", c.hotkeys); g_api->SetFloat(g_plugin, "CaptureMvMultiplier", c.mvMul);
    for (int a = 0; a < A_COUNT; a++) g_api->SetString(g_plugin, kKeyIni[a], c.keys[a]);
    g_api->SetString(g_plugin, "CaptureScene", c.scene); g_api->SetString(g_plugin, "CaptureNote", c.note);
    g_api->SetInt(g_plugin, "CaptureSlots", c.slots); g_api->SetString(g_plugin, "CapturePoseRef", c.poseRef); g_api->SetFloat(g_plugin, "CaptureSelectMaxPx", c.selMaxPx);   // [posecap]
    g_api->SetFloat(g_plugin, "CaptureSelectPassPx", c.selPassPx); g_api->SetFloat(g_plugin, "CapturePoseJitterSign", c.jitSign); g_api->SetInt(g_plugin, "CaptureDenseSegFrames", c.denseSeg);
    g_api->SetBool(g_plugin, "CaptureSelectMultiRun", c.multiRun);
    for (int i = 0; i < CH_COUNT; i++) g_api->SetBool(g_plugin, kChIni[i], c.ch[i]);   // [capch]
    g_api->SaveSettings(g_plugin);
}
static void DrawPanel() {   // [intab] "Capture" page inside the OpenNR tab: simple main view + collapsed Advanced
    const OptiPluginApi* a = g_api; Cfg c = GetCfg(); const Cfg c0 = c; bool save = false;
    static bool s_adv = false;
    const bool rec = g_recording.load(), busy = g_busy.load();
    const bool burstOn = g_s.kind == 0 && !g_s.stopping && rec;
    const double fg = DiskFreeGB(fs::path(c.outDir));
    char diskText[64];
    if (fg < 0) snprintf(diskText, sizeof diskText, "disk: unknown");
    else snprintf(diskText, sizeof diskText, "disk %.0f GB free", fg);
    char b[400];
    // 1) status
    if (burstOn) {
        snprintf(b, sizeof b, "REC  %s  |  %d saved  |  %d dropped  |  %.0f s  |  %s", g_s.tag.c_str(), g_saved.load(), g_dropped.load(), (NowMs() - g_s.t0) / 1000.0, diskText);
        a->TextColored(1, 0.3f, 0.25f, 1, b);
    } else if (busy) {
        snprintf(b, sizeof b, "%s  |  %s", OsdText().c_str(), diskText); a->TextColored(1, 0.8f, 0.2f, 1, b);
    } else {
        snprintf(b, sizeof b, "Ready (idle)  |  %s", diskText); a->TextColored(0.4f, 0.9f, 0.4f, 1, b);
    }
    { const std::string st = Status(); if (!st.empty()) a->TextDisabled(st.c_str()); }
    {   // [posecap] pose source status
        const char* ps = g_lastPoseSrc.load(); const bool pok = ps && strncmp(ps, "sl_", 3) == 0 && strcmp(ps, "sl_invalid") != 0;
        // [rrfix 2026-12-13] the orange "Camera pose: MISSING" line looked like recording was blocked (it never is) -> shown only
        // as a dim info line when a pose IS available for pose-matched selection; nothing at all when it is missing.
        if (pok) {
            snprintf(b, sizeof b, "Camera pose: OK (%s)  |  raster ref: %s", ps, c.poseRef[0] ? c.poseRef : "off");
            a->TextDisabled(b);
        }
    }
    const double wait = g_reqAt.load() - NowMs();
    if (wait > 0 && (g_reqBurst.load() || g_reqPair.load())) { snprintf(b, sizeof b, "Starting in %.1f s - close the menu", wait / 1000.0); a->TextColored(1, 0.8f, 0.2f, 1, b); }
    a->Spacing();
    // 2) big start / stop
    if (burstOn) snprintf(b, sizeof b, "          STOP  BURST          ##capbig");
    else snprintf(b, sizeof b, "        START  BURST  (%s)        ##capbig", kTagDef[std::clamp(c.burstTag, 0, 2)]);
    if (a->Button(b)) { if (burstOn) { g_reqAt = 0.0; g_reqBurst = 2; } else Request(A_BURST, true); }
    a->ItemTooltip("Start waits for the configured delay; Stop is immediate.");
    a->Spacing();
    // 3) tag
    int32_t tg = c.burstTag; if (a->Combo("Tag##cap", &tg, kTagDef, 3, nullptr)) { c.burstTag = tg; save = true; }
    // 4) pairs (one row)
    a->Disabled(busy);
    if (a->Button("Pair rt_off##cap")) Request(A_PAIR0, true); a->SameLine();
    if (a->Button("Pair rt_on##cap")) Request(A_PAIR1, true); a->SameLine();
    if (a->Button("Pair pt_on##cap")) Request(A_PAIR2, true);
    a->Disabled(false);
    a->SameLine(); { Cfg cc = c; InitPairId(cc); snprintf(b, sizeof b, "Next pair (#%05d)##cap", g_pairId.load()); if (a->Button(b)) Request(A_NEXT, false); }
    // 5) output folder
    a->InputText("Output folder##cap", c.outDir, sizeof c.outDir); if (a->ItemDeactivatedAfterEdit()) save = true;
    snprintf(b, sizeof b, "-> %s\\%s\\burst_<tag>_<time>", c.outDir, ExeName().c_str()); a->TextDisabled(b);
    if (!g_lastSummary.empty() && g_lastSummary != Status()) a->TextDisabled(g_lastSummary.c_str());
    // 5b) [capch] channels: live LED (green = the game supplies it now, grey = not supplied) + checkbox (written to the EXR). Unsupplied = dimmed.
    a->Section("Channels");
    {
        const uint64_t tNow = GetTickCount64(), tIn = g_inTick.load(), tRr = g_rrTick.load();
        const bool live = tIn != 0 && tNow - tIn < 2000, rrLive = tRr != 0 && tNow - tRr < 2000;
        const uint32_t im = live ? g_inMask.load() : 0u, rr = rrLive ? g_rrMask.load() : 0u;
        const bool av[CH_COUNT] = { (im & IN_COLOR) != 0, (im & IN_DEPTH) != 0, (im & IN_MV) != 0, (im & IN_EXPOSURE) != 0, (im & IN_REACTIVE) != 0, (im & IN_TRANSCOMP) != 0,
                                    (rr & RR_DIFFUSE) != 0, (rr & RR_SPECULAR) != 0, (rr & RR_NORMALS) != 0, (rr & RR_ROUGHNESS) != 0, (rr & RR_HITDIST) != 0 };
        int nAv = 0, nRec = 0; for (int i = 0; i < CH_COUNT; i++) { nAv += av[i]; nRec += av[i] && c.ch[i]; }
        a->Disabled(busy);
        if (a->Button("All##capch")) { for (int i = 0; i < CH_COUNT; i++) c.ch[i] = true; save = true; }
        a->SameLine();
        if (a->Button("Minimal (Color + Depth + MV)##capch")) { for (int i = 0; i < CH_COUNT; i++) c.ch[i] = ((kChMinimal >> i) & 1u) != 0; save = true; }
        a->Disabled(false);
        a->SameLine(); snprintf(b, sizeof b, "Recording %d of %d supplied channels", nRec, nAv); a->TextDisabled(b);
        // [v1-ux] Compact 2-column channel grid (LED dot + checkbox + short label; EXR layer in tooltip)
        auto drawChCell = [&](int i) {
            // Use the same host-drawn LEDs as Inputs. Inline mode (columns = 0) keeps the checkbox beside the dot.
            const char* ledLabel = "";
            const bool ledOn = av[i];
            if (!DrawStatusLeds(a, &ledLabel, &ledOn, 1, 0)) {
                if (ImGui::GetCurrentContext()) {
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    const float frameH = ImGui::GetFrameHeight();
                    const float r = 4.0f;
                    const ImVec2 p0 = ImGui::GetCursorScreenPos();
                    const ImVec2 ctr(p0.x + r + 1.0f, p0.y + frameH * 0.5f);
                    if (av[i]) dl->AddCircleFilled(ctr, r, IM_COL32(78, 220, 100, 255), 16);
                    else dl->AddCircle(ctr, r, IM_COL32(140, 145, 155, 185), 16, 1.5f);
                    ImGui::Dummy(ImVec2(r * 2.0f + 3.0f, frameH));
                } else if (av[i]) a->TextColored(0.31f, 0.86f, 0.39f, 1.0f, "(*)"); else a->TextDisabled("( )");
            }
            a->SameLine();
            a->Disabled(!av[i] || busy);
            snprintf(b, sizeof b, "%s##capch%d", kChLabel[i], i);
            if (a->Checkbox(b, &c.ch[i])) save = true;
            a->ItemTooltip(kChExr[i]);
            a->Disabled(false);
        };
        auto drawChGroup = [&](const char* title, const char* tblId, int first, int last) {
            a->TextDisabled(title);
            if (ImGui::GetCurrentContext()) {
                if (ImGui::BeginTable(tblId, 2, ImGuiTableFlags_SizingStretchSame)) {
                    for (int i = first; i < last; i++) {
                        ImGui::TableNextColumn();
                        drawChCell(i);
                    }
                    ImGui::EndTable();
                }
            } else {
                for (int i = first; i < last; i += 2) {
                    drawChCell(i);
                    if (i + 1 < last) { a->SameLine(); drawChCell(i + 1); }
                }
            }
        };
        drawChGroup("Game inputs:", "##capch_game", CH_COLOR, CH_DIFF);
        drawChGroup("Ray reconstruction G-buffer:", "##capch_gb", CH_DIFF, CH_COUNT);
        if (!rrLive) a->TextDisabled("G-buffer channels require DLSS Ray Reconstruction.");
    }
    // 6) hotkeys, small
    snprintf(b, sizeof b, "Hotkeys%s: %s burst  |  %s tag  |  %s / %s / %s pair rt_off/rt_on/pt_on  |  %s next pair", c.hotkeys ? "" : " (OFF)",
        c.keys[A_BURST], c.keys[A_TAG], c.keys[A_PAIR0], c.keys[A_PAIR1], c.keys[A_PAIR2], c.keys[A_NEXT]);
    a->TextDisabled(b);
    a->TextDisabled("(hotkeys work only while the game has focus and the menu is closed)");
    a->Spacing();
    // 7) Advanced (collapsed by default; the plugin API has no collapsing header -> toggle button)
    if (a->Button(s_adv ? "- Advanced##capadv" : "+ Advanced##capadv")) s_adv = !s_adv;
    if (s_adv) {
        a->Section("Advanced");
        a->Checkbox("Turn off the network while recording##cap", &c.disableNet);
        a->ItemTooltip("Disable neural pass while recording clean game frames.");
        a->Checkbox("OSD (REC line in the corner, never captured)##cap", &c.osd);
        int32_t v = c.intervalMs; if (a->SliderInt("Burst interval ms##cap", &v, 16, 2000, nullptr)) c.intervalMs = v;
        static const char* kSc[] = { "1 (full render res)", "1/2", "1/4" }; int32_t si = c.scale >= 4 ? 2 : c.scale >= 2 ? 1 : 0;
        if (a->Combo("Burst resolution##cap", &si, kSc, 3, nullptr)) c.scale = si == 0 ? 1 : si == 1 ? 2 : 4;
        v = c.avgFrames; if (a->SliderInt("Pair: frames averaged##cap", &v, 1, 64, nullptr)) c.avgFrames = v;
        v = c.startDelayS; if (a->SliderInt("Button delay (s)##cap", &v, 0, 10, nullptr)) c.startDelayS = v;
        a->Checkbox("Half float (color, depth.linear, G-buffer)##cap", &c.half);
        v = c.zipLevel; if (a->SliderInt("ZIP level (0 = none)##cap", &v, 0, 9, nullptr)) c.zipLevel = v;
        v = c.workers; if (a->SliderInt("Writer threads (0 = auto)##cap", &v, 0, 16, nullptr)) c.workers = v;
        a->Checkbox("Extra MV channels (mv.count, mv1)##cap", &c.mvExtra);
        v = c.slots; if (a->SliderInt("Ring slots (RAM ~50 MB/slot @1080p, auto-reduced with G-buffer)##cap", &v, 4, kMaxSlots, nullptr)) c.slots = v;   // [posecap]
        a->InputText("Pose ref (auto / PT run burst folder / empty = off)##cap", c.poseRef, sizeof c.poseRef); if (a->ItemDeactivatedAfterEdit()) save = true;
        float sm = c.selMaxPx; if (a->SliderFloat("Selection: max residual px##cap", &sm, 0.25f, 8.0f, "%.2f")) c.selMaxPx = sm;
        a->Checkbox("Selection: only improvements across runs##cap", &c.multiRun);
        float mm = c.mvMul; if (a->SliderFloat("MV multiplier##cap", &mm, 0.25f, 4.0f, "%.4f")) c.mvMul = mm;
        a->ItemTooltip("Override game motion vector scale (1.0 = game default).");
        a->InputText("Scene##cap", c.scene, sizeof c.scene); a->InputText("Note##cap", c.note, sizeof c.note);
        a->Checkbox("Hotkeys on##cap", &c.hotkeys);
        for (int i = 0; i < A_COUNT; i++) { char l2[64]; snprintf(l2, sizeof l2, "%s##capkey%d", kActName[i], i); a->InputText(l2, c.keys[i], sizeof c.keys[i]); if (!ParseKey(c.keys[i]).ok) { a->SameLine(); a->TextColored(1, 0.4f, 0.3f, 1, "invalid"); } }
        a->TextDisabled("Format: Ctrl+Alt+7, Ctrl+Shift+B, Numpad5, F9 ... (Cmd = Win)");
        if (a->Button("Save INI##cap")) save = true;
        snprintf(b, sizeof b, "Guard: disk >= %.0f GB, RAM >= %.0f GB free. Ring %d slots.", kMinFreeGB, kMinFreeRamGB, c.slots); a->TextDisabled(b);
    }
    if (memcmp(&c, &c0, sizeof c) != 0) { std::lock_guard<std::mutex> l(g_cfgMx); g_cfg = c; }
    if (save) SaveSettings(c);
}
static void Init() {
    LoadSettings();
    slpose::Install([](const char* m) { Log("capture: %s", m); });   // [posecap]
    if (!g_hkRun.exchange(true)) {
        HMODULE h = nullptr; GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, (LPCWSTR)&HotkeyMain, &h);   // thread never outlives the dll
        g_hkThread = std::thread(HotkeyMain); g_hkThread.detach();
    }
    Cfg c = GetCfg(); Log("capture: ready, out %s, hotkeys %s: %s %s %s %s %s %s", c.outDir, c.hotkeys ? "on" : "off", c.keys[0], c.keys[1], c.keys[2], c.keys[3], c.keys[4], c.keys[5]);
}
static void InitDefaults() { std::lock_guard<std::mutex> l(g_cfgMx); for (int a = 0; a < A_COUNT; a++) snprintf(g_cfg.keys[a], sizeof g_cfg.keys[a], "%s", kKeyDef[a]); }
static bool NetBlocked() { return g_recording.load() && GetCfg().disableNet; }
}   // namespace cap

// Test / automation entry (smoke harness): 1 start burst (arg = tag), 2 stop burst, 3 pair (arg = tag), 4 next pair,
// 5 query busy (1 = recording or writing), 6 interval ms = arg, 7 scale = arg, 8 out dir from env OPENNR_CAP_OUT, 9 start delay = arg s
extern "C" __declspec(dllexport) int OpenNR_CaptureCmd(int cmd, int arg) {
    switch (cmd) {
    case 1: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.burstTag = std::clamp(arg, 0, 2); } cap::g_reqAt = 0.0; cap::g_reqBurst = 1; return 1;
    case 2: cap::g_reqAt = 0.0; cap::g_reqBurst = 2; return 1;
    case 3: cap::g_reqAt = 0.0; cap::g_reqPair = std::clamp(arg, 0, 2) + 1; return 1;
    case 4: cap::Request(cap::A_NEXT, false); return cap::g_pairId.load();
    case 5: return (cap::g_busy.load() || cap::g_reqBurst.load() || cap::g_reqPair.load()) ? 1 : 0;
    case 6: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.intervalMs = std::max(16, arg); } return 1;
    case 7: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.scale = std::clamp(arg, 1, 8); } return 1;
    case 8: { char b[260]; DWORD n = GetEnvironmentVariableA("OPENNR_CAP_OUT", b, sizeof b); if (!n) return 0; std::lock_guard<std::mutex> l(cap::g_cfgMx); snprintf(cap::g_cfg.outDir, sizeof cap::g_cfg.outDir, "%s", b); } return 1;
    case 9: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.startDelayS = std::max(0, arg); } return 1;
    // [posecap] 10 pose ref from env OPENNR_CAP_POSEREF ("auto" if unset, "off" = none), 11 slots, 12 workers, 13 select max px x100, 14 jitter sign, 15 pose hook state, 16 zip level, 17 dense seg frames
    case 10: { char b[260] = {}; DWORD n = GetEnvironmentVariableA("OPENNR_CAP_POSEREF", b, sizeof b); std::lock_guard<std::mutex> l(cap::g_cfgMx);
               snprintf(cap::g_cfg.poseRef, sizeof cap::g_cfg.poseRef, "%s", !n ? "auto" : (_stricmp(b, "off") == 0 ? "" : b)); } return 1;
    case 11: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.slots = std::clamp(arg, 4, cap::kMaxSlots); } return 1;
    case 12: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.workers = std::clamp(arg, 0, 16); } return 1;
    case 13: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.selMaxPx = std::max(5, arg) / 100.f; } return 1;
    case 14: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.jitSign = arg < 0 ? -1.f : 1.f; } return 1;
    case 15: return slpose::Install([](const char* m) { Log("capture: %s", m); });
    case 16: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.zipLevel = std::clamp(arg, 0, 9); } return 1;
    case 17: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.denseSeg = std::clamp(arg, 1, 64); } return 1;
    case 18: { std::lock_guard<std::mutex> l(cap::g_cfgMx); cap::g_cfg.multiRun = arg != 0; } return 1;
    }
    return 0;
}
extern "C" __declspec(dllexport) int OpenNR_CaptureLastDir(char* buf, int n) {
    std::lock_guard<std::mutex> l(cap::g_lastMx); if (buf && n > 0) snprintf(buf, (size_t)n, "%s", cap::g_lastDir.c_str()); return (int)cap::g_lastDir.size();
}
// [capch 2026-12-13] OpenNR_dlssd.dll hands over the RR G-buffer of the current eval right before it calls our ffxDispatch (same thread).
// Only pointers are stored; cap::OnDispatch consumes them in that very dispatch (never reused on a later frame).
extern "C" __declspec(dllexport) void OpenNR_CapGBuffer(const cap::OpenNRCapGb* g) {
    if (!g || g->version != 1) return;
    cap::OpenNRCapGb v = *g;   // [capfix] keep only plausible D3D12 resources
    for (void** p : { &v.diffuse, &v.specular, &v.normals, &v.roughness, &v.hitDist }) if (*p && !cap::PlausibleRes(*p)) *p = nullptr;
    std::lock_guard<std::mutex> l(cap::g_gbMx); cap::g_gbPend = v; cap::g_gbTid = GetCurrentThreadId(); cap::g_gbTick = GetTickCount64();
}
