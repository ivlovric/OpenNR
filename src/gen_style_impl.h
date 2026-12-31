// [genstyle 2026-12-05] OpenNR generative style mode, host side. Included by opennr_provider.cpp after the helpers
// (Log, MakeBuffer, Trans, Ctx). Zero-training, real-time "style/enhancement": a Python sidecar (torch XPU, RV5.1 +
// LCM-LoRA + ControlNet Tile + TAESD, 1 step) turns a downscaled copy of the final image into a low-band residual
// r = gauss(gen - input); every game frame we warp the latest residual with the game MV (depth disocclusion), blend it
// temporally and add it to the output. Without a running sidecar the pass is a pure passthrough (optional HUD line).
#include "gen_style_proto.h"
#include "gen_style_shaders.h"   // g_CSStyleDown, g_CSStyleWarp, g_CSStyleApply (dxc -Fh)
namespace gs {
// ------------------------------------------------------------------ settings ([Plugin.OpenNR] Style* keys)
struct Preset { const char* name; const char* prompt; float strength, cfg, tile; int band; float alpha; };
static const Preset kPresets[] = {   // v3 sweep winners; "golden hour" = config A
    { "golden hour", "golden hour sunlight, warm bounce light, long soft shadows, photorealistic, cinematic, global illumination", 0.75f, 3.0f, 0.8f, 1, 0.90f },
    { "overcast soft", "overcast soft light, ambient occlusion, photorealistic, detailed materials, global illumination", 0.75f, 3.0f, 0.6f, 0, 0.90f },
    { "neon mild", "night, neon lights, wet streets with reflections, photorealistic, cinematic lighting, global illumination", 0.60f, 3.0f, 0.8f, 1, 0.90f },
    { "cinematic", "photorealistic, cinematic lighting, global illumination, soft shadows, detailed materials, high dynamic range", 0.75f, 3.0f, 0.8f, 1, 0.90f },
    { "custom", nullptr, 0.75f, 3.0f, 0.8f, 1, 0.90f },
};
static constexpr int kNumPresets = 5, kCustom = 4;
static const char* kNeg = "flat, low detail, blurry, cartoon, oversaturated, video game, cgi";
static const char* kBands[] = { "g4 (finer, more halo risk)", "g8 (default)", "g16 (broad light only)" };
static const int kBandSigma[] = { 4, 8, 16 };
static const char* kRes[] = { "384x216 (fastest)", "512x288 (default)", "768x432 (best, slow)" };
static const uint32_t kResW[] = { 384, 512, 768 }, kResH[] = { 216, 288, 432 };
static constexpr float kChromaOff = 0.30f;   // chroma limit slider at its maximum = no limit
struct Cfg {
    bool enabled = false; int preset = 0; char prompt[512] = "";
    float strength = 0.75f, cfg = 3.0f, tile = 0.8f; int band = 1;
    float gain = 1.0f, alpha = 0.90f; bool lumaOnly = false; float chromaLim = 0.20f; bool brightComp = true;
    int res = 1; bool hud = true; float split = 0.0f; float zth = 0.1f;
    char sidecarCmd[260] = "";
};
static std::mutex g_cfgMx; static Cfg g_cfg;
static Cfg GetCfg() { std::lock_guard<std::mutex> l(g_cfgMx); return g_cfg; }
static void ApplyPreset(Cfg& s, int p) {
    p = std::clamp(p, 0, kNumPresets - 1); s.preset = p;
    if (p == kCustom) return;   // custom keeps the current sliders
    const Preset& q = kPresets[p]; s.strength = q.strength; s.cfg = q.cfg; s.tile = q.tile; s.band = q.band; s.alpha = q.alpha;
}
static const char* PromptOf(const Cfg& s) { return (s.preset == kCustom || !kPresets[s.preset].prompt) ? s.prompt : kPresets[s.preset].prompt; }

// harness controls (OpenNR_StyleCtl): allow new requests, block in dispatch up to syncMs for a pending result
static std::atomic<int> g_allowReq{ 1 }, g_syncMs{ 0 };

// ------------------------------------------------------------------ sidecar link (process-wide)
static std::mutex g_shmMx;
static HANDLE g_map = nullptr, g_evReq = nullptr, g_evDone = nullptr; static gstyle::Hdr* g_hdr = nullptr; static uint8_t* g_base = nullptr;
static ULONGLONG g_lastTry = 0; static uint32_t g_lastPid = 0;
static std::atomic<float> g_uiHz{ 0 }, g_uiGenMs{ 0 }, g_uiLatMs{ 0 }; static std::atomic<int> g_uiState{ -1 };   // -1 not running, else gstyle::ST_*
static std::atomic<uint32_t> g_uiArrivals{ 0 }; static std::atomic<float> g_uiLoad{ 0 };
static std::mutex g_txtMx; static std::string g_uiStatus = "sidecar not running";
static void SetUiStatus(const std::string& s) { std::lock_guard<std::mutex> l(g_txtMx); g_uiStatus = s; }
static std::string UiStatus() { std::lock_guard<std::mutex> l(g_txtMx); return g_uiStatus; }
static void CloseLocked() {
    if (g_base) UnmapViewOfFile(g_base); if (g_map) CloseHandle(g_map); if (g_evReq) CloseHandle(g_evReq); if (g_evDone) CloseHandle(g_evDone);
    g_base = nullptr; g_hdr = nullptr; g_map = g_evReq = g_evDone = nullptr;
}
static bool AliveLocked() {   // caller holds g_shmMx
    const ULONGLONG now = GetTickCount64();
    if (g_hdr) {
        const bool ok = g_hdr->magic == gstyle::kMagic && g_hdr->version == gstyle::kVersion && g_hdr->state != gstyle::ST_EXITED
                     && now - g_hdr->sidecarBeatMs < 4000 && g_hdr->sidecarPid == g_lastPid;
        if (ok) return true;
        Log("genstyle: sidecar link lost (state %u, beat age %llu ms, pid %u)", g_hdr->state, (unsigned long long)(now - g_hdr->sidecarBeatMs), g_hdr->sidecarPid);
        CloseLocked(); g_lastTry = now;
    }
    if (now - g_lastTry < 1000) return false;
    g_lastTry = now;
    HANDLE m = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, gstyle::kShmName);
    if (!m) return false;
    auto* b = (uint8_t*)MapViewOfFile(m, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, gstyle::kTotalBytes);
    if (!b) { CloseHandle(m); return false; }
    auto* h = (gstyle::Hdr*)b;
    if (h->magic != gstyle::kMagic || h->version != gstyle::kVersion || h->totalBytes < gstyle::kTotalBytes || now - h->sidecarBeatMs > 4000 || h->state == gstyle::ST_EXITED) {
        UnmapViewOfFile(b); CloseHandle(m); return false;
    }
    HANDLE er = OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, gstyle::kEvReq), ed = OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, gstyle::kEvDone);
    if (!er || !ed) { if (er) CloseHandle(er); if (ed) CloseHandle(ed); UnmapViewOfFile(b); CloseHandle(m); return false; }
    g_map = m; g_base = b; g_hdr = h; g_evReq = er; g_evDone = ed; g_lastPid = h->sidecarPid;
    Log("genstyle: connected to sidecar pid %u (state %u, %s)", h->sidecarPid, h->state, h->status);
    return true;
}
static bool StartSidecar(const char* cmd) {   // UI button: start the .bat in its own minimized console
    std::wstring w = fs::path(std::string(cmd)).wstring();
    if (!fs::exists(w)) { Log("genstyle: sidecar start script not found: %s", cmd); SetUiStatus(std::string("start script not found: ") + cmd); return false; }
    std::wstring cl = L"cmd.exe /c start \"OpenNR style sidecar\" /min \"" + w + L"\"";
    STARTUPINFOW si{ sizeof si }; PROCESS_INFORMATION pi{};
    std::vector<wchar_t> buf(cl.begin(), cl.end()); buf.push_back(0);
    if (!CreateProcessW(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, fs::path(w).parent_path().c_str(), &si, &pi)) {
        Log("genstyle: CreateProcess failed %lu", GetLastError()); SetUiStatus("could not start the sidecar (see OpenNR.log)"); return false;
    }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); Log("genstyle: sidecar start requested: %s", cmd); SetUiStatus("sidecar starting (model load ~20-40 s)");
    return true;
}
static void StopSidecar() { std::lock_guard<std::mutex> l(g_shmMx); if (g_hdr) { g_hdr->quit = 1; SetEvent(g_evReq); Log("genstyle: sidecar stop requested"); } }

// ------------------------------------------------------------------ per-context GPU state
struct CtxStyle {
    bool init = false, failed = false;
    ComPtr<ID3D12PipelineState> psoDown, psoWarp, psoApply;
    ComPtr<ID3D12Resource> down, stats, statsZero, rb[2], marker, state[2], resUp[2];
    uint8_t* rbPtr[2] = {}; volatile uint32_t* markerPtr = nullptr; uint8_t* resPtr[2] = {};
    bool haveCl2 = true;
    uint32_t genW = 0, genH = 0; bool stateValid = false, accEmpty = true; int cur = 0;
    // two-stage pipeline: 'pend' = frame captured on the GPU (readback pending), 'fl' = frame handed to the sidecar (in flight).
    // The next frame is captured while the sidecar still works on the previous one (just in time), so the rate approaches 1000/gen ms.
    int pend = 0; uint32_t pFrame = 0, pW = 0, pH = 0; int pRb = 0, pK = 0; ULONGLONG pT0 = 0;
    bool fl = false; uint32_t fSeq = 0, fW = 0, fH = 0; int fK = 0; ULONGLONG fT0 = 0, fSendT = 0;
    int nextK = 0; ULONGLONG lastRecT = 0; float frameMs = 16.7f;
    // arrival waiting for the next GPU record
    bool arr = false; int arrSlot = 0, arrK = 0; uint32_t arrW = 0, arrH = 0; uint32_t resUse[2] = {};
    float meanAcc = 0, hzEma = 0; ULONGLONG lastArrT = 0; bool evInit = false; float smoothLog = 0;
    uint64_t paramHash = 0;
};
static constexpr UINT64 kRbBytes = (UINT64)gstyle::kMaxW * gstyle::kMaxH * 4 + 256;
static bool MakeCustom(ID3D12Device* d, UINT64 bytes, ComPtr<ID3D12Resource>& r, void** ptr) {   // CPU-readable write-back L0, COPY_DEST (like Ctx::marker)
    D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0 };
    D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r)))) return false;
    D3D12_RANGE rr{ 0, 0 }; return SUCCEEDED(r->Map(0, &rr, ptr));
}
static bool MakeUpload(ID3D12Device* d, UINT64 bytes, ComPtr<ID3D12Resource>& r, void** ptr) {
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    if (FAILED(d->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&r)))) return false;
    D3D12_RANGE rr{ 0, 0 }; return SUCCEEDED(r->Map(0, &rr, ptr));
}
static bool Init(CtxStyle& s, ID3D12Device* d, ID3D12RootSignature* rs) {
    auto pso = [&](const BYTE* bc, size_t n, ComPtr<ID3D12PipelineState>& o) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs; pd.CS = { bc, n };
        return SUCCEEDED(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&o)));
    };
    if (!pso(g_CSStyleDown, sizeof g_CSStyleDown, s.psoDown) || !pso(g_CSStyleWarp, sizeof g_CSStyleWarp, s.psoWarp) || !pso(g_CSStyleApply, sizeof g_CSStyleApply, s.psoApply)) { Log("genstyle: PSO failed"); return false; }
    const UINT64 px = (UINT64)gstyle::kMaxW * gstyle::kMaxH;
    if (!MakeBuffer(d, px * 4, s.down) || !MakeBuffer(d, 256, s.stats) || !MakeBuffer(d, px * 32, s.state[0]) || !MakeBuffer(d, px * 32, s.state[1])) { Log("genstyle: buffer alloc failed"); return false; }
    void* p = nullptr;
    if (!MakeUpload(d, 256, s.statsZero, &p)) return false; memset(p, 0, 256);
    for (int i = 0; i < 2; i++) {
        if (!MakeCustom(d, kRbBytes, s.rb[i], &p)) { Log("genstyle: readback alloc failed"); return false; } s.rbPtr[i] = (uint8_t*)p;
        if (!MakeUpload(d, px * 8, s.resUp[i], &p)) { Log("genstyle: upload alloc failed"); return false; } s.resPtr[i] = (uint8_t*)p; memset(p, 0, px * 8);
    }
    if (!MakeCustom(d, 256, s.marker, &p)) return false; s.markerPtr = (volatile uint32_t*)p; s.markerPtr[0] = 0;
    Log("genstyle: GPU state ready (~%llu MB)", (unsigned long long)((px * (4 + 64 + 16 + 8)) >> 20));
    return true;
}
static bool Done(CtxStyle& s, uint32_t f, uint32_t now) { return s.haveCl2 ? (int32_t)(s.markerPtr[0] - f) >= 0 : (now - f) >= 4; }
static uint64_t HashCfg(const Cfg& c) {
    uint64_t h = 1469598103934665603ull; auto mix = [&](const void* p, size_t n) { for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t*)p)[i]; h *= 1099511628211ull; } };
    const char* pr = PromptOf(c); mix(pr, strlen(pr)); mix(&c.strength, 4); mix(&c.cfg, 4); mix(&c.tile, 4); mix(&c.band, 4); mix(&c.preset, 4);
    return h;
}
struct SParams {   // must match gen_style.hlsl SParams (48 dwords)
    uint32_t dispW, dispH, genW, genH, rendW, rendH, mvW, mvH;
    float mvScaleX, mvScaleY, exposure, farPlane;
    uint32_t flags, tonemap, textLen, resWH;
    float alpha, gain, chromaLim, meanLum, zth, fade, split, hudY;
    uint32_t pad[4]; uint32_t text[20];
};
static_assert(sizeof(SParams) == 48 * 4, "SParams");
static void SetText(SParams& P, const std::string& s) {
    memset(P.text, 0, sizeof P.text); size_t n = std::min<size_t>(s.size(), 80);
    for (size_t i = 0; i < n; i++) P.text[i / 4] |= uint32_t((unsigned char)s[i]) << ((i % 4) * 8);
    P.textLen = (uint32_t)n;
}
static inline float F16(uint16_t h) {
    uint32_t sg = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) x = sg; else if (e == 31) x = sg | 0x7f800000u | (m << 13); else x = sg | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &x, 4); return f;
}
struct FrameIn {
    ID3D12GraphicsCommandList* cl; ID3D12Device* dev; ID3D12RootSignature* rs; ID3D12DescriptorHeap* heap; D3D12_GPU_DESCRIPTOR_HANDLE table1;
    ID3D12Resource* out; ID3D12Resource* font;
    uint32_t dispW, dispH, rendW, rendH, mvW, mvH; float mvScaleX, mvScaleY; uint32_t pflags; int tonemap; float exposureUser, farPlane;
    bool reset; uint32_t f; float hudY;
};
// Called once per ffxDispatch, after the final image is complete in `out` (UAV state) and before the OpenNR status text.
static void Record(CtxStyle& s, const FrameIn& in) {
    const Cfg cfg = GetCfg();
    if (!cfg.enabled) { s.stateValid = false; s.accEmpty = true; s.arr = false; s.pend = 0; return; }
    if (!s.init && !s.failed) { s.init = Init(s, in.dev, in.rs); s.failed = !s.init; }
    if (!s.init) { SetUiStatus("GPU init failed (see OpenNR.log)"); return; }
    const ULONGLONG now = GetTickCount64();
    const uint32_t gW = kResW[std::clamp(cfg.res, 0, 2)], gH = kResH[std::clamp(cfg.res, 0, 2)];
    if (s.lastRecT) s.frameMs = s.frameMs * 0.9f + std::clamp(float(now - s.lastRecT), 1.0f, 200.0f) * 0.1f;
    s.lastRecT = now;
    if (gW != s.genW || gH != s.genH) { s.genW = gW; s.genH = gH; s.stateValid = false; s.accEmpty = true; s.arr = false; s.pend = 0; s.fl = false; }
    if (in.reset) { s.stateValid = false; s.accEmpty = true; s.arr = false; s.pend = 0; s.fl = false; }   // in-flight result is from before the cut: dropped
    bool alive = false; bool startReq = false; std::string hud;
    {
        std::lock_guard<std::mutex> l(g_shmMx);
        alive = AliveLocked();
        if (alive) {
            gstyle::Hdr* h = g_hdr; h->pluginBeatMs = now;
            const uint64_t ph = HashCfg(cfg);
            if (ph != s.paramHash || h->paramSeq == 0) {
                s.paramHash = ph;
                snprintf(h->prompt, sizeof h->prompt, "%s", PromptOf(cfg)); snprintf(h->negative, sizeof h->negative, "%s", kNeg);
                h->preset = (uint32_t)cfg.preset; h->strength = cfg.strength; h->cfg = cfg.cfg; h->tile = cfg.tile; h->band = (uint32_t)kBandSigma[std::clamp(cfg.band, 0, 2)]; h->seed = 1;
                MemoryBarrier(); h->paramSeq++;
            }
            auto takeResult = [&]() {   // in-flight result arrived -> upload slot
                MemoryBarrier();
                if (!s.fl || h->outSeq != s.fSeq) return;
                if (h->outW == s.fW && h->outH == s.fH && s.fW == s.genW && s.fH == s.genH && !s.arr) {
                    int slot = -1;
                    for (int j = 0; j < 2; j++) if (Done(s, s.resUse[j], in.f)) { slot = j; break; }
                    if (slot < 0) return;   // both upload slots still read by the GPU: take it next frame
                    memcpy(s.resPtr[slot], g_base + gstyle::kOutOffset, (size_t)s.fW * s.fH * 8);
                    s.arr = true; s.arrSlot = slot; s.arrK = s.fK; s.arrW = s.fW; s.arrH = s.fH;
                    const float ml = h->outMean[3];
                    s.meanAcc = s.accEmpty ? ml : cfg.alpha * s.meanAcc + (1.f - cfg.alpha) * ml;
                    g_uiLatMs.store(g_uiArrivals.load() == 0 ? float(now - s.fT0) : g_uiLatMs.load() * 0.8f + float(now - s.fT0) * 0.2f);
                    if (s.lastArrT) { const float dt = float(now - s.lastArrT); if (dt > 0) s.hzEma = s.hzEma > 0 ? s.hzEma * 0.8f + (1000.f / dt) * 0.2f : 1000.f / dt; }
                    s.lastArrT = now; g_uiArrivals++;
                }
                s.fl = false;
            };
            takeResult();
            if (s.fl && now - s.fSendT > 4000) { Log("genstyle: request %u timed out", s.fSeq); s.fl = false; }
            // captured frame read back -> hand it to the sidecar as soon as it is free
            if (s.pend == 1 && !s.fl && Done(s, s.pFrame, in.f)) {
                const uint8_t* src = s.rbPtr[s.pRb];
                memcpy(g_base + gstyle::kInOffset, src, (size_t)s.pW * s.pH * 4);
                const int32_t* st = (const int32_t*)(src + (size_t)gstyle::kMaxW * gstyle::kMaxH * 4);
                if (st[1] > 0) {   // own auto exposure (same rule as the net: 0.18 / exp(mean log luma)), updated at the request rate
                    const float inst = float(st[0]) / (1000.f * float(st[1]));
                    if (!s.evInit) { s.smoothLog = inst; s.evInit = true; } else s.smoothLog = s.smoothLog * 0.7f + inst * 0.3f;
                }
                h->inW = s.pW; h->inH = s.pH; h->inFrame = s.pFrame; h->inTickMs = s.pT0;
                MemoryBarrier(); s.fSeq = h->inSeq + 1; h->inSeq = s.fSeq; SetEvent(g_evReq);
                s.fl = true; s.fW = s.pW; s.fH = s.pH; s.fK = s.pK; s.fT0 = s.pT0; s.fSendT = now; s.pend = 0;
            }
            if (s.fl && g_syncMs.load() > 0) {   // harness lockstep: wait for this frame's result
                const ULONGLONG t0 = GetTickCount64();
                while (h->outSeq != s.fSeq && GetTickCount64() - t0 < (ULONGLONG)g_syncMs.load()) WaitForSingleObject(g_evDone, 50);
                takeResult();
            }
            const bool ready = h->state == gstyle::ST_READY || h->state == gstyle::ST_BUSY;
            const float lead = std::max(0.0f, h->avgGenMs - 2.0f * s.frameMs);   // capture so the frame is read back right when the sidecar frees up
            startReq = s.pend == 0 && g_allowReq.load() != 0 && ready && (!s.fl || float(now - s.fSendT) >= lead);
            g_uiState.store((int)h->state); g_uiGenMs.store(h->avgGenMs); g_uiHz.store(s.hzEma); g_uiLoad.store(h->loadPct);
            char b[160];
            if (h->state == gstyle::ST_LOADING) snprintf(b, sizeof b, "STYLE %s | sidecar loading models %.0f%% - %s", kPresets[cfg.preset].name, h->loadPct, h->status);
            else if (h->state == gstyle::ST_ERROR) snprintf(b, sizeof b, "STYLE | sidecar error: %s", h->status);
            else snprintf(b, sizeof b, "STYLE %s | %ux%u | %.1f Hz | gen %.0f ms | lat %.0f ms", kPresets[cfg.preset].name, s.genW, s.genH, s.hzEma, h->avgGenMs, g_uiLatMs.load());
            hud = b; SetUiStatus(b + 6);
        } else {
            g_uiState.store(-1); g_uiHz.store(0);
            s.pend = 0; s.fl = false;
            hud = "STYLE | sidecar not running -> passthrough";
            SetUiStatus("sidecar not running -> passthrough");
        }
    }
    const bool fadeOut = !alive || (s.lastArrT && now - s.lastArrT > 2500);
    // ---------------- GPU
    auto* cl = in.cl;
    SParams P{}; P.dispW = in.dispW; P.dispH = in.dispH; P.genW = s.genW; P.genH = s.genH; P.rendW = in.rendW; P.rendH = in.rendH;
    P.mvW = in.mvW; P.mvH = in.mvH; P.mvScaleX = in.mvScaleX; P.mvScaleY = in.mvScaleY;
    P.exposure = (s.evInit ? 0.18f / std::max(std::exp(s.smoothLog), 1e-4f) : 1.0f) * in.exposureUser; P.farPlane = in.farPlane;
    P.flags = in.pflags & (1u | 4u | 32u); P.tonemap = (uint32_t)in.tonemap; P.alpha = std::clamp(cfg.alpha, 0.0f, 0.99f); P.gain = cfg.gain;
    P.chromaLim = cfg.chromaLim >= kChromaOff - 1e-4f ? -1.0f : cfg.chromaLim; P.meanLum = cfg.brightComp ? s.meanAcc : 0.0f;
    P.zth = cfg.zth; P.fade = fadeOut ? 0.96f : 1.0f; P.split = cfg.split > 0.01f ? cfg.split : 0.0f; P.hudY = in.hudY;
    if (cfg.lumaOnly) P.flags |= 4096u;
    if (cfg.hud) { P.flags |= 2048u; SetText(P, hud); }
    ID3D12DescriptorHeap* hs[] = { in.heap };
    cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(in.rs); cl->SetComputeRootDescriptorTable(1, in.table1);
    cl->SetComputeRootShaderResourceView(5, in.font->GetGPUVirtualAddress());
    D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = in.out; cl->ResourceBarrier(1, &ub);
    if (startReq) {   // 1: downsample the final image of THIS frame for the sidecar
        const int rbI = s.pRb ^ 1;
        Trans(cl, s.stats.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        cl->CopyBufferRegion(s.stats.Get(), 0, s.statsZero.Get(), 0, 16);
        Trans(cl, s.stats.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Trans(cl, s.down.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cl->SetComputeRootUnorderedAccessView(3, s.down->GetGPUVirtualAddress());
        cl->SetComputeRootUnorderedAccessView(8, s.stats->GetGPUVirtualAddress());
        cl->SetComputeRoot32BitConstants(0, 48, &P, 0); cl->SetPipelineState(s.psoDown.Get());
        cl->Dispatch((s.genW + 7) / 8, (s.genH + 7) / 8, 1);
        Trans(cl, s.down.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Trans(cl, s.stats.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cl->CopyBufferRegion(s.rb[rbI].Get(), 0, s.down.Get(), 0, (UINT64)s.genW * s.genH * 4);
        cl->CopyBufferRegion(s.rb[rbI].Get(), (UINT64)gstyle::kMaxW * gstyle::kMaxH * 4, s.stats.Get(), 0, 8);
        Trans(cl, s.down.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        Trans(cl, s.stats.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        s.pend = 1; s.pRb = rbI; s.pFrame = in.f; s.pW = s.genW; s.pH = s.genH; s.pT0 = now; s.pK = s.fl ? (s.fK ^ 1) : s.nextK; s.nextK = s.pK ^ 1;
    }
    // 2: warp / blend the state (every frame once style is on: the request maps must follow the camera)
    ID3D12Resource* prev = s.state[s.cur].Get(); ID3D12Resource* next = s.state[s.cur ^ 1].Get();
    if (!s.stateValid) P.flags |= 64u;
    if (startReq) P.flags |= (s.pK == 0) ? 128u : 256u;
    if (s.arr) { P.flags |= (s.arrK == 0) ? 512u : 1024u; if (s.accEmpty) P.flags |= 8192u; P.resWH = s.arrW | (s.arrH << 16); }
    Trans(cl, prev, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Trans(cl, next, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cl->SetComputeRootShaderResourceView(2, s.resUp[s.arr ? s.arrSlot : 0]->GetGPUVirtualAddress());
    cl->SetComputeRootShaderResourceView(7, prev->GetGPUVirtualAddress());
    cl->SetComputeRootUnorderedAccessView(6, next->GetGPUVirtualAddress());
    cl->SetComputeRoot32BitConstants(0, 48, &P, 0); cl->SetPipelineState(s.psoWarp.Get());
    cl->Dispatch((s.genW + 7) / 8, (s.genH + 7) / 8, 1);
    Trans(cl, next, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (s.arr) { s.resUse[s.arrSlot] = in.f; s.accEmpty = false; s.arr = false; }
    s.stateValid = true; s.cur ^= 1;
    // 3: composite (or HUD only while nothing has arrived yet)
    SParams Pa = P; Pa.flags &= ~(128u | 256u | 512u | 1024u | 8192u);
    if (s.accEmpty) Pa.flags |= 64u; else Pa.flags &= ~64u;
    if (!(s.accEmpty && !cfg.hud && Pa.split <= 0)) {
        cl->SetComputeRootShaderResourceView(7, next->GetGPUVirtualAddress());
        cl->SetComputeRoot32BitConstants(0, 48, &Pa, 0); cl->SetPipelineState(s.psoApply.Get());
        cl->Dispatch((in.dispW + 7) / 8, (in.dispH + 7) / 8, 1);
        D3D12_RESOURCE_BARRIER ub2{}; ub2.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub2.UAV.pResource = in.out; cl->ResourceBarrier(1, &ub2);
    }
    Trans(cl, prev, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    Trans(cl, next, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    {
        ComPtr<ID3D12GraphicsCommandList2> cl2;
        if (SUCCEEDED(cl->QueryInterface(IID_PPV_ARGS(&cl2)))) {
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER wp{ s.marker->GetGPUVirtualAddress(), in.f };
            D3D12_WRITEBUFFERIMMEDIATE_MODE md = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
            cl2->WriteBufferImmediate(1, &wp, &md);
        } else if (s.haveCl2) { s.haveCl2 = false; Log("genstyle: no ID3D12GraphicsCommandList2 -> readback after 4 frames"); }
    }
}
static void Release(CtxStyle& s) {
    for (int i = 0; i < 2; i++) { if (s.rb[i] && s.rbPtr[i]) s.rb[i]->Unmap(0, nullptr); if (s.resUp[i] && s.resPtr[i]) s.resUp[i]->Unmap(0, nullptr); }
    if (s.marker && s.markerPtr) s.marker->Unmap(0, nullptr);
}

// ------------------------------------------------------------------ settings + menu page
static void Load(const OptiPluginApi* a, OptiPlugin* p) {
    Cfg s;
    s.enabled = a->GetBool(p, "StyleEnabled", false); s.preset = std::clamp(a->GetInt(p, "StylePreset", 0), 0, kNumPresets - 1);
    a->GetString(p, "StylePrompt", s.prompt, sizeof s.prompt, kPresets[0].prompt);
    ApplyPreset(s, s.preset);
    s.strength = std::clamp(a->GetFloat(p, "StyleStrength", s.strength), 0.5f, 0.95f); s.cfg = std::clamp(a->GetFloat(p, "StyleGuidance", s.cfg), 1.0f, 5.0f);
    s.tile = std::clamp(a->GetFloat(p, "StyleStructure", s.tile), 0.4f, 1.0f); s.band = std::clamp(a->GetInt(p, "StyleBand", s.band), 0, 2);
    s.gain = std::clamp(a->GetFloat(p, "StyleAmount", 1.0f), 0.0f, 1.5f); s.alpha = std::clamp(a->GetFloat(p, "StyleTemporal", s.alpha), 0.5f, 0.98f);
    s.lumaOnly = a->GetBool(p, "StyleLumaOnly", false); s.chromaLim = std::clamp(a->GetFloat(p, "StyleChromaLimit", 0.20f), 0.0f, kChromaOff);
    s.brightComp = a->GetBool(p, "StyleBrightnessComp", true); s.res = std::clamp(a->GetInt(p, "StyleResolution", 1), 0, 2);
    s.hud = a->GetBool(p, "StyleHud", true); s.split = std::clamp(a->GetFloat(p, "StyleSplit", 0.0f), 0.0f, 0.9f);
    a->GetString(p, "StyleSidecarCmd", s.sidecarCmd, sizeof s.sidecarCmd, "");
    std::lock_guard<std::mutex> l(g_cfgMx); g_cfg = s;
}
static void Save(const OptiPluginApi* a, OptiPlugin* p) {
    const Cfg s = GetCfg();
    a->SetBool(p, "StyleEnabled", s.enabled); a->SetInt(p, "StylePreset", s.preset); a->SetString(p, "StylePrompt", s.prompt);
    a->SetFloat(p, "StyleStrength", s.strength); a->SetFloat(p, "StyleGuidance", s.cfg); a->SetFloat(p, "StyleStructure", s.tile); a->SetInt(p, "StyleBand", s.band);
    a->SetFloat(p, "StyleAmount", s.gain); a->SetFloat(p, "StyleTemporal", s.alpha); a->SetBool(p, "StyleLumaOnly", s.lumaOnly); a->SetFloat(p, "StyleChromaLimit", s.chromaLim);
    a->SetBool(p, "StyleBrightnessComp", s.brightComp); a->SetInt(p, "StyleResolution", s.res); a->SetBool(p, "StyleHud", s.hud); a->SetFloat(p, "StyleSplit", s.split);
    a->SetString(p, "StyleSidecarCmd", s.sidecarCmd);
}
static void LoadEnv() {   // smoke / harness without OptiScaler
    auto env = [](const char* k, const char* d) { char b[512]; DWORD n = GetEnvironmentVariableA(k, b, sizeof b); return std::string(n ? b : d); };
    Cfg s; s.enabled = atoi(env("OPENNR_STYLE", "0").c_str()) != 0; ApplyPreset(s, atoi(env("OPENNR_STYLE_PRESET", "0").c_str()));
    snprintf(s.prompt, sizeof s.prompt, "%s", env("OPENNR_STYLE_PROMPT", kPresets[0].prompt).c_str());
    s.strength = (float)atof(env("OPENNR_STYLE_STRENGTH", std::to_string(s.strength).c_str()).c_str()); s.cfg = (float)atof(env("OPENNR_STYLE_CFG", std::to_string(s.cfg).c_str()).c_str());
    s.tile = (float)atof(env("OPENNR_STYLE_TILE", std::to_string(s.tile).c_str()).c_str()); s.band = atoi(env("OPENNR_STYLE_BAND", std::to_string(s.band).c_str()).c_str());
    s.gain = (float)atof(env("OPENNR_STYLE_GAIN", "1").c_str()); s.alpha = (float)atof(env("OPENNR_STYLE_ALPHA", std::to_string(s.alpha).c_str()).c_str());
    s.lumaOnly = atoi(env("OPENNR_STYLE_LUMA", "0").c_str()) != 0; s.chromaLim = (float)atof(env("OPENNR_STYLE_CHROMA", "0.20").c_str());
    s.brightComp = atoi(env("OPENNR_STYLE_BRIGHT", "1").c_str()) != 0; s.res = atoi(env("OPENNR_STYLE_RES", "1").c_str());
    s.hud = atoi(env("OPENNR_STYLE_HUD", "1").c_str()) != 0; s.split = (float)atof(env("OPENNR_STYLE_SPLIT", "0").c_str()); s.zth = (float)atof(env("OPENNR_STYLE_ZTH", "0.1").c_str());
    std::lock_guard<std::mutex> l(g_cfgMx); g_cfg = s;
}
}   // namespace gs
extern "C" __declspec(dllexport) void OpenNR_StyleCtl(int allowRequest, int syncWaitMs) { gs::g_allowReq.store(allowRequest); gs::g_syncMs.store(syncWaitMs); }
extern "C" __declspec(dllexport) int OpenNR_StyleStatus(char* buf, int n, float* hz, float* genMs, float* latMs, uint32_t* arrivals) {
    if (buf && n > 0) snprintf(buf, (size_t)n, "%s", gs::UiStatus().c_str());
    if (hz) *hz = gs::g_uiHz.load(); if (genMs) *genMs = gs::g_uiGenMs.load(); if (latMs) *latMs = gs::g_uiLatMs.load(); if (arrivals) *arrivals = gs::g_uiArrivals.load();
    return gs::g_uiState.load();
}
