// [posecap 2026-12-02] Camera pose source for the burst capture: the Streamline constants the GAME passes every frame
// (slSetConstants: cameraPos/Right/Up/Fwd, cameraViewToClip, jitter, near/far/FOV). Same source in both CP paths:
//   rt_off: game -> slEvaluateFeature(DLSS)   -> sl.dlss   -> NGX (OptiScaler) -> OpenNR ffxDispatch
//   pt_on : game -> slEvaluateFeature(DLSS_D) -> sl.dlss_d -> NGX (OptiScaler) -> OpenNR_dlssd stub -> OpenNR ffxDispatch
// Hook = IAT patch of the game exe imports from sl.interposer.dll (slSetConstants, slEvaluateFeature): no code patching, chains to
// whatever the IAT pointed at (OptiScaler's own detours stay intact). slEvaluateFeature sets a thread-local "frame being evaluated", so
// a dispatch that runs inside it gets EXACTLY the constants of its own frame token (pose_source = sl_eval); otherwise the newest
// constants (sl_latest). Only struct layouts come from the Streamline headers (MIT, OptiScaler/external/streamline); nothing linked.
#pragma once
#include "sl.h"
#include <atomic>
#include <mutex>
#include <cstring>
#include <cmath>

namespace slpose {

struct Pose {
    bool ok = false; uint32_t slFrame = 0, viewport = 0; uint64_t seq = 0; double tSet = 0;
    float pos[3]{}, right[3]{}, up[3]{}, fwd[3]{}, v2c[16]{}, jit[2]{}, mvs[2]{};
    float nearZ = 0, farZ = 0, fov = 0, aspect = 0; int depthInv = -1, reset = -1, motionIncl = -1;
};
struct DispatchPose { Pose p; const char* src = "none"; uint32_t evalFrame = 0; uint32_t evalFeature = 0xffffffffu; double ageMs = -1; };

static std::mutex g_mx;
static constexpr int kRing = 32;
static Pose g_ring[kRing]; static uint64_t g_seq = 0;
static std::atomic<uint64_t> g_setCalls{ 0 }, g_evalCalls{ 0 };
static std::atomic<int> g_hookState{ 0 };   // 0 not tried, 1 hooked (>=1 import), -1 no sl.interposer import
static char g_hookMsg[192] = "pose hook not installed";
static thread_local int tl_evalDepth = 0; static thread_local uint32_t tl_evalFrame = 0, tl_evalFeature = 0xffffffffu;

using PFnSet = sl::Result(const sl::Constants&, const sl::FrameToken&, const sl::ViewportHandle&);
using PFnEval = sl::Result(sl::Feature, const sl::FrameToken&, const sl::BaseStructure**, uint32_t, sl::CommandBuffer*);
static PFnSet* o_set = nullptr; static PFnEval* o_eval = nullptr;

static double Ms() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER t; QueryPerformanceCounter(&t); return double(t.QuadPart) * 1000.0 / double(f.QuadPart); }
static bool Fin3(const sl::float3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::fabs(v.x) < 1e30f && std::fabs(v.y) < 1e30f && std::fabs(v.z) < 1e30f; }
static int B(sl::Boolean b) { return b == sl::Boolean::eTrue ? 1 : b == sl::Boolean::eFalse ? 0 : -1; }

static bool CopyConsts(const sl::Constants& c, const sl::FrameToken& frame, const sl::ViewportHandle& vp, Pose* p) {
    __try {   // never let a bad pointer from the game kill it: the pose is optional
        p->slFrame = (uint32_t)frame; p->viewport = (uint32_t)vp;
        memcpy(p->pos, &c.cameraPos, 12); memcpy(p->right, &c.cameraRight, 12); memcpy(p->up, &c.cameraUp, 12); memcpy(p->fwd, &c.cameraFwd, 12);
        memcpy(p->v2c, &c.cameraViewToClip, 64); memcpy(p->jit, &c.jitterOffset, 8); memcpy(p->mvs, &c.mvecScale, 8);
        p->nearZ = c.cameraNear; p->farZ = c.cameraFar; p->fov = c.cameraFOV; p->aspect = c.cameraAspectRatio;
        p->depthInv = B(c.depthInverted); p->reset = B(c.reset); p->motionIncl = B(c.cameraMotionIncluded);
        p->ok = Fin3(c.cameraPos) && Fin3(c.cameraFwd) && Fin3(c.cameraRight) && Fin3(c.cameraUp);
        return true;
    } __except (1) { return false; }
}
static sl::Result hkSet(const sl::Constants& c, const sl::FrameToken& frame, const sl::ViewportHandle& vp) {
    g_setCalls++;
    Pose p; p.tSet = Ms();
    if (CopyConsts(c, frame, vp, &p)) { std::lock_guard<std::mutex> l(g_mx); p.seq = ++g_seq; g_ring[p.seq % kRing] = p; }
    return o_set(c, frame, vp);
}
static uint32_t FrameIdx(const sl::FrameToken& frame) { __try { return (uint32_t)frame; } __except (1) { return 0; } }
static sl::Result hkEval(sl::Feature f, const sl::FrameToken& frame, const sl::BaseStructure** in, uint32_t n, sl::CommandBuffer* cb) {
    g_evalCalls++;
    const int d0 = tl_evalDepth; const uint32_t f0 = tl_evalFrame, ft0 = tl_evalFeature;
    const uint32_t fi = FrameIdx(frame);
    tl_evalDepth = d0 + 1; tl_evalFrame = fi; tl_evalFeature = f;
    sl::Result r = o_eval(f, frame, in, n, cb);
    tl_evalDepth = d0; tl_evalFrame = f0; tl_evalFeature = ft0;
    return r;
}

// patch one IAT entry of module m that imports 'fn' from sl.interposer.dll
static void* PatchIat(HMODULE m, const char* fn, void* hook) {
    auto* b = (uint8_t*)m; auto* dos = (IMAGE_DOS_HEADER*)b; if (dos->e_magic != IMAGE_DOS_SIGNATURE) return nullptr;
    auto* nt = (IMAGE_NT_HEADERS*)(b + dos->e_lfanew); auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return nullptr;
    for (auto* id = (IMAGE_IMPORT_DESCRIPTOR*)(b + dir.VirtualAddress); id->Name; id++) {
        if (_stricmp((const char*)(b + id->Name), "sl.interposer.dll") != 0) continue;
        auto* names = (IMAGE_THUNK_DATA*)(b + (id->OriginalFirstThunk ? id->OriginalFirstThunk : id->FirstThunk));
        auto* iat = (IMAGE_THUNK_DATA*)(b + id->FirstThunk);
        for (; names->u1.AddressOfData; names++, iat++) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            auto* ibn = (IMAGE_IMPORT_BY_NAME*)(b + names->u1.AddressOfData);
            if (strcmp((const char*)ibn->Name, fn) != 0) continue;
            void* old = (void*)iat->u1.Function; if (old == hook) return nullptr;
            DWORD prot = 0; if (!VirtualProtect(&iat->u1.Function, sizeof(void*), PAGE_READWRITE, &prot)) return nullptr;
            InterlockedExchangePointer((PVOID*)&iat->u1.Function, hook);
            VirtualProtect(&iat->u1.Function, sizeof(void*), prot, &prot);
            return old;
        }
    }
    return nullptr;
}
// idempotent; returns 1 hooked, -1 not available. Logs once through 'log'.
static int Install(void (*log)(const char*)) {
    static std::once_flag once;
    std::call_once(once, [&] {
        HMODULE exe = GetModuleHandleW(nullptr);
        void* os = PatchIat(exe, "slSetConstants", (void*)&hkSet);
        if (os) o_set = (PFnSet*)os;
        void* oe = o_set ? PatchIat(exe, "slEvaluateFeature", (void*)&hkEval) : nullptr;
        if (oe) o_eval = (PFnEval*)oe;
        g_hookState = o_set ? 1 : -1;
        snprintf(g_hookMsg, sizeof g_hookMsg, "pose hook: slSetConstants %s, slEvaluateFeature %s (IAT of game exe, sl.interposer.dll)",
                 o_set ? "OK" : "NOT FOUND", o_eval ? "OK" : "NOT FOUND");
        log(g_hookMsg);
    });
    return g_hookState.load();
}
// pose for the dispatch running on this thread right now
static DispatchPose ForDispatch() {
    DispatchPose d; d.evalFrame = tl_evalFrame; d.evalFeature = tl_evalFeature;
    std::lock_guard<std::mutex> l(g_mx);
    if (!g_seq) return d;
    const Pose* best = nullptr;
    if (tl_evalDepth > 0) for (int i = 0; i < kRing; i++) { const Pose& p = g_ring[i]; if (p.seq && p.slFrame == tl_evalFrame && (!best || p.seq > best->seq)) best = &p; }
    if (best) d.src = "sl_eval";
    else { best = &g_ring[g_seq % kRing]; d.src = tl_evalDepth > 0 ? "sl_latest_noframe" : "sl_latest"; }
    d.p = *best; d.ageMs = Ms() - best->tSet;
    if (!d.p.ok) d.src = "sl_invalid";
    return d;
}
}   // namespace slpose
