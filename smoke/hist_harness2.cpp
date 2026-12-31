// Harness v2 for the OpenNR hist path, closer to the game:
//  - 1 or 2 FFX contexts (flags 0x29 and 0x9, like RoboCop), both dispatched every frame
//  - chain from OPENNR_CHAIN (0 = FSR), full FfxApiResource descriptions
//  - command lists recorded and submitted without a per-frame flush (OPENNR_INFLIGHT frames in flight, default 3)
//  - random reset flags (OPENNR_RESET_PCT, default 5)
//  - optional ReShade: OPENNR_RESHADE=<path to ReShade64.dll> is loaded before device creation (hooks D3D12)
//  - optional churn thread (OPENNR_CHURN=1): creates/releases resources + GetDevice like game streaming threads
// usage: opennr_hist_harness2.exe <OpenNR.dll> [W] [H] [frames]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>
#include <cstdio>
#include <chrono>
#include <thread>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
using Microsoft::WRL::ComPtr;
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = 620; __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); fflush(stdout); TerminateProcess(GetCurrentProcess(), 1); } } while (0)
static uint16_t H16(float f) {
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00);
    uint32_t h = s | (e << 10) | (m >> 13); uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return (uint16_t)h;
}
static float F16(uint16_t h) {
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) x = s; else if (e == 31) x = s | 0x7f800000 | (m << 13); else x = s | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &x, 4); return f;
}
static DWORD EnvI(const char* k, DWORD d) { char b[64] = {}; return GetEnvironmentVariableA(k, b, sizeof b) ? (DWORD)atoi(b) : d; }
static std::atomic<int> g_alive{ 1 }; static std::atomic<ULONGLONG> g_kick{ 0 }; static std::atomic<int> g_frame{ -1 };
static void Watchdog(DWORD stallMs, DWORD totalMs) {
    const ULONGLONG t0 = GetTickCount64();
    while (g_alive.load()) {
        ULONGLONG now = GetTickCount64(), k = g_kick.load();
        if (now - t0 > totalMs || (k && now > k && now - k > stallMs)) {
            printf("{\"timeout\": \"%s\", \"frame\": %d, \"idle_ms\": %llu}\n", now - t0 > totalMs ? "overall" : "stall", g_frame.load(), (unsigned long long)(now - k));
            HANDLE f = CreateFileA("harness_hang.dmp", GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
            if (f != INVALID_HANDLE_VALUE) { BOOL ok = MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f, (MINIDUMP_TYPE)(MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules), nullptr, nullptr, nullptr); CloseHandle(f); printf("{\"dump\": %d}\n", ok ? 1 : 0); }
            fflush(stdout); TerminateProcess(GetCurrentProcess(), 5);
        }
        Sleep(100);
    }
}
typedef int (*PfnStatsN)(int, float*, uint32_t*, int*, uint32_t*, uint32_t*, uint32_t*);

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s OpenNR.dll [W] [H] [frames]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int W = argc > 2 ? atoi(argv[2]) : 2560, H = argc > 3 ? atoi(argv[3]) : 1440, frames = argc > 4 ? atoi(argv[4]) : 1200;
    const int nCtx = (int)EnvI("OPENNR_CTXS", 2), inflight = std::max(1, (int)EnvI("OPENNR_INFLIGHT", 3)), resetPct = (int)EnvI("OPENNR_RESET_PCT", 5);
    const bool churn = EnvI("OPENNR_CHURN", 1) != 0;
    std::thread(Watchdog, EnvI("OPENNR_WATCHDOG_MS", 20000), EnvI("OPENNR_WATCHDOG_TOTAL_MS", 900000)).detach();
    g_kick = GetTickCount64() + 40000;
    char rs[MAX_PATH] = {};
    if (GetEnvironmentVariableA("OPENNR_RESHADE", rs, sizeof rs)) {
        HMODULE r = LoadLibraryA(rs); DWORD le = GetLastError(); printf("{\"reshade\": \"%s\", \"loaded\": %d, \"err\": %lu}\n", rs, r ? 1 : 0, r ? 0ul : (unsigned long)le);
    }
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; CK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 add; ad->GetDesc1(&add);
    printf("{\"adapter\": \"%ls\", \"W\": %d, \"H\": %d, \"frames\": %d, \"ctxs\": %d, \"inflight\": %d, \"reset_pct\": %d, \"churn\": %d}\n", add.Description, W, H, frames, nCtx, inflight, resetPct, churn ? 1 : 0);
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    const int NA = inflight * nCtx + 1;
    std::vector<ComPtr<ID3D12CommandAllocator>> alc(NA); std::vector<ComPtr<ID3D12GraphicsCommandList>> cls(NA); std::vector<UINT64> alcFence(NA, 0);
    for (int i = 0; i < NA; i++) { CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc[i]))); CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc[i].Get(), nullptr, IID_PPV_ARGS(&cls[i]))); cls[i]->Close(); }
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto waitFence = [&](UINT64 v, DWORD ms, const char* tag) -> int {
        if (fence->GetCompletedValue() >= v) return 0;
        fence->SetEventOnCompletion(v, ev);
        DWORD w = WaitForSingleObject(ev, ms);
        HRESULT rr = dev->GetDeviceRemovedReason();
        if (FAILED(rr)) { printf("{\"device_removed\": \"0x%08lx\", \"at\": \"%s\"}\n", (unsigned long)rr, tag); return 3; }
        if (w == WAIT_TIMEOUT) { printf("{\"timeout\": \"fence\", \"at\": \"%s\"}\n", tag); return 5; }
        return 0;
    };
    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& r) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r))); };
    ComPtr<ID3D12Resource> tCol, tDep, tMv, tOut[2];
    tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tCol);
    tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tDep);
    tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv);
    for (int i = 0; i < 2; i++) tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut[i]);
    auto pitch = [](UINT w, UINT bpp) { return (w * bpp + 255u) & ~255u; };
    const UINT rowC = pitch((UINT)W, 8), rowD = pitch((UINT)W, 4), rowM = pitch((UINT)W, 4);
    const UINT64 upSize = UINT64(rowC) * H + UINT64(rowD) * H + UINT64(rowM) * H;
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC ubd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, upSize, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    ComPtr<ID3D12Resource> up; CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &ubd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up)));
    uint8_t* upPtr = nullptr; CK(up->Map(0, nullptr, (void**)&upPtr));
    char mvb[32] = {}; const float mvPx = GetEnvironmentVariableA("OPENNR_MV_PX", mvb, sizeof mvb) ? (float)atof(mvb) : 2.0f;   // [voxmem] 0 = static scene
    for (int y = 0; y < H; y++) {
        auto* c = (uint16_t*)(upPtr + size_t(rowC) * y); auto* d = (float*)(upPtr + size_t(rowC) * H + size_t(rowD) * y);
        auto* m = (uint16_t*)(upPtr + size_t(rowC) * H + size_t(rowD) * H + size_t(rowM) * y);
        for (int x = 0; x < W; x++) {
            float u = float(x) / W, v = float(y) / H;
            float chk = ((x / 32 + y / 32) & 1) ? 0.15f : 0.0f;
            c[x * 4 + 0] = H16(0.15f + 0.6f * u + chk); c[x * 4 + 1] = H16(0.1f + 0.6f * v); c[x * 4 + 2] = H16(0.2f + 0.25f * (0.5f + 0.5f * sinf((u + v) * 25.f))); c[x * 4 + 3] = H16(1.f);
            d[x] = 0.05f + 0.5f * v;  m[x * 2 + 0] = H16(mvPx); m[x * 2 + 1] = H16(0.0f);
        }
    }
    {
        auto& cl = cls[NA - 1]; alc[NA - 1]->Reset(); cl->Reset(alc[NA - 1].Get(), nullptr);
        auto copy = [&](ID3D12Resource* dst, DXGI_FORMAT fmt, UINT64 off, UINT row) {
            D3D12_TEXTURE_COPY_LOCATION s{ up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; s.PlacedFootprint = { off, { fmt, (UINT)W, (UINT)H, 1, row } };
            D3D12_TEXTURE_COPY_LOCATION d{ dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr); };
        copy(tCol.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, rowC); copy(tDep.Get(), DXGI_FORMAT_R32_FLOAT, UINT64(rowC) * H, rowD); copy(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, UINT64(rowC) * H + UINT64(rowD) * H, rowM);
        D3D12_RESOURCE_BARRIER b[3]{}; ID3D12Resource* rr[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
        for (int i = 0; i < 3; i++) { b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[i].Transition = { rr[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }; }
        cl->ResourceBarrier(3, b); cl->Close(); ID3D12CommandList* l0[] = { cl.Get() }; q->ExecuteCommandLists(1, l0); q->Signal(fence.Get(), ++fv);
        if (waitFence(fv, 15000, "upload")) return 3;
    }
    HMODULE mod = LoadLibraryA(argv[1]); if (!mod) { printf("cannot load %s (%lu)\n", argv[1], GetLastError()); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(mod, "ffxCreateContext");
    auto dispatch = (PfnFfxDispatch)GetProcAddress(mod, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(mod, "ffxDestroyContext");
    auto statsN = (PfnStatsN)GetProcAddress(mod, "OpenNR_GetStatsN");
    auto setEnabled = (void(*)(int))GetProcAddress(mod, "OpenNR_SetEnabled");
    auto statusN = (int(*)(int, char*, int))GetProcAddress(mod, "OpenNR_GetStatusN");
    auto voxPose = (int(*)(int, float*))GetProcAddress(mod, "OpenNR_GetVoxPose");
    const int toggleEvery = (int)EnvI("OPENNR_TOGGLE_EVERY", 0), toggleFrom = (int)EnvI("OPENNR_TOGGLE_FROM", 120);
    const bool syncOn = EnvI("OPENNR_SYNC", 0) != 0;
    bool enabledNow = true; int toggles = 0, toggleFails = 0; uint32_t phaseProc[2] = {};
    if (!create || !dispatch || !destroy) { printf("missing ffx exports\n"); return 1; }
    const uint32_t flagsOf[2] = { 0x29, 0x9 };
    ffxContext ctx[2] = {};
    const int recreateEvery = (int)EnvI("OPENNR_RECREATE_EVERY", 0);   // destroy + re-create ctx 0 (network/res switch)
    int recreates = 0;
    for (int k = 0; k < nCtx; k++) {
        ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
        ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
        cd.flags = flagsOf[k]; cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
        auto r = create(&ctx[k], &cd.header, nullptr); printf("{\"create\": %u, \"ctx\": %d, \"flags\": \"0x%x\"}\n", r, k, flagsOf[k]);
        if (r || !ctx[k]) return 1;
    }
    std::atomic<bool> churnRun{ churn };
    std::atomic<uint64_t> churnN{ 0 };
    std::thread churnT;
    if (churn) churnT = std::thread([&] {   // game-like streaming thread: create / GetDevice / release resources
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 65536, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
        while (churnRun) {
            ComPtr<ID3D12Resource> r;
            if (SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)))) {
                ComPtr<ID3D12Device> d2; r->GetDevice(IID_PPV_ARGS(&d2)); r->SetName(L"churn"); churnN++;
            }
            Sleep(0);
        }
    });
    std::mt19937 rng(1234);
    auto t0 = std::chrono::steady_clock::now();
    int ai = 0;
    for (int i = 0; i < frames; i++) {
        g_frame = i; g_kick = GetTickCount64();
        if (toggleEvery > 0 && setEnabled && statsN && i >= toggleFrom && (i - toggleFrom) % toggleEvery == 0) {
            if (i > toggleFrom) {   // check the phase that just ended (both contexts)
                q->Signal(fence.Get(), ++fv); waitFence(fv, 20000, "toggle");
                Sleep(30);   // let the ORT thread run one loop
                for (int k = 0; k < nCtx; k++) {
                    float ms = 0; uint32_t proc = 0, pub = 0, rs2 = 0, fr = 0; int lag = 0; statsN(k, &ms, &proc, &lag, &pub, &rs2, &fr);
                    char st[128] = {}; if (statusN) statusN(k, st, sizeof st);
                    const uint32_t dp = proc - phaseProc[k];
                    bool good = enabledNow ? (strcmp(st, "running") == 0 && dp >= (uint32_t)toggleEvery / 2 && (!syncOn || lag <= 1))
                                           : (strcmp(st, "disabled") == 0);
                    if (!good) { toggleFails++; printf("{\"toggle_fail\": %d, \"ctx\": %d, \"enabled\": %d, \"status\": \"%s\", \"processed_in_phase\": %u, \"lag\": %d}\n", toggles, k, enabledNow ? 1 : 0, st, dp, lag); fflush(stdout); }
                }
            }
            enabledNow = !enabledNow; setEnabled(enabledNow ? 1 : 0); toggles++;
            for (int k = 0; k < nCtx; k++) { float ms; uint32_t proc = 0, a, b2, c2; int lg; statsN(k, &ms, &proc, &lg, &a, &b2, &c2); phaseProc[k] = proc; }
        }
        if (recreateEvery > 0 && i > 0 && i % recreateEvery == 0) {
            q->Signal(fence.Get(), ++fv); if (int e = waitFence(fv, 20000, "recreate")) return e;
            destroy(&ctx[0], nullptr);
            ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
            ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
            cd.flags = flagsOf[0]; cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
            auto r = create(&ctx[0], &cd.header, nullptr); recreates++;
            printf("{\"recreate\": %d, \"rc\": %u, \"frame\": %d}\n", recreates, r, i); fflush(stdout);
            if (r || !ctx[0]) return 1;
        }
        for (int k = 0; k < nCtx; k++) {
            int a = ai; ai = (ai + 1) % (NA - 1);
            if (int e = waitFence(alcFence[a], 20000, "alloc")) { printf("{\"frame\": %d}\n", i); return e; }
            alc[a]->Reset(); auto& cl = cls[a]; cl->Reset(alc[a].Get(), nullptr);
            ffxDispatchDescUpscale dd{}; dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; dd.commandList = cl.Get();
            dd.color = ffxApiGetResourceDX12(tCol.Get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
            dd.depth = ffxApiGetResourceDX12(tDep.Get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
            dd.motionVectors = ffxApiGetResourceDX12(tMv.Get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
            dd.output = ffxApiGetResourceDX12(tOut[k].Get(), FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
            dd.motionVectorScale = { 1, 1 }; dd.renderSize = { (uint32_t)W, (uint32_t)H }; dd.upscaleSize = { (uint32_t)W, (uint32_t)H };
            dd.preExposure = 1; dd.frameTimeDelta = 16.6f; dd.cameraNear = 1000.f; dd.cameraFar = 0.1f; dd.cameraFovAngleVertical = 1.0f; dd.viewSpaceToMetersFactor = 1.f;
            dd.reset = (i == 0) || (int)(rng() % 100) < resetPct;
            auto r = dispatch(&ctx[k], &dd.header);
            if (r) { printf("{\"dispatch_error\": %u, \"frame\": %d, \"ctx\": %d}\n", r, i, k); return 1; }
            CK(cl->Close()); ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1);
            q->Signal(fence.Get(), ++fv); alcFence[a] = fv;
        }
        if (i < 3 || i % 100 == 0 || i == frames - 1) {
            for (int k = 0; k < nCtx && statsN; k++) {
                float ms = 0; uint32_t proc = 0, pub = 0, rs2 = 0, fr = 0; int lag = 0; statsN(k, &ms, &proc, &lag, &pub, &rs2, &fr);
                printf("{\"frame\": %d, \"ctx\": %d, \"net_ms\": %.2f, \"processed\": %u, \"published\": %u, \"lag\": %d, \"resets\": %u, \"gpu_done\": %llu, \"churn\": %llu}\n", i, k, ms, proc, pub, lag, rs2, (unsigned long long)fence->GetCompletedValue(), (unsigned long long)churnN.load());
                float pz[6] = {}; if (voxPose && EnvI("OPENNR_VOXMEM", 0) && voxPose(k, pz))
                    printf("{\"frame\": %d, \"ctx\": %d, \"pose_valid\": %.0f, \"rel_rms\": %.4f, \"n\": %.0f, \"tracked\": %.0f, \"pose_resets\": %.0f, \"fit_fails\": %.0f}\n", i, k, pz[0], pz[1], pz[2], pz[3], pz[4], pz[5]);
            }
        }
    }
    churnRun = false; if (churnT.joinable()) churnT.join();
    if (int e = waitFence(fv, 20000, "final")) return e;
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // read back output of ctx 0
    D3D12_HEAP_PROPERTIES rh{ D3D12_HEAP_TYPE_READBACK };
    D3D12_RESOURCE_DESC rbd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, UINT64(rowC) * H + 256, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    ComPtr<ID3D12Resource> rb; CK(dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)));
    {
        auto& cl = cls[NA - 1]; alc[NA - 1]->Reset(); cl->Reset(alc[NA - 1].Get(), nullptr);
        D3D12_RESOURCE_BARRIER t{}; t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; t.Transition = { tOut[0].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
        cl->ResourceBarrier(1, &t);
        D3D12_TEXTURE_COPY_LOCATION s{ tOut[0].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; D3D12_TEXTURE_COPY_LOCATION d{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
        d.PlacedFootprint = { 0, { DXGI_FORMAT_R16G16B16A16_FLOAT, (UINT)W, (UINT)H, 1, (UINT)rowC } };
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr); cl->Close(); ID3D12CommandList* l0[] = { cl.Get() }; q->ExecuteCommandLists(1, l0); q->Signal(fence.Get(), ++fv);
        if (int e = waitFence(fv, 20000, "readback")) return e;
    }
    uint8_t* o = nullptr; rb->Map(0, nullptr, (void**)&o);
    double sum = 0, sum2 = 0, dsum = 0; int nnan = 0; uint64_t hsh = 1469598103934665603ull;
    for (int y = 0; y < H; y++) { auto* rr = (uint16_t*)(o + size_t(rowC) * y); auto* src = (uint16_t*)(upPtr + size_t(rowC) * y);
        for (int x = 0; x < W; x++) for (int c = 0; c < 3; c++) { float v = F16(rr[x * 4 + c]); if (!std::isfinite(v)) { nnan++; continue; } sum += v; sum2 += v * v; dsum += fabs(v - F16(src[x * 4 + c])); hsh = (hsh ^ rr[x * 4 + c]) * 1099511628211ull; } }
    const double n = double(W) * H * 3, mean = sum / n;
    bool ok = nnan == 0;
    uint32_t minProc = 0xffffffff;
    for (int k = 0; k < nCtx && statsN; k++) { float ms = 0; uint32_t proc = 0, pub = 0, rs2 = 0, fr = 0; int lag = 0; statsN(k, &ms, &proc, &lag, &pub, &rs2, &fr); minProc = std::min(minProc, proc);
        printf("{\"final_ctx\": %d, \"processed\": %u, \"published\": %u, \"lag\": %d, \"net_ms\": %.2f, \"resets\": %u, \"frames\": %u}\n", k, proc, pub, lag, ms, rs2, fr); }
    if (toggleEvery > 0) { printf("{\"toggles\": %d, \"toggle_fails\": %d}\n", toggles, toggleFails); ok = ok && toggleFails == 0 && toggles > 0; }
    ok = ok && minProc >= (uint32_t)std::max(20, toggleEvery > 0 ? frames / 40 : frames / 10);
    printf("{\"frames\": %d, \"wall_s\": %.1f, \"fps\": %.1f, \"out_mean\": %.5f, \"out_var\": %.6f, \"mean_abs_vs_input\": %.6f, \"out_hash\": \"%016llx\", \"nan\": %d, \"min_processed\": %u, \"ok\": %s}\n",
        frames, wall, frames / wall, mean, sum2 / n - mean * mean, dsum / n, (unsigned long long)hsh, nnan, minProc, ok ? "true" : "false");
    for (int k = 0; k < nCtx; k++) destroy(&ctx[k], nullptr);
    printf("{\"destroyed\": %d}\n", nCtx);
    g_alive = 0;
    return ok ? 0 : 4;
}
