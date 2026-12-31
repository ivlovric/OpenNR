// Stress test: 100x create / evaluate / destroy of OpenNR contexts on a real D3D12 device.
// Checks that VRAM stays flat (session is cached globally; per-context tensors are freed)
// and that a burst of creates without evaluate does not allocate sessions or crash.
// usage: opennr_stress.exe <dll> [W H frames_per_ctx cycles]
// env: OPENNR_CHAIN (default 1 = passthrough), OPENNR_NET, OPENNR_RES, OPENNR_DEBUG
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <thread>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
static LONG WINAPI Crash(EXCEPTION_POINTERS* e) {
    HANDLE p = GetCurrentProcess(); SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_DEFERRED_LOADS); SymInitialize(p, nullptr, TRUE);
    printf("{\"exception\": \"0x%08lx\", \"thread\": %lu}\n", e->ExceptionRecord->ExceptionCode, GetCurrentThreadId());
    CONTEXT c = *e->ContextRecord; STACKFRAME64 f{}; f.AddrPC.Offset = c.Rip; f.AddrPC.Mode = AddrModeFlat; f.AddrFrame.Offset = c.Rbp; f.AddrFrame.Mode = AddrModeFlat; f.AddrStack.Offset = c.Rsp; f.AddrStack.Mode = AddrModeFlat;
    for (int i = 0; i < 24 && StackWalk64(IMAGE_FILE_MACHINE_AMD64, p, GetCurrentThread(), &f, &c, nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr); i++) {
        char buf[sizeof(SYMBOL_INFO) + 256] = {}; auto* si = (SYMBOL_INFO*)buf; si->SizeOfStruct = sizeof(SYMBOL_INFO); si->MaxNameLen = 255; DWORD64 d = 0;
        HMODULE m = nullptr; char mn[MAX_PATH] = "?"; GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)f.AddrPC.Offset, &m); if (m) GetModuleFileNameA(m, mn, MAX_PATH);
        IMAGEHLP_LINE64 ln{ sizeof(ln) }; DWORD dl = 0; bool hasLine = SymGetLineFromAddr64(p, f.AddrPC.Offset, &dl, &ln);
        printf("  #%d %s!%s+0x%llx %s:%lu\n", i, strrchr(mn, '\\') ? strrchr(mn, '\\') + 1 : mn, SymFromAddr(p, f.AddrPC.Offset, &d, si) ? si->Name : "?", (unsigned long long)d, hasLine ? ln.FileName : "", hasLine ? ln.LineNumber : 0);
    }
    fflush(stdout); TerminateProcess(p, 9); return EXCEPTION_EXECUTE_HANDLER;
}
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
using Microsoft::WRL::ComPtr;
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = 620; __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)

static uint64_t VramMB(ID3D12Device* d, uint64_t* budget = nullptr) {
    if (budget) *budget = 0;
    if (!d) return 0;
    ComPtr<IDXGIFactory4> fac; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) return 0;
    ComPtr<IDXGIAdapter3> ad; if (FAILED(fac->EnumAdapterByLuid(d->GetAdapterLuid(), IID_PPV_ARGS(&ad)))) return 0;
    DXGI_QUERY_VIDEO_MEMORY_INFO inf{}; if (FAILED(ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &inf))) return 0;
    if (budget) *budget = inf.Budget / 1048576ull;
    return inf.CurrentUsage / 1048576ull;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s dll [W H frames_per_ctx cycles]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0); SetUnhandledExceptionFilter(Crash);
    if (GetEnvironmentVariableA("OPENNR_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); printf("{\"debug_layer\": 1}\n"); }
    }
    // Default passthrough so the test does not depend on the real FSR dll; set OPENNR_CHAIN=0 to also exercise chained FSR.
    if (GetEnvironmentVariableA("OPENNR_CHAIN", nullptr, 0) == 0) SetEnvironmentVariableA("OPENNR_CHAIN", "2");  // bilinear debug (safe default)
    if (GetEnvironmentVariableA("OPENNR_APPLY", nullptr, 0) == 0) SetEnvironmentVariableA("OPENNR_APPLY", "0");
    const int W = argc > 2 ? atoi(argv[2]) : 640;
    const int H = argc > 3 ? atoi(argv[3]) : 360;
    const int frames = argc > 4 ? atoi(argv[4]) : 8;
    const int cycles = argc > 5 ? atoi(argv[5]) : 100;
    const int burst = 35;

    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; CK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 add; ad->GetDesc1(&add); printf("{\"adapter\": \"%ls\"}\n", add.Description);
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alc; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc.Get(), nullptr, IID_PPV_ARGS(&cl)));
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() {
        q->Signal(fence.Get(), ++fv); fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 10000);
        HRESULT rr = dev->GetDeviceRemovedReason(); if (FAILED(rr)) { printf("{\"device_removed\": \"0x%08lx\"}\n", (unsigned long)rr); exit(3); }
    };
    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& r) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)); };
    ComPtr<ID3D12Resource> tCol, tDep, tMv, tOut;
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tCol));
    CK(tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tDep));
    CK(tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv));
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut));
    const UINT64 rowC = ((UINT64)W * 8 + 255) & ~255ull, rowD = ((UINT64)W * 4 + 255) & ~255ull, up = rowC * H + rowD * H * 2;
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD }; D3D12_RESOURCE_DESC bd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, up, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
    ComPtr<ID3D12Resource> ub; CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ub)));
    uint8_t* p = nullptr; ub->Map(0, nullptr, (void**)&p);
    for (int y = 0; y < H; y++) {
        auto* r = (uint16_t*)(p + rowC * y);
        for (int x = 0; x < W; x++) { r[x * 4 + 0] = 0x3C00; r[x * 4 + 1] = 0x3C00; r[x * 4 + 2] = 0x3C00; r[x * 4 + 3] = 0x3C00; } // 1.0 half
        float d = 0.5f; memcpy(p + rowC * H + rowD * y, std::vector<float>(W, d).data(), size_t(W) * 4);
        memset(p + rowC * H + rowD * H + rowD * y, 0, size_t(W) * 4);
    }
    auto copy = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT64 off, UINT64 row) {
        D3D12_TEXTURE_COPY_LOCATION d{ t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; d.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION s{ ub.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; s.PlacedFootprint = { off, { f, (UINT)W, (UINT)H, 1, (UINT)row } };
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr); };
    copy(tCol.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, rowC); copy(tDep.Get(), DXGI_FORMAT_R32_FLOAT, rowC * H, rowD); copy(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, rowC * H + rowD * H, rowD);
    D3D12_RESOURCE_BARRIER b[3] = {};
    ID3D12Resource* rs[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
    for (int i = 0; i < 3; i++) { b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[i].Transition = { rs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }; }
    cl->ResourceBarrier(3, b); cl->Close(); ID3D12CommandList* l0[] = { cl.Get() }; q->ExecuteCommandLists(1, l0); flush();

    HMODULE m = LoadLibraryA(argv[1]); if (!m) { printf("cannot load %s (%lu)\n", argv[1], GetLastError()); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext");
    auto dispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
    auto stats = (void (*)(float*, uint32_t*, int*))GetProcAddress(m, "OpenNR_GetStats");
    auto reentry = (int (*)())GetProcAddress(m, "OpenNR_TestReentryGuard");
    if (!create || !dispatch || !destroy) { printf("{\"missing_exports\": 1}\n"); return 1; }
    if (!reentry) { printf("{\"missing_reentry_export\": 1}\n"); return 1; }
    int rg = reentry();
    printf("{\"reentry_guard\": %d}\n", rg);
    if (rg != 1) { printf("{\"reentry_guard_failed\": 1}\n"); return 1; }

    auto makeDesc = [&](ffxCreateBackendDX12Desc& be, ffxCreateContextDescUpscale& cd) {
        be = {}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
        cd = {}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
        cd.flags = FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE | FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
        cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
    };
    auto oneDispatch = [&](ffxContext* ctx) -> uint32_t {
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
        ffxDispatchDescUpscale dd{}; dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; dd.commandList = cl.Get();
        dd.color.resource = tCol.Get(); dd.depth.resource = tDep.Get(); dd.motionVectors.resource = tMv.Get(); dd.output.resource = tOut.Get();
        dd.motionVectorScale = { 1, 1 }; dd.renderSize = { (uint32_t)W, (uint32_t)H }; dd.upscaleSize = { (uint32_t)W, (uint32_t)H }; dd.preExposure = 1; dd.frameTimeDelta = 16.6f;
        uint32_t r = dispatch(ctx, &dd.header);
        HRESULT hc = cl->Close(); if (FAILED(hc)) { printf("{\"close_failed\": \"0x%08lx\"}\n", (unsigned long)hc); return 0xFFFFFFFFu; }
        ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1); flush();
        return r;
    };

    uint64_t budget = 0;
    const uint64_t vram0 = VramMB(dev.Get(), &budget);
    printf("{\"phase\": \"baseline\", \"vram_mb\": %llu, \"budget_mb\": %llu, \"cycles\": %d, \"burst\": %d, \"frames_per_ctx\": %d, \"wh\": [%d, %d]}\n",
           (unsigned long long)vram0, (unsigned long long)budget, cycles, burst, frames, W, H);

    // --- burst of creates without evaluate (reproduces OptiScaler settings-change storm) ---
    std::vector<ffxContext> many(burst, nullptr);
    uint64_t vramBurstPeak = vram0;
    for (int i = 0; i < burst; i++) {
        ffxCreateBackendDX12Desc be; ffxCreateContextDescUpscale cd; makeDesc(be, cd);
        uint32_t r = create(&many[i], &cd.header, nullptr);
        if (r) { printf("{\"burst_create_error\": %u, \"i\": %d}\n", r, i); return 1; }
        vramBurstPeak = std::max(vramBurstPeak, VramMB(dev.Get()));
    }
    const uint64_t vramBurst = VramMB(dev.Get());
    for (int i = 0; i < burst; i++) { destroy(&many[i], nullptr); many[i] = nullptr; }
    // give DXGI a tick to retire the (should be tiny) create-only contexts
    flush(); std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const uint64_t vramAfterBurst = VramMB(dev.Get());
    printf("{\"phase\": \"burst_create_only\", \"n\": %d, \"vram_mb\": %llu, \"peak_mb\": %llu, \"after_destroy_mb\": %llu, \"delta_vs_baseline_mb\": %lld}\n",
           burst, (unsigned long long)vramBurst, (unsigned long long)vramBurstPeak, (unsigned long long)vramAfterBurst,
           (long long)vramAfterBurst - (long long)vram0);

    // --- 100x create + evaluate + destroy ---
    uint64_t vramAfterFirst = 0, vramMax = 0, vramMinAfter = UINT64_MAX, vramLast = 0;
    uint32_t processedTotal = 0, lastProcessed = 0;
    int fails = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int cyc = 0; cyc < cycles; cyc++) {
        ffxCreateBackendDX12Desc be; ffxCreateContextDescUpscale cd; makeDesc(be, cd);
        ffxContext ctx = nullptr;
        uint32_t r = create(&ctx, &cd.header, nullptr);
        if (r || !ctx) { printf("{\"create_error\": %u, \"cycle\": %d}\n", r, cyc); return 1; }
        for (int i = 0; i < frames; i++) {
            r = oneDispatch(&ctx);
            if (r) { printf("{\"dispatch_error\": %u, \"cycle\": %d, \"frame\": %d}\n", r, cyc, i); fails++; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        float ms = 0; uint32_t proc = 0; int lag = 0; if (stats) stats(&ms, &proc, &lag);
        uint64_t vLive = VramMB(dev.Get());
        vramMax = std::max(vramMax, vLive);
        destroy(&ctx, nullptr);
        flush();
        uint64_t vDead = VramMB(dev.Get());
        vramLast = vDead;
        vramMinAfter = std::min(vramMinAfter, vDead);
        if (cyc == 0) vramAfterFirst = vDead;
        processedTotal += (proc > lastProcessed) ? (proc - lastProcessed) : proc;
        lastProcessed = proc;
        if (cyc < 3 || cyc == cycles - 1 || (cyc + 1) % 20 == 0)
            printf("{\"cycle\": %d, \"processed\": %u, \"net_ms\": %.2f, \"vram_live_mb\": %llu, \"vram_after_destroy_mb\": %llu}\n",
                   cyc, proc, ms, (unsigned long long)vLive, (unsigned long long)vDead);
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const long long drift = (long long)vramLast - (long long)vramAfterFirst;
    const long long burstCost = (long long)vramBurstPeak - (long long)vram0;
    // Session cache is expected to remain after the first evaluate. Drift after that should be small.
    // Burst of creates-without-evaluate should not allocate a session (~tens of MB at most for FSR/bookkeeping).
    const bool flat = llabs(drift) <= 64;          // 64 MB tolerance for DXGI allocator noise
    const bool burstOk = burstCost <= 256;         // 35 contexts, no tensors/session
    printf("{\"phase\": \"summary\", \"cycles\": %d, \"frames_per_ctx\": %d, \"processed_seen\": %u, \"fails\": %d, \"wall_s\": %.1f, "
           "\"vram_baseline_mb\": %llu, \"vram_after_burst_mb\": %llu, \"vram_burst_peak_mb\": %llu, "
           "\"vram_after_first_eval_mb\": %llu, \"vram_max_live_mb\": %llu, \"vram_final_mb\": %llu, "
           "\"drift_after_first_mb\": %lld, \"burst_cost_mb\": %lld, \"vram_flat\": %s, \"burst_ok\": %s, \"ok\": %s}\n",
           cycles, frames, processedTotal, fails, wall,
           (unsigned long long)vram0, (unsigned long long)vramAfterBurst, (unsigned long long)vramBurstPeak,
           (unsigned long long)vramAfterFirst, (unsigned long long)vramMax, (unsigned long long)vramLast,
           drift, burstCost, flat ? "true" : "false", burstOk ? "true" : "false", (flat && burstOk && fails == 0) ? "true" : "false");
    CloseHandle(ev);
    TerminateProcess(GetCurrentProcess(), (flat && burstOk && fails == 0) ? 0 : 4);
    return 0;
}
