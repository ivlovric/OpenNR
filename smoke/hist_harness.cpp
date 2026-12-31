// Standalone D3D12 harness for the OpenNR hist path (no game).
// Loads OpenNR.dll, creates a device + FFX context, runs InitGpu via dispatch,
// then ~200 frames of synthetic rgb/depth/MV with the R24 hist path.
// A watchdog thread aborts on stall (fence timeout or no progress).
// usage: opennr_hist_harness.exe <OpenNR.dll> [W] [H] [frames]
// env: OPENNR_NET OPENNR_SYNC OPENNR_CHAIN OPENNR_VOX OPENNR_RES OPENNR_SMOKE_ADAPTER
//      OPENNR_WATCHDOG_MS (per-flush, default 20000; first flush 60000)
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
static ComPtr<ID3D12InfoQueue> g_iq;
static void DumpMsgs() {
    if (!g_iq) return; UINT64 n = g_iq->GetNumStoredMessages();
    for (UINT64 i = 0; i < n && i < 40; i++) { SIZE_T sz = 0; g_iq->GetMessage(i, nullptr, &sz); std::vector<char> b(sz); auto* m = (D3D12_MESSAGE*)b.data(); g_iq->GetMessage(i, m, &sz);
        if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) printf("D3D12[%d] %.*s\n", m->Severity, (int)m->DescriptionByteLength, m->pDescription); }
    g_iq->ClearStoredMessages();
}
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)

static uint16_t H16(float f) {
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00);
    uint32_t h = s | (e << 10) | (m >> 13); uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return (uint16_t)h;
}
static float F16(uint16_t h) {
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) x = s; else if (e == 31) x = s | 0x7f800000 | (m << 13); else x = s | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &x, 4); return f;
}

static std::atomic<int> g_alive{1};
static std::atomic<ULONGLONG> g_kick{0};
static std::atomic<DWORD> g_stallMs{20000};
static DWORD EnvMs(const char* k, DWORD d) { char b[32] = {}; return GetEnvironmentVariableA(k, b, sizeof b) ? (DWORD)atoi(b) : d; }

static void Watchdog() {
    const ULONGLONG t0 = GetTickCount64();
    const DWORD overall = EnvMs("OPENNR_WATCHDOG_TOTAL_MS", 240000);
    while (g_alive.load()) {
        ULONGLONG now = GetTickCount64();
        if (now - t0 > overall) {
            printf("{\"timeout\": \"overall\", \"ms\": %llu}\n", (unsigned long long)(now - t0));
            fflush(stdout); TerminateProcess(GetCurrentProcess(), 5);
        }
        ULONGLONG k = g_kick.load();
        if (k && now - k > g_stallMs.load()) {
            printf("{\"timeout\": \"stall\", \"idle_ms\": %llu, \"limit_ms\": %lu}\n",
                   (unsigned long long)(now - k), (unsigned long)g_stallMs.load());
            fflush(stdout); TerminateProcess(GetCurrentProcess(), 5);
        }
        Sleep(100);
    }
}

static void Kick(DWORD stallMs) { g_stallMs.store(stallMs); g_kick.store(GetTickCount64()); }

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s OpenNR.dll [W] [H] [frames]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0); SetUnhandledExceptionFilter(Crash);
    const int W = argc > 2 ? atoi(argv[2]) : 2560;
    const int H = argc > 3 ? atoi(argv[3]) : 1440;
    const int frames = argc > 4 ? atoi(argv[4]) : 200;
    if (W < 16 || H < 16 || frames < 1) { printf("bad W/H/frames\n"); return 2; }
    if (GetEnvironmentVariableA("OPENNR_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); printf("{\"debug_layer\": 1}\n"); }
    }
    std::thread(Watchdog).detach();
    Kick(EnvMs("OPENNR_WATCHDOG_FIRST_MS", 60000));

    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad;
    char adSel[16] = {}; GetEnvironmentVariableA("OPENNR_SMOKE_ADAPTER", adSel, sizeof adSel);
    if (!strcmp(adSel, "warp")) CK(fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)));
    else CK(fac->EnumAdapterByGpuPreference(0, !strcmp(adSel, "lowpower") ? DXGI_GPU_PREFERENCE_MINIMUM_POWER : DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 add; ad->GetDesc1(&add); printf("{\"adapter\": \"%ls\", \"W\": %d, \"H\": %d, \"frames\": %d}\n", add.Description, W, H, frames);

    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))); dev.As(&g_iq);
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alc; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc.Get(), nullptr, IID_PPV_ARGS(&cl)));
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    auto flush = [&](DWORD waitMs, const char* tag) -> int {
        q->Signal(fence.Get(), ++fv); fence->SetEventOnCompletion(fv, ev);
        DWORD w = WaitForSingleObject(ev, waitMs);
        DumpMsgs();
        HRESULT rr = dev->GetDeviceRemovedReason();
        if (FAILED(rr)) { printf("{\"device_removed\": \"0x%08lx\", \"at\": \"%s\"}\n", (unsigned long)rr, tag); return 3; }
        if (w == WAIT_TIMEOUT) { printf("{\"timeout\": \"fence\", \"at\": \"%s\", \"wait_ms\": %lu}\n", tag, (unsigned long)waitMs); return 5; }
        return 0;
    };

    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& r) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)); };
    ComPtr<ID3D12Resource> tCol, tDep, tMv, tOut;
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tCol));
    CK(tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tDep));
    CK(tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv));
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut));

    auto pitch = [](UINT w, UINT bpp) { return (w * bpp + 255u) & ~255u; };
    const UINT rowC = pitch((UINT)W, 8), rowD = pitch((UINT)W, 4), rowM = pitch((UINT)W, 4);
    const UINT64 upSize = UINT64(rowC) * H + UINT64(rowD) * H + UINT64(rowM) * H;
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC ubd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, upSize, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    ComPtr<ID3D12Resource> up; CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &ubd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up)));
    uint8_t* upPtr = nullptr; CK(up->Map(0, nullptr, (void**)&upPtr));

    auto fill = [&](int frame) {
        const float ox = float(frame) * 2.0f; // 2-pixel horizontal scroll, matches MV
        for (int y = 0; y < H; y++) {
            auto* c = (uint16_t*)(upPtr + size_t(rowC) * y);
            auto* d = (float*)(upPtr + size_t(rowC) * H + size_t(rowD) * y);
            auto* m = (uint16_t*)(upPtr + size_t(rowC) * H + size_t(rowD) * H + size_t(rowM) * y);
            for (int x = 0; x < W; x++) {
                float u = (float(x) + ox) / float(W), v = float(y) / float(H);
                u = u - floorf(u);
                float r = 0.15f + 0.70f * u;
                float g = 0.10f + 0.65f * v;
                float b = 0.20f + 0.25f * (0.5f + 0.5f * sinf((u + v + frame * 0.01f) * 6.28318f));
                c[x * 4 + 0] = H16(r); c[x * 4 + 1] = H16(g); c[x * 4 + 2] = H16(b); c[x * 4 + 3] = H16(1.f);
                d[x] = 0.25f + 0.50f * u;          // device z, inverted-friendly mid range
                m[x * 2 + 0] = H16(2.0f); m[x * 2 + 1] = H16(0.0f); // +2 px in x
            }
        }
    };
    auto uploadInputs = [&](bool first) {
        auto copy = [&](ID3D12Resource* dst, DXGI_FORMAT fmt, UINT64 off, UINT row) {
            D3D12_TEXTURE_COPY_LOCATION s{ up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
            s.PlacedFootprint = { off, { fmt, (UINT)W, (UINT)H, 1, row } };
            D3D12_TEXTURE_COPY_LOCATION d{ dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
            cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        };
        if (!first) {
            D3D12_RESOURCE_BARRIER b[3]{};
            ID3D12Resource* rs[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
            for (int i = 0; i < 3; i++) { b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[i].Transition = { rs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST }; }
            cl->ResourceBarrier(3, b);
        }
        copy(tCol.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, rowC);
        copy(tDep.Get(), DXGI_FORMAT_R32_FLOAT, UINT64(rowC) * H, rowD);
        copy(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, UINT64(rowC) * H + UINT64(rowD) * H, rowM);
        D3D12_RESOURCE_BARRIER b[3]{};
        ID3D12Resource* rs[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
        for (int i = 0; i < 3; i++) { b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[i].Transition = { rs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }; }
        cl->ResourceBarrier(3, b);
    };

    fill(0); uploadInputs(true);
    cl->Close(); ID3D12CommandList* l0[] = { cl.Get() }; q->ExecuteCommandLists(1, l0);
    if (int e = flush(15000, "upload0")) { g_alive.store(0); return e; }

    HMODULE mod = LoadLibraryA(argv[1]); if (!mod) { printf("cannot load %s (%lu)\n", argv[1], GetLastError()); g_alive.store(0); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(mod, "ffxCreateContext");
    auto dispatch = (PfnFfxDispatch)GetProcAddress(mod, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(mod, "ffxDestroyContext");
    auto stats = (void (*)(float*, uint32_t*, int*))GetProcAddress(mod, "OpenNR_GetStats");
    if (!create || !dispatch || !destroy) { printf("missing ffx exports\n"); g_alive.store(0); return 1; }

    ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
    ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
    cd.flags = FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE | FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
    cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
    ffxContext ctx = nullptr; auto r = create(&ctx, &cd.header, nullptr); printf("{\"create\": %u}\n", r); DumpMsgs();
    if (r || !ctx) { g_alive.store(0); return 1; }

    D3D12_HEAP_PROPERTIES rh{ D3D12_HEAP_TYPE_READBACK };
    D3D12_RESOURCE_DESC rbd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, UINT64(rowC) * H + 256, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    ComPtr<ID3D12Resource> rb; CK(dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)));

    const DWORD firstMs = EnvMs("OPENNR_WATCHDOG_FIRST_MS", 60000);
    const DWORD stallMs = EnvMs("OPENNR_WATCHDOG_MS", 20000);
    auto t0 = std::chrono::steady_clock::now();
    int processedLast = -1;
    for (int i = 0; i < frames; i++) {
        Kick(i == 0 ? firstMs : stallMs);
        fill(i);
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
        uploadInputs(false);
        ffxDispatchDescUpscale dd{}; dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; dd.commandList = cl.Get();
        dd.color.resource = tCol.Get(); dd.depth.resource = tDep.Get(); dd.motionVectors.resource = tMv.Get(); dd.output.resource = tOut.Get();
        dd.motionVectorScale = { 1, 1 }; dd.renderSize = { (uint32_t)W, (uint32_t)H }; dd.upscaleSize = { (uint32_t)W, (uint32_t)H };
        dd.preExposure = 1; dd.frameTimeDelta = 16.6f; dd.reset = (i == 0);
        r = dispatch(&ctx, &dd.header);
        if (r) { printf("{\"dispatch_error\": %u, \"frame\": %d}\n", r, i); g_alive.store(0); destroy(&ctx, nullptr); return 1; }
        bool last = i == frames - 1;
        if (last) {
            D3D12_RESOURCE_BARRIER t{}; t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            t.Transition = { tOut.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
            cl->ResourceBarrier(1, &t);
            D3D12_TEXTURE_COPY_LOCATION s{ tOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
            D3D12_TEXTURE_COPY_LOCATION d{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
            d.PlacedFootprint = { 0, { DXGI_FORMAT_R16G16B16A16_FLOAT, (UINT)W, (UINT)H, 1, (UINT)rowC } };
            cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        }
        HRESULT hc = cl->Close();
        if (FAILED(hc)) { printf("{\"close_failed\": \"0x%08lx\", \"frame\": %d}\n", (unsigned long)hc, i); DumpMsgs(); g_alive.store(0); destroy(&ctx, nullptr); return 1; }
        ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1);
        char tag[32]; snprintf(tag, sizeof tag, "frame%d", i);
        if (int e = flush(i == 0 ? firstMs : stallMs, tag)) { g_alive.store(0); destroy(&ctx, nullptr); return e; }
        if (i < 3 || i % 25 == 0 || last) {
            float ms = 0; uint32_t proc = 0; int lag = 0; if (stats) stats(&ms, &proc, &lag);
            printf("{\"frame\": %d, \"net_ms\": %.2f, \"processed\": %u, \"lag\": %d}\n", i, ms, proc, lag);
            processedLast = (int)proc;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }

    float ms = 0; uint32_t proc = 0; int lag = 0; if (stats) stats(&ms, &proc, &lag);
    uint8_t* o = nullptr; rb->Map(0, nullptr, (void**)&o);
    double mn = 1e30, mx = -1e30, sum = 0, sum2 = 0; int nnan = 0, nfin = 0;
    const int n = W * H * 3;
    for (int y = 0; y < H; y++) {
        auto* rr = (uint16_t*)(o + size_t(rowC) * y);
        for (int x = 0; x < W; x++) for (int c = 0; c < 3; c++) {
            float v = F16(rr[x * 4 + c]);
            if (!std::isfinite(v)) { nnan++; continue; }
            mn = std::min(mn, (double)v); mx = std::max(mx, (double)v);
            sum += v; sum2 += v * v; nfin++;
        }
    }
    double mean = nfin ? sum / nfin : 0, var = nfin ? std::max(0.0, sum2 / nfin - mean * mean) : 0;
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool sane = nnan == 0 && nfin == n && mx < 20.0 && mn > -5.0 && mean > 0.01 && mean < 2.0 && var > 1e-6 && proc >= (uint32_t)std::max(20, frames / 4);
    printf("{\"frames\": %d, \"net_ms_avg\": %.2f, \"processed\": %u, \"lag_frames\": %d, \"wall_s\": %.1f, \"out_min\": %.5f, \"out_max\": %.5f, \"out_mean\": %.5f, \"out_var\": %.6f, \"nan\": %d, \"sane\": %s}\n",
           frames, ms, proc, lag, wall, mn, mx, mean, var, nnan, sane ? "true" : "false");
    destroy(&ctx, nullptr);
    printf("{\"destroyed\": 1}\n");
    g_alive.store(0);
    if (!sane) return 4;
    return 0;
}
