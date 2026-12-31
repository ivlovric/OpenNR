// Smoke test for OpenNR.dll outside the game: real D3D12 device, real FFX API calls into our provider
// (passthrough chain), synthetic or captured frame in, output read back to a file.
// usage: opennr_smoke.exe <dll> <color.f32 (H*W*3, sRGB 0..1)> <depth.f32 (H*W raw device z)> W H <frames> <out.f32> [inverted=1]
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
#include <algorithm>
#include <cmath>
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
// Agility SDK 1.620.2 next to the exe in .\D3D12\ (gives the debug layer without the Windows "Graphics Tools" feature)
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = 620; __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
static ComPtr<ID3D12InfoQueue> g_iq;
static void DumpMsgs() {
    if (!g_iq) return; UINT64 n = g_iq->GetNumStoredMessages();
    for (UINT64 i = 0; i < n && i < 40; i++) { SIZE_T sz = 0; g_iq->GetMessage(i, nullptr, &sz); std::vector<char> b(sz); auto* m = (D3D12_MESSAGE*)b.data(); g_iq->GetMessage(i, m, &sz);
        if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) printf("D3D12[%d] %.*s\n", m->Severity, (int)m->DescriptionByteLength, m->pDescription); }
    g_iq->ClearStoredMessages();
}
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)

static std::vector<float> ReadF(const char* p, size_t n) { std::vector<float> v(n); FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(1); } fread(v.data(), 4, n, f); fclose(f); return v; }
static uint16_t H16(float f) {   // float -> half (round to nearest even, no denormal care needed for 0..1)
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00);
    uint32_t h = s | (e << 10) | (m >> 13); uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return (uint16_t)h;
}
static float F16(uint16_t h) { uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) x = s; else if (e == 31) x = s | 0x7f800000 | (m << 13); else x = s | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &x, 4); return f; }

int main(int argc, char** argv) {
    if (argc < 8) { printf("usage: %s dll color.f32 depth.f32 W H frames out.f32 [inverted]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0); SetUnhandledExceptionFilter(Crash);
    if (GetEnvironmentVariableA("OPENNR_DEBUG", nullptr, 0)) { ComPtr<ID3D12Debug> dbg; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); printf("{\"debug_layer\": 1}\n"); } }
    const int W = atoi(argv[4]), H = atoi(argv[5]), frames = atoi(argv[6]); const bool inv = argc > 8 ? atoi(argv[8]) != 0 : true;
    auto col = ReadF(argv[2], size_t(W) * H * 3); auto dep = ReadF(argv[3], size_t(W) * H);
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad;
    char adSel[16] = {}; GetEnvironmentVariableA("OPENNR_SMOKE_ADAPTER", adSel, sizeof adSel);   // "lowpower" (iGPU) | "warp" | unset = high performance
    if (!strcmp(adSel, "warp")) CK(fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)));
    else CK(fac->EnumAdapterByGpuPreference(0, !strcmp(adSel, "lowpower") ? DXGI_GPU_PREFERENCE_MINIMUM_POWER : DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 add; ad->GetDesc1(&add); printf("{\"adapter\": \"%ls\"}\n", add.Description);
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))); dev.As(&g_iq);
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alc; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc.Get(), nullptr, IID_PPV_ARGS(&cl)));
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { q->Signal(fence.Get(), ++fv); fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 5000); DumpMsgs(); HRESULT rr = dev->GetDeviceRemovedReason(); if (FAILED(rr)) { printf("{\"device_removed\": \"0x%08lx\"}\n", (unsigned long)rr); exit(3); } };
    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& r) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)); };
    ComPtr<ID3D12Resource> tCol, tDep, tMv, tOut;
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tCol));
    CK(tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tDep));
    CK(tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv));
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut));
    // upload
    const UINT64 rowC = ((UINT64)W * 8 + 255) & ~255ull, rowD = ((UINT64)W * 4 + 255) & ~255ull, up = rowC * H + rowD * H * 2;
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD }; D3D12_RESOURCE_DESC bd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, up, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
    ComPtr<ID3D12Resource> ub; CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ub)));
    uint8_t* p = nullptr; ub->Map(0, nullptr, (void**)&p);
    for (int y = 0; y < H; y++) { auto* r = (uint16_t*)(p + rowC * y); for (int x = 0; x < W; x++) { for (int c = 0; c < 3; c++) r[x * 4 + c] = H16(col[(size_t(y) * W + x) * 3 + c]); r[x * 4 + 3] = H16(1.0f); } }
    for (int y = 0; y < H; y++) memcpy(p + rowC * H + rowD * y, &dep[size_t(y) * W], size_t(W) * 4);
    for (int y = 0; y < H; y++) memset(p + rowC * H + rowD * H + rowD * y, 0, size_t(W) * 4);
    auto copy = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT64 off, UINT64 row) {
        D3D12_TEXTURE_COPY_LOCATION d{ t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; d.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION s{ ub.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; s.PlacedFootprint = { off, { f, (UINT)W, (UINT)H, 1, (UINT)row } };
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr); };
    copy(tCol.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, rowC); copy(tDep.Get(), DXGI_FORMAT_R32_FLOAT, rowC * H, rowD); copy(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, rowC * H + rowD * H, rowD);
    D3D12_RESOURCE_BARRIER b[3] = {};
    ID3D12Resource* rs[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
    for (int i = 0; i < 3; i++) { b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[i].Transition = { rs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }; }
    cl->ResourceBarrier(3, b); cl->Close(); ID3D12CommandList* l0[] = { cl.Get() }; q->ExecuteCommandLists(1, l0); flush();
    // [tblend2] OPENNR_SMOKE_FLICKER=a: the colour alternates between gain 1+a and 1-a every frame (re-uploaded each frame) = a temporal-flicker test
    float flickA = 0; { char e[16] = {}; if (GetEnvironmentVariableA("OPENNR_SMOKE_FLICKER", e, sizeof e)) flickA = (float)atof(e); }
    ComPtr<ID3D12Resource> ubF[2];
    if (flickA > 0) for (int k = 0; k < 2; k++) {
        D3D12_RESOURCE_DESC fd = bd; fd.Width = rowC * H; CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &fd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ubF[k])));
        uint8_t* pf = nullptr; ubF[k]->Map(0, nullptr, (void**)&pf); const float g = 1.0f + (k ? -flickA : flickA);
        for (int y = 0; y < H; y++) { auto* r = (uint16_t*)(pf + rowC * y); for (int x = 0; x < W; x++) { for (int c = 0; c < 3; c++) r[x * 4 + c] = H16(col[(size_t(y) * W + x) * 3 + c] * g); r[x * 4 + 3] = H16(1.0f); } }
    }
    // provider
    HMODULE m = LoadLibraryA(argv[1]); if (!m) { printf("cannot load %s (%lu)\n", argv[1], GetLastError()); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext"); auto dispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext"); auto stats = (void (*)(float*, uint32_t*, int*))GetProcAddress(m, "OpenNR_GetStats");
    ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
    ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
    cd.flags = FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE | (inv ? FFX_UPSCALE_ENABLE_DEPTH_INVERTED : 0); cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
    ffxContext ctx = nullptr; auto r = create(&ctx, &cd.header, nullptr); printf("{\"create\": %u}\n", r); DumpMsgs(); if (r) return 1;
    ComPtr<ID3D12QueryHeap> qh; D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 }; CK(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh)));
    D3D12_HEAP_PROPERTIES rh{ D3D12_HEAP_TYPE_READBACK }; D3D12_RESOURCE_DESC rbd = bd; rbd.Width = rowC * H + 256;
    ComPtr<ID3D12Resource> rb; CK(dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)));
    UINT64 freq = 0; q->GetTimestampFrequency(&freq);
    std::vector<double> passMs; auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < frames; i++) {
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
        if (flickA > 0) {   // [tblend2] new colour for this frame
            D3D12_RESOURCE_BARRIER fb{}; fb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; fb.Transition = { tCol.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST }; cl->ResourceBarrier(1, &fb);
            D3D12_TEXTURE_COPY_LOCATION fd2{ tCol.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; fd2.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION fs2{ ubF[i & 1].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; fs2.PlacedFootprint = { 0, { DXGI_FORMAT_R16G16B16A16_FLOAT, (UINT)W, (UINT)H, 1, (UINT)rowC } };
            cl->CopyTextureRegion(&fd2, 0, 0, 0, &fs2, nullptr);
            std::swap(fb.Transition.StateBefore, fb.Transition.StateAfter); cl->ResourceBarrier(1, &fb);
        }
        ffxDispatchDescUpscale dd{}; dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; dd.commandList = cl.Get();
        dd.color.resource = tCol.Get(); dd.depth.resource = tDep.Get(); dd.motionVectors.resource = tMv.Get(); dd.output.resource = tOut.Get();
        dd.motionVectorScale = { 1, 1 }; dd.renderSize = { (uint32_t)W, (uint32_t)H }; dd.upscaleSize = { (uint32_t)W, (uint32_t)H }; dd.preExposure = 1; dd.frameTimeDelta = 16.6f; dd.reset = (i == 0);
        cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        r = dispatch(&ctx, &dd.header); if (i < 3 || i % 20 == 0) printf("{\"frame\": %d, \"recorded\": 1}\n", i); if (r) { printf("{\"dispatch_error\": %u}\n", r); return 1; }
        cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1); cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rb.Get(), rowC * H);
        bool last = i == frames - 1;
        if (last) {
            D3D12_RESOURCE_BARRIER t{}; t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; t.Transition = { tOut.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE }; cl->ResourceBarrier(1, &t);
            D3D12_TEXTURE_COPY_LOCATION s{ tOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; D3D12_TEXTURE_COPY_LOCATION d{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
            d.PlacedFootprint = { 0, { DXGI_FORMAT_R16G16B16A16_FLOAT, (UINT)W, (UINT)H, 1, (UINT)rowC } }; cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        }
        HRESULT hc = cl->Close(); if (FAILED(hc)) { printf("{\"close_failed\": \"0x%08lx\"}\n", (unsigned long)hc); DumpMsgs(); return 1; } ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1); flush();
        UINT64* ts = nullptr; D3D12_RANGE rr{ rowC * H, rowC * H + 16 }; rb->Map(0, &rr, (void**)&ts); ts = (UINT64*)((uint8_t*)ts + rowC * H);
        passMs.push_back(double(ts[1] - ts[0]) * 1000.0 / double(freq)); D3D12_RANGE wr{ 0, 0 }; rb->Unmap(0, &wr);
        std::this_thread::sleep_for(std::chrono::milliseconds(16));   // ~60 fps pacing so the worker sees new frames
        if (i == 0 && stats) { /* nothing */ }
    }
    float ms = 0; uint32_t proc = 0; int lag = 0; if (stats) stats(&ms, &proc, &lag);
    std::vector<double> s = passMs; std::sort(s.begin() + std::min<size_t>(10, s.size()), s.end());
    double med = s.size() > 10 ? s[10 + (s.size() - 10) / 2] : s.back();
    printf("{\"frames\": %d, \"net_ms_avg\": %.2f, \"processed\": %u, \"lag_frames\": %d, \"provider_gpu_ms_median\": %.3f, \"wall_s\": %.1f}\n", frames, ms, proc, lag, med,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    uint8_t* o = nullptr; rb->Map(0, nullptr, (void**)&o);
    std::vector<float> outF(size_t(W) * H * 3);
    for (int y = 0; y < H; y++) { auto* rr = (uint16_t*)(o + rowC * y); for (int x = 0; x < W; x++) for (int c = 0; c < 3; c++) outF[(size_t(y) * W + x) * 3 + c] = F16(rr[x * 4 + c]); }
    FILE* f = fopen(argv[7], "wb"); fwrite(outF.data(), 4, outF.size(), f); fclose(f);
    printf("{\"written\": \"%s\"}\n", argv[7]);
    char sb[16] = {}; GetEnvironmentVariableA("OPENNR_STRENGTH", sb, sizeof sb);
    if (sb[0] == '0' && (sb[1] == 0 || sb[1] == '.')) {
        double mx = 0; int n = W * H;
        for (int i = 0; i < n; i++) for (int c = 0; c < 3; c++) mx = std::max(mx, (double)std::abs(outF[(size_t)i * 3 + c] - col[(size_t)i * 3 + c]));
        printf("{\"identity_strength0_vs_input_max_abs\": %.6f, \"ok\": %s}\n", mx, mx < 1e-3 ? "true" : "false");
        char chain[8] = {}; GetEnvironmentVariableA("OPENNR_CHAIN", chain, sizeof chain);
        bool bilin = chain[0] == '2' || chain[0] == 0; // default in this build is 0=FSR; script sets chain
        if (bilin && mx >= 1e-3) { destroy(&ctx, nullptr); TerminateProcess(GetCurrentProcess(), 4); }
    }
    char refp[MAX_PATH] = {};
    if (GetEnvironmentVariableA("OPENNR_IDENTITY_REF", refp, sizeof refp) && refp[0]) {
        auto ref = ReadF(refp, size_t(W) * H * 3);
        double mx = 0; int n = W * H;
        for (int i = 0; i < n; i++) for (int c = 0; c < 3; c++) mx = std::max(mx, (double)std::abs(outF[(size_t)i * 3 + c] - ref[(size_t)i * 3 + c]));
        printf("{\"identity_vs_direct_upscaler_max_abs\": %.6f, \"ok\": %s, \"ref\": \"%s\"}\n", mx, mx < 1e-3 ? "true" : "false", refp);
        if (mx >= 1e-3) { destroy(&ctx, nullptr); TerminateProcess(GetCurrentProcess(), 4); }
    }
    destroy(&ctx, nullptr); printf("{\"destroyed\": 1}\n");
    TerminateProcess(GetCurrentProcess(), 0); return 0;
}
