// [genstyle 2026-12-05] Standalone harness for the OpenNR generative style mode.
// Feeds the captured CP sequence (x / mv / zl .npy, display-domain colour) through the REAL OpenNR.dll:
// ffxCreateContext (non-linear colour, bilinear chain, net off) -> ffxDispatch -> style passes -> shared memory -> sidecar
// -> residual -> HLSL warp/blend/composite. No OptiScaler, no game.
// usage: gen_style_harness.exe <OpenNR.dll> <data dir> <out dir> [first=390] [count=60] [mode=lock|rt] [rt_seconds=20]
//   lock: lockstep, every frame gets a fresh residual generated from itself (the offline v3 loop) -> out_u8.bin (count,1080,1920,3)
//   rt  : real-time pacing at 60 fps with the async pipeline, loops the sequence, reports sidecar Hz / latency as seen in the plugin
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>
#include <string>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <thread>
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
using Microsoft::WRL::ComPtr;
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); fflush(stdout); ExitProcess(1); } } while (0)
static float F16(uint16_t h) {
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (e == 0) x = s; else if (e == 31) x = s | 0x7f800000 | (m << 13); else x = s | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &x, 4); return f;
}
struct Npy { FILE* f = nullptr; long long data = 0; std::vector<long long> shape; long long frameElems = 1; };
static bool OpenNpy(const std::string& p, Npy& n) {
    n.f = fopen(p.c_str(), "rb"); if (!n.f) { printf("cannot open %s\n", p.c_str()); return false; }
    char mg[10]; fread(mg, 1, 10, n.f); int ver = (unsigned char)mg[6]; uint32_t hl = 0;
    if (ver == 1) hl = (unsigned char)mg[8] | ((unsigned char)mg[9] << 8); else { uint16_t hi; fread(&hi, 2, 1, n.f); hl = (unsigned char)mg[8] | ((unsigned char)mg[9] << 8) | ((uint32_t)hi << 16); }
    std::string h(hl, ' '); fread(&h[0], 1, hl, n.f); n.data = (ver == 1 ? 10 : 12) + hl;
    if (h.find("'<f2'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos) { printf("%s: need little-endian f2 C order: %s\n", p.c_str(), h.c_str()); return false; }
    size_t a = h.find("'shape': (") + 10, b = h.find(")", a); std::string sh = h.substr(a, b - a);
    for (size_t i = 0; i < sh.size();) { while (i < sh.size() && (sh[i] == ' ' || sh[i] == ',')) i++; if (i >= sh.size()) break; n.shape.push_back(atoll(&sh[i])); while (i < sh.size() && sh[i] != ',') i++; }
    for (size_t i = 1; i < n.shape.size(); i++) n.frameElems *= n.shape[i];
    return true;
}
static void ReadFrame(Npy& n, long long i, std::vector<uint16_t>& o) { o.resize((size_t)n.frameElems); _fseeki64(n.f, n.data + i * n.frameElems * 2, SEEK_SET); fread(o.data(), 2, (size_t)n.frameElems, n.f); }

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: %s OpenNR.dll datadir outdir [first] [count] [lock|rt] [rt_seconds]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string dll = argv[1], dd = argv[2], od = argv[3];
    const int first = argc > 4 ? atoi(argv[4]) : 390, count = argc > 5 ? atoi(argv[5]) : 60;
    const bool rt = argc > 6 && std::string(argv[6]) == "rt"; const int rtSec = argc > 7 ? atoi(argv[7]) : 20;
    auto setDef = [](const char* k, const char* v) { char b[8]; if (!GetEnvironmentVariableA(k, b, sizeof b)) SetEnvironmentVariableA(k, v); };
    setDef("OPENNR_CHAIN", "2"); setDef("OPENNR_STYLE", "1"); setDef("OPENNR_STYLE_HUD", "0");
    Npy X, MV, Z;
    if (!OpenNpy(dd + "\\x.npy", X) || !OpenNpy(dd + "\\mv.npy", MV) || !OpenNpy(dd + "\\zl.npy", Z)) return 3;
    const int H = (int)X.shape[1], W = (int)X.shape[2];
    printf("{\"x\": [%lld,%d,%d,%lld], \"mv_c\": %lld, \"z_dims\": %zu}\n", X.shape[0], H, W, X.shape[3], MV.shape.size() > 3 ? MV.shape[3] : -1, Z.shape.size());
    if (X.shape[3] != 3 || MV.shape.size() != 4 || MV.shape[3] != 2) { printf("unexpected layout\n"); return 3; }
    HMODULE m = LoadLibraryA(dll.c_str()); if (!m) { printf("LoadLibrary %s failed %lu\n", dll.c_str(), GetLastError()); return 4; }
    auto create = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext"); auto dispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
    auto setEnabled = (void (*)(int))GetProcAddress(m, "OpenNR_SetEnabled");
    auto styleCtl = (void (*)(int, int))GetProcAddress(m, "OpenNR_StyleCtl");
    auto styleStatus = (int (*)(char*, int, float*, float*, float*, uint32_t*))GetProcAddress(m, "OpenNR_StyleStatus");
    if (!create || !dispatch || !destroy || !setEnabled || !styleCtl || !styleStatus) { printf("missing exports (not a genstyle build?)\n"); return 4; }
    setEnabled(0);   // net off: style only
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    { ComPtr<IDXGIFactory4> fa; CreateDXGIFactory1(IID_PPV_ARGS(&fa)); LUID l = dev->GetAdapterLuid(); ComPtr<IDXGIAdapter1> ad; if (fa && SUCCEEDED(fa->EnumAdapterByLuid(l, IID_PPV_ARGS(&ad)))) { DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d); wprintf(L"{\"adapter\": \"%s\"}\n", d.Description); } }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> al; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), nullptr, IID_PPV_ARGS(&cl))); cl->Close();
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); uint64_t fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { q->Signal(fence.Get(), ++fv); if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 30000); } };
    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES s0, ComPtr<ID3D12Resource>& r) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, s0, nullptr, IID_PPV_ARGS(&r)));
    };
    ComPtr<ID3D12Resource> tCol, tDep, tMv, tMv0, tOut;
    tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tCol);
    tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tDep);
    tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv);
    tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv0);
    tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut);
    const UINT64 pCol = (UINT64)W * 8, pDep = (UINT64)W * 4, pMv = (UINT64)W * 4;
    auto buf = [&](D3D12_HEAP_TYPE t, UINT64 n, ComPtr<ID3D12Resource>& r, void** p) {
        D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
        CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r)));
        D3D12_RANGE rr{ 0, 0 }; CK(r->Map(0, t == D3D12_HEAP_TYPE_UPLOAD ? &rr : nullptr, p));
    };
    const UINT64 oCol = 0, oDep = pCol * H, oMv = oDep + pDep * H, oMv0 = oMv + pMv * H, upBytes = oMv0 + pMv * H;
    ComPtr<ID3D12Resource> up, rb; uint8_t* upP = nullptr; uint8_t* rbP = nullptr;
    buf(D3D12_HEAP_TYPE_UPLOAD, upBytes, up, (void**)&upP); buf(D3D12_HEAP_TYPE_READBACK, pCol * H, rb, (void**)&rbP);
    memset(upP + oMv0, 0, pMv * H);
    auto copyTex = [&](ID3D12Resource* t, UINT64 off, DXGI_FORMAT f, UINT64 pitch) {
        D3D12_TEXTURE_COPY_LOCATION dst{ t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; dst.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION src{ up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; src.PlacedFootprint.Offset = off;
        src.PlacedFootprint.Footprint = { f, (UINT)W, (UINT)H, 1, (UINT)pitch }; cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    };
    auto barrier = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER br{}; br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; br.Transition.pResource = r; br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        br.Transition.StateBefore = a; br.Transition.StateAfter = b; cl->ResourceBarrier(1, &br);
    };
    // zero MV texture once
    al->Reset(); cl->Reset(al.Get(), nullptr); copyTex(tMv0.Get(), oMv0, DXGI_FORMAT_R16G16_FLOAT, pMv);
    barrier(tMv0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); cl->Close();
    { ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush(); }
    // depth normalisation (relative threshold is scale-invariant; keep lin <= 1 for the plugin's linearisation)
    float zmax = 0; std::vector<uint16_t> fx, fm, fz;
    for (int i = 0; i < count; i++) { ReadFrame(Z, first + i, fz); for (size_t k = 0; k < fz.size(); k += 97) zmax = std::max(zmax, F16(fz[k])); }
    const float zs = zmax > 1.0f ? 1.0f / (zmax * 1.001f) : 1.0f, farP = 1000.0f;
    printf("{\"zmax_sampled\": %.4f, \"zscale\": %.6f}\n", zmax, zs);
    auto upload = [&](int fi) {
        ReadFrame(X, fi, fx); ReadFrame(MV, fi, fm); ReadFrame(Z, fi, fz);
        for (int y = 0; y < H; y++) {
            uint16_t* c = (uint16_t*)(upP + oCol + pCol * y); const uint16_t* s = &fx[(size_t)y * W * 3];
            for (int x = 0; x < W; x++) { c[4 * x] = s[3 * x]; c[4 * x + 1] = s[3 * x + 1]; c[4 * x + 2] = s[3 * x + 2]; c[4 * x + 3] = 0x3C00; }
            float* d = (float*)(upP + oDep + pDep * y); const uint16_t* zz = &fz[(size_t)y * W];
            for (int x = 0; x < W; x++) { float lin = std::clamp(F16(zz[x]) * zs, 0.0f, 1.0f); d[x] = lin * farP / (1.0f + lin * (farP - 1.0f)); }
            memcpy(upP + oMv + pMv * y, &fm[(size_t)y * W * 2], (size_t)W * 4);
        }
    };
    ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
    ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
    cd.flags = FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE; cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
    ffxContext ctx = nullptr; auto rc = create(&ctx, &cd.header, nullptr);
    if (rc || !ctx) { printf("ffxCreateContext rc %u\n", rc); return 5; }
    auto disp = [&](bool zeroMv) {
        ffxDispatchDescUpscale d{}; d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; d.commandList = cl.Get();
        d.color = ffxApiGetResourceDX12(tCol.Get(), FFX_API_RESOURCE_STATE_COMPUTE_READ); d.depth = ffxApiGetResourceDX12(tDep.Get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.motionVectors = ffxApiGetResourceDX12(zeroMv ? tMv0.Get() : tMv.Get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.output = ffxApiGetResourceDX12(tOut.Get(), FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        d.motionVectorScale = { 1.0f, 1.0f }; d.renderSize = { (uint32_t)W, (uint32_t)H }; d.upscaleSize = { (uint32_t)W, (uint32_t)H };
        d.frameTimeDelta = 16.7f; d.preExposure = 1.0f; d.cameraNear = 0.1f; d.cameraFar = 1000.0f; d.cameraFovAngleVertical = 1.0f; d.viewSpaceToMetersFactor = 1.0f;
        return dispatch(&ctx, &d.header);
    };
    auto record = [&](int fi, bool doUpload, bool zeroMv, bool readOut) -> double {
        al->Reset(); cl->Reset(al.Get(), nullptr);
        if (doUpload) {
            barrier(tCol.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            barrier(tDep.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            barrier(tMv.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            copyTex(tCol.Get(), oCol, DXGI_FORMAT_R16G16B16A16_FLOAT, pCol); copyTex(tDep.Get(), oDep, DXGI_FORMAT_R32_FLOAT, pDep); copyTex(tMv.Get(), oMv, DXGI_FORMAT_R16G16_FLOAT, pMv);
            barrier(tCol.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier(tDep.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            barrier(tMv.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        auto t0 = std::chrono::steady_clock::now();
        auto r = disp(zeroMv); if (r) { printf("ffxDispatch rc %u frame %d\n", r, fi); ExitProcess(6); }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (readOut) {
            barrier(tOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION dst{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; dst.PlacedFootprint.Offset = 0; dst.PlacedFootprint.Footprint = { DXGI_FORMAT_R16G16B16A16_FLOAT, (UINT)W, (UINT)H, 1, (UINT)pCol };
            D3D12_TEXTURE_COPY_LOCATION src{ tOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; src.SubresourceIndex = 0;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            barrier(tOut.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush();
        return ms;
    };
    // initial state: textures in NON_PIXEL_SHADER_RESOURCE for the barrier pattern above
    al->Reset(); cl->Reset(al.Get(), nullptr);
    barrier(tCol.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); barrier(tDep.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    barrier(tMv.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); cl->Close();
    { ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush(); }
    // wait for the sidecar
    {
        char sb[256]; float hz, gm, lm; uint32_t na; int st = -1; auto t0 = GetTickCount64();
        upload(first);
        while (GetTickCount64() - t0 < 180000) { styleCtl(0, 0); record(first, true, true, false); st = styleStatus(sb, sizeof sb, &hz, &gm, &lm, &na); if (st == 1 || st == 2) break; Sleep(500); }
        printf("{\"sidecar_state\": %d, \"status\": \"%s\"}\n", st, sb);
        if (st != 1 && st != 2) { printf("sidecar not ready\n"); return 7; }
    }
    char sb[256]; float hz = 0, gm = 0, lm = 0; uint32_t na = 0;
    if (!rt) {
        std::string op = od + "\\out_u8.bin"; FILE* fo = fopen(op.c_str(), "wb"); if (!fo) { printf("cannot write %s\n", op.c_str()); return 8; }
        std::vector<uint8_t> row((size_t)W * 3); double dA = 0, dB = 0; auto T0 = std::chrono::steady_clock::now(); uint32_t na0 = 0;
        for (int i = 0; i < count; i++) {
            upload(first + i);
            styleCtl(1, 0); dA += record(first + i, true, false, false);      // A: warp with this frame's MV, capture this frame for the sidecar
            styleCtl(0, 20000); dB += record(first + i, false, true, true);   // B: same frame, zero MV: residual of this frame arrives -> composite
            styleStatus(sb, sizeof sb, &hz, &gm, &lm, &na);
            if (na == na0) printf("{\"warn\": \"no residual for frame %d\"}\n", first + i); na0 = na;
            for (int y = 0; y < H; y++) {
                const uint16_t* s = (const uint16_t*)(rbP + pCol * y);
                for (int x = 0; x < W; x++) for (int k = 0; k < 3; k++) row[3 * x + k] = (uint8_t)std::clamp(F16(s[4 * x + k]) * 255.0f + 0.5f, 0.0f, 255.0f);
                fwrite(row.data(), 1, row.size(), fo);
            }
            if (i % 10 == 9) printf("{\"frame\": %d, \"arrivals\": %u, \"gen_ms\": %.1f}\n", first + i, na, gm);
        }
        fclose(fo);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
        printf("{\"lock_done\": %d, \"arrivals\": %u, \"wall_s\": %.1f, \"cpu_dispatch_ms_A\": %.3f, \"cpu_dispatch_ms_B_incl_wait\": %.1f, \"sidecar_gen_ms\": %.1f}\n", count, na, sec, dA / count, dB / count, gm);
    } else {
        styleCtl(1, 0); uint32_t na0 = 0; styleStatus(sb, sizeof sb, &hz, &gm, &lm, &na0);
        auto T0 = std::chrono::steady_clock::now(); int fr = 0; double dsum = 0, dmax = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count() < rtSec) {
            auto t1 = std::chrono::steady_clock::now();
            upload(first + (fr % count)); double ms = record(first + (fr % count), true, false, false); dsum += ms; dmax = std::max(dmax, ms); fr++;
            std::this_thread::sleep_until(t1 + std::chrono::microseconds(16667));
            if (fr % 120 == 0) { styleStatus(sb, sizeof sb, &hz, &gm, &lm, &na); printf("{\"t\": %.1f, \"fps\": %.1f, \"hz\": %.2f, \"gen_ms\": %.1f, \"lat_ms\": %.1f, \"arrivals\": %u}\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(), fr / std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(), hz, gm, lm, na - na0); }
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
        styleStatus(sb, sizeof sb, &hz, &gm, &lm, &na);
        printf("{\"rt_done\": 1, \"frames\": %d, \"fps\": %.1f, \"results\": %u, \"results_per_s\": %.2f, \"hz_ema\": %.2f, \"gen_ms\": %.1f, \"lat_ms\": %.1f, \"cpu_dispatch_ms_mean\": %.3f, \"cpu_dispatch_ms_max\": %.3f}\n",
            fr, fr / sec, na - na0, (na - na0) / sec, hz, gm, lm, dsum / fr, dmax);
    }
    destroy(&ctx, nullptr);
    return 0;
}
