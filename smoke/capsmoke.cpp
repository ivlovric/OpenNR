// [capture] Offline smoke for the in-plugin RT-pair capture (no game, no OptiScaler): a synthetic HDR scene that moves by a
// known (+DX,+DY) px per frame goes through ffxDispatch of OpenNR.dll; the test starts a burst, stops it, then takes a pair,
// via the OpenNR_CaptureCmd export. tools/capcheck.py verifies the EXRs (channels, depth, MV = -span*(DX,DY), hdr values).
// usage: opennr_capsmoke.exe <OpenNR.dll> <outdir> [W=640] [H=360] [frames=90]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <thread>
#include <chrono>
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
using Microsoft::WRL::ComPtr;
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)
static uint16_t H16(float f) { uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00); uint32_t h = s | (e << 10) | (m >> 13); uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return (uint16_t)h; }
static const int DX = 2, DY = 1;   // scene motion per frame (px, render res)
static float Scene(int x, int y) {  // smooth-ish HDR pattern, values 0.02 .. ~4
    float a = 0.5f + 0.5f * std::sin(x * 0.07f) * std::cos(y * 0.05f), b = ((x / 16 + y / 16) & 1) ? 1.0f : 0.25f;
    return 0.02f + 3.0f * a * b;
}
int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: %s OpenNR.dll outdir [W H frames]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int W = argc > 3 ? atoi(argv[3]) : 640, H = argc > 4 ? atoi(argv[4]) : 360, frames = argc > 5 ? atoi(argv[5]) : 90;
    SetEnvironmentVariableA("OPENNR_CAP_OUT", argv[2]); SetEnvironmentVariableA("OPENNR_ENABLED", "0"); SetEnvironmentVariableA("OPENNR_CHAIN", "2");
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; CK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 add; ad->GetDesc1(&add); printf("{\"adapter\": \"%ls\"}\n", add.Description);
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alc; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc.Get(), nullptr, IID_PPV_ARGS(&cl))); cl->Close();
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { q->Signal(fence.Get(), ++fv); fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 5000); HRESULT rr = dev->GetDeviceRemovedReason(); if (FAILED(rr)) { printf("{\"device_removed\": \"0x%08lx\"}\n", (unsigned long)rr); exit(3); } };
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
    ComPtr<ID3D12Resource> ub[2]; for (auto& b : ub) CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&b)));
    HMODULE m = LoadLibraryA(argv[1]); if (!m) { printf("cannot load %s (%lu)\n", argv[1], GetLastError()); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext"); auto dispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
    auto capCmd = (int (*)(int, int))GetProcAddress(m, "OpenNR_CaptureCmd"); auto capDir = (int (*)(char*, int))GetProcAddress(m, "OpenNR_CaptureLastDir");
    if (!capCmd || !capDir) { printf("{\"error\": \"no OpenNR_CaptureCmd export\"}\n"); return 1; }
    ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
    ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
    cd.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DEPTH_INVERTED; cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
    ffxContext ctx = nullptr; auto r = create(&ctx, &cd.header, nullptr); printf("{\"create\": %u}\n", r); if (r) return 1;
    capCmd(8, 0); capCmd(6, 50); capCmd(7, 2); capCmd(9, 0);
    bool wasRec = false; int phase = 0, total = 0;
    for (int i = 0; ; i++) {
        // frame i: scene shifted by i*(DX,DY): colour(x,y) = Scene(x - i*DX, y - i*DY); backward MV = (-DX,-DY) px (prev = p + mv)
        uint8_t* p = nullptr; ID3D12Resource* u = ub[i & 1].Get(); u->Map(0, nullptr, (void**)&p);
        for (int y = 0; y < H; y++) { auto* row = (uint16_t*)(p + rowC * y); for (int x = 0; x < W; x++) { float v = Scene(x - i * DX, y - i * DY); row[x * 4] = H16(v); row[x * 4 + 1] = H16(v * 0.8f); row[x * 4 + 2] = H16(v * 0.6f); row[x * 4 + 3] = H16(1); } }
        for (int y = 0; y < H; y++) { auto* row = (float*)(p + rowC * H + rowD * y); for (int x = 0; x < W; x++) row[x] = 0.02f + 0.5f * float(y) / H; }   // inverted depth: near top = small
        for (int y = 0; y < H; y++) { auto* row = (uint16_t*)(p + rowC * H + rowD * H + rowD * y); for (int x = 0; x < W; x++) { row[x * 2] = H16(-(float)DX); row[x * 2 + 1] = H16(-(float)DY); } }
        u->Unmap(0, nullptr);
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
        ID3D12Resource* rs[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
        if (i > 0) { D3D12_RESOURCE_BARRIER b[3] = {}; for (int k = 0; k < 3; k++) { b[k].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[k].Transition = { rs[k], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST }; } cl->ResourceBarrier(3, b); }
        auto copy = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT64 off, UINT64 row) {
            D3D12_TEXTURE_COPY_LOCATION d{ t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; d.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION s{ u, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; s.PlacedFootprint = { off, { f, (UINT)W, (UINT)H, 1, (UINT)row } };
            cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr); };
        copy(tCol.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, rowC); copy(tDep.Get(), DXGI_FORMAT_R32_FLOAT, rowC * H, rowD); copy(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, rowC * H + rowD * H, rowD);
        { D3D12_RESOURCE_BARRIER b[3] = {}; for (int k = 0; k < 3; k++) { b[k].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[k].Transition = { rs[k], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }; } cl->ResourceBarrier(3, b); }
        ffxDispatchDescUpscale dd{}; dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; dd.commandList = cl.Get();
        dd.color.resource = tCol.Get(); dd.depth.resource = tDep.Get(); dd.motionVectors.resource = tMv.Get(); dd.output.resource = tOut.Get();
        dd.motionVectorScale = { 1, 1 }; dd.renderSize = { (uint32_t)W, (uint32_t)H }; dd.upscaleSize = { (uint32_t)W, (uint32_t)H }; dd.preExposure = 1; dd.frameTimeDelta = 16.6f; dd.reset = (i == 0);
        dd.cameraNear = 0.1f; dd.cameraFar = 1000.f; dd.cameraFovAngleVertical = 1.0f;
        r = dispatch(&ctx, &dd.header); if (r) { printf("{\"dispatch_error\": %u, \"frame\": %d}\n", r, i); return 1; }
        CK(cl->Close()); ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1); flush();
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
        total++;
        if (phase == 0 && i == 5) { capCmd(1, 1); phase = 1; printf("{\"burst_start\": %d}\n", i); }
        else if (phase == 1 && i == 5 + frames) { capCmd(2, 0); phase = 2; printf("{\"burst_stop\": %d}\n", i); }
        else if (phase == 2 && !capCmd(5, 0)) { char b[512] = {}; capDir(b, sizeof b); printf("{\"burst_dir\": \"%s\"}\n", b); capCmd(3, 0); phase = 3; printf("{\"pair_start\": %d}\n", i); }
        else if (phase == 3 && i > 0 && !capCmd(5, 0)) { phase = 4; printf("{\"pair_done\": %d}\n", i); break; }
        if (total > frames + 600) { printf("{\"error\": \"timeout phase %d\"}\n", phase); break; }
    }
    destroy(&ctx, nullptr); printf("{\"done\": 1, \"frames\": %d, \"dx\": %d, \"dy\": %d}\n", total, DX, DY);
    TerminateProcess(GetCurrentProcess(), phase == 4 ? 0 : 5); return 0;
}
