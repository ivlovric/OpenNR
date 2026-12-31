// Shader-level tests for lag-safe composition and strength-0 identity (no game, no ORT).
// usage: opennr_mvtest.exe
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdarg>
#include "opennr_shaders.h"
using Microsoft::WRL::ComPtr;
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = 620; __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
static FILE* g_log = nullptr;
static void L(const char* fmt, ...) { va_list a; va_start(a, fmt); if (g_log) { vfprintf(g_log, fmt, a); fflush(g_log); va_end(a); va_start(a, fmt);} vprintf(fmt, a); fflush(stdout); va_end(a); }
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { L("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)

static constexpr int NHIST = 8;
struct Params {
    uint32_t dispW, dispH, netW, netH, rendW, rendH, flags, mode;
    float strength, exposure, farPlane, gain, split, mvScaleX, mvScaleY, age;
    uint32_t tonemap, textLen, mvW, mvH;
    uint32_t frameId, srcFrame, histN, pad0;
    float depthTol, maxLag, smooth, evUsed;
    uint32_t text[20];
};
static_assert(sizeof(Params) == 48 * 4, "Params");

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    g_log = fopen("mvtest_out.log", "w");
    L("mvtest start\n");
    const int W = 128, H = 64;
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; CK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))); L("device ok\n");
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alc; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc.Get(), nullptr, IID_PPV_ARGS(&cl)));
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { q->Signal(fence.Get(), ++fv); fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 10000); };

    D3D12_DESCRIPTOR_RANGE r[2] = { { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 3 } };
    D3D12_ROOT_PARAMETER p[9] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants = { 0, 0, 48 };
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = { 2, r };
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[2].Descriptor = { 3, 0 };
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[3].Descriptor = { 1, 0 };
    p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[4].Descriptor = { 2, 0 };
    p[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[5].Descriptor = { 4, 0 };
    p[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[6].Descriptor = { 3, 0 };
    p[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[7].Descriptor = { 5, 0 };
    p[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[8].Descriptor = { 4, 0 };
    D3D12_ROOT_SIGNATURE_DESC rsd{ 9, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err; CK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err));
    ComPtr<ID3D12RootSignature> rs; CK(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs)));
    auto pso = [&](const BYTE* bc, size_t n, ComPtr<ID3D12PipelineState>& o) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bc, n }; return dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&o));
    };
    ComPtr<ID3D12PipelineState> psoApply; CK(pso(g_CSApply, sizeof g_CSApply, psoApply)); L("pso ok, csapply bytes %zu\n", sizeof g_CSApply);

    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& o) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&o)); };
    auto buf = [&](UINT64 bytes, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& o) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
        return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&o)); };

    ComPtr<ID3D12Resource> tOut, tDep, tMv, tDelta, tHist, tStats, tFont, tDummyIn, tDummyDep;
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut));
    CK(tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, tDep));
    CK(tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, tMv));
    CK(buf((UINT64)W * H * 12, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, tDelta));
    CK(buf((UINT64)NHIST * W * H * 16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, tHist));
    CK(buf(16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tStats));
    CK(buf(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tDummyIn));
    CK(buf(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tDummyDep));
    {
        D3D12_HEAP_PROPERTIES uhf{ D3D12_HEAP_TYPE_UPLOAD };
        D3D12_RESOURCE_DESC fd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 256, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
        CK(dev->CreateCommittedResource(&uhf, D3D12_HEAP_FLAG_NONE, &fd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&tFont)));
    }

    ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
    UINT incr = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto cpu = heap->GetCPUDescriptorHandleForHeapStart(); auto gpu = heap->GetGPUDescriptorHandleForHeapStart();
    auto at = [&](int i) { auto h = cpu; h.ptr += SIZE_T(i) * incr; return h; };
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{}; sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sv.Texture2D.MipLevels = 1;
    sv.Format = DXGI_FORMAT_R32_FLOAT; dev->CreateShaderResourceView(tDep.Get(), &sv, at(0));
    sv.Format = DXGI_FORMAT_R16G16_FLOAT; dev->CreateShaderResourceView(tMv.Get(), &sv, at(1));
    sv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; dev->CreateShaderResourceView(nullptr, &sv, at(2));
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{}; uav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev->CreateUnorderedAccessView(tOut.Get(), nullptr, &uav, at(3));

    const UINT64 row = ((UINT64)W * 8 + 255) & ~255ull;
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD }, rh{ D3D12_HEAP_TYPE_READBACK };
    const UINT64 ubytes = (UINT64)NHIST * W * H * 16 + 256 * 1024ull;
    D3D12_RESOURCE_DESC bd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, ubytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
    ComPtr<ID3D12Resource> upload, readback;
    CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload)));
    CK(dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))); L("resources ok\n");

    auto h16 = [](float f) -> uint16_t {
        uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
        if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00);
        uint32_t h = s | (e << 10) | (m >> 13); uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return (uint16_t)h;
    };
    auto f16 = [](uint16_t h) -> float {
        uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
        if (e == 0) x = s; else if (e == 31) x = s | 0x7f800000 | (m << 13); else x = s | ((e - 15 + 127) << 23) | (m << 13);
        float f; memcpy(&f, &x, 4); return f;
    };

    auto uploadTex = [&](ID3D12Resource* t, DXGI_FORMAT fmt, const std::vector<uint16_t>& px, UINT comp) {
        uint8_t* p = nullptr; upload->Map(0, nullptr, (void**)&p);
        UINT pitch = (UINT)((W * comp * 2u + 255u) & ~255u);
        for (int y = 0; y < H; y++) memcpy(p + pitch * y, px.data() + y * W * comp, W * comp * 2);
        D3D12_TEXTURE_COPY_LOCATION d{ t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
        D3D12_TEXTURE_COPY_LOCATION s{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
        s.PlacedFootprint = { 0, { fmt, (UINT)W, (UINT)H, 1, pitch } };
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        if (t == tOut.Get()) { b.Transition = { t, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST }; cl->ResourceBarrier(1, &b); }
        else { b.Transition = { t, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST }; cl->ResourceBarrier(1, &b); }
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = (t == tOut.Get()) ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        cl->ResourceBarrier(1, &b);
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush();
        alc->Reset(); cl->Reset(alc.Get(), nullptr); upload->Unmap(0, nullptr);
    };
    auto uploadBuf = [&](ID3D12Resource* t, const void* data, UINT64 bytes, D3D12_RESOURCE_STATES after) {
        uint8_t* p = nullptr; upload->Map(0, nullptr, (void**)&p); memcpy(p, data, (size_t)bytes); upload->Unmap(0, nullptr);
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = { t, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
        cl->ResourceBarrier(1, &b); cl->CopyBufferRegion(t, 0, upload.Get(), 0, bytes);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b.Transition.StateAfter = after; cl->ResourceBarrier(1, &b);
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush();
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
    };

    Params P{};
    P.dispW = P.netW = P.rendW = P.mvW = W; P.dispH = P.netH = P.rendH = P.mvH = H;
    P.flags = 8 | 32; // haveDelta + haveMV, linear, not inverted, no overlay
    P.tonemap = 2; P.exposure = 1; P.farPlane = 1000; P.gain = 1; P.split = 0.5f;
    P.mvScaleX = 1.f / W; P.mvScaleY = 1.f / H;
    P.frameId = 8; P.srcFrame = 4; P.histN = 8; P.age = 4; P.maxLag = 8; P.depthTol = 1.0f; // loose depth (uniform)
    P.smooth = 0; P.mode = 0;

    auto runApply = [&]() {
        ID3D12DescriptorHeap* hs[] = { heap.Get() };
        cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(rs.Get()); cl->SetComputeRootDescriptorTable(1, gpu);
        cl->SetComputeRootShaderResourceView(2, tDelta->GetGPUVirtualAddress());
        cl->SetComputeRootUnorderedAccessView(3, tDummyIn->GetGPUVirtualAddress());
        cl->SetComputeRootUnorderedAccessView(4, tDummyDep->GetGPUVirtualAddress());
        cl->SetComputeRootShaderResourceView(5, tFont->GetGPUVirtualAddress());
        cl->SetComputeRootUnorderedAccessView(6, tDummyIn->GetGPUVirtualAddress());
        cl->SetComputeRootShaderResourceView(7, tHist->GetGPUVirtualAddress());
        cl->SetComputeRootUnorderedAccessView(8, tStats->GetGPUVirtualAddress());
        cl->SetComputeRoot32BitConstants(0, 48, &P, 0); cl->SetPipelineState(psoApply.Get());
        cl->Dispatch((W + 7) / 8, (H + 7) / 8, 1);
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition = { tOut.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
        cl->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION s{ tOut.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
        D3D12_TEXTURE_COPY_LOCATION d{ readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
        d.PlacedFootprint = { 0, { DXGI_FORMAT_R16G16B16A16_FLOAT, (UINT)W, (UINT)H, 1, (UINT)row } };
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; cl->ResourceBarrier(1, &b);
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush();
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
    };
    auto readOut = [&]() {
        uint8_t* p = nullptr; readback->Map(0, nullptr, (void**)&p);
        std::vector<float> rgb(W * H * 3);
        for (int y = 0; y < H; y++) {
            auto* r = (uint16_t*)(p + row * y);
            for (int x = 0; x < W; x++) for (int c = 0; c < 3; c++) rgb[(y * W + x) * 3 + c] = f16(r[x * 4 + c]);
        }
        readback->Unmap(0, nullptr); return rgb;
    };

    // ---- identity: strength 0 must leave the output (FSR/copy stand-in) unchanged ----
    std::vector<uint16_t> src(W * H * 4);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float r = (x + 0.5f) / W, g = (y + 0.5f) / H, b = 0.25f;
        int i = (y * W + x) * 4; src[i] = h16(r); src[i + 1] = h16(g); src[i + 2] = h16(b); src[i + 3] = h16(1);
    }
    L("upload out\n"); uploadTex(tOut.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, src, 4); L("uploaded out\n");
    // upload depth as R32
    {
        std::vector<float> df(W * H, 0.5f);
        uint8_t* p = nullptr; upload->Map(0, nullptr, (void**)&p);
        UINT pitch = (UINT)((W * 4u + 255u) & ~255u);
        for (int y = 0; y < H; y++) memcpy(p + pitch * y, df.data() + y * W, W * 4);
        D3D12_TEXTURE_COPY_LOCATION d{ tDep.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
        D3D12_TEXTURE_COPY_LOCATION s{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
        s.PlacedFootprint = { 0, { DXGI_FORMAT_R32_FLOAT, (UINT)W, (UINT)H, 1, pitch } };
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition = { tDep.Get(), 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
        cl->ResourceBarrier(1, &b); cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; cl->ResourceBarrier(1, &b);
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); flush(); alc->Reset(); cl->Reset(alc.Get(), nullptr); upload->Unmap(0, nullptr);
    L("uploaded depth\n");
    }
    // a non-zero delta (would change the image if strength were 1)
    std::vector<float> delta(W * H * 3, 0.4f);
    L("upload delta\n"); uploadBuf(tDelta.Get(), delta.data(), delta.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); L("uploaded delta\n");
    std::vector<float> hist(NHIST * W * H * 4, 0);
    for (int s = 0; s < NHIST; s++) for (int i = 0; i < W * H; i++) hist[(s * W * H + i) * 4 + 2] = 0.5f; // gdepth
    L("upload hist\n"); uploadBuf(tHist.Get(), hist.data(), hist.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); L("uploaded hist\n");
    P.strength = 0;
    L("run identity apply\n"); runApply(); L("identity apply done\n");
    auto out0 = readOut();
    double maxAbs = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float er = out0[(y * W + x) * 3 + 0] - (x + 0.5f) / W;
        float eg = out0[(y * W + x) * 3 + 1] - (y + 0.5f) / H;
        float eb = out0[(y * W + x) * 3 + 2] - 0.25f;
        maxAbs = std::max(maxAbs, (double)std::max(std::abs(er), std::max(std::abs(eg), std::abs(eb))));
    }
    printf("{\"identity_strength0_max_abs\": %.6f, \"ok\": %s}\n", maxAbs, maxAbs < 1e-3 ? "true" : "false");
    int fails = maxAbs >= 1e-3;

    // ---- moving impulse: delta spike at (40,30), backward MV = -8 px / frame, lag 4 -> peak at (72,30) ----
    const int x0 = 40, y0 = 30, shift = 8, lag = 4;
    const int x1 = x0 + shift * lag, y1 = y0;
    std::vector<uint16_t> grey(W * H * 4);
    for (int i = 0; i < W * H; i++) { grey[i * 4] = h16(0.5f); grey[i * 4 + 1] = h16(0.5f); grey[i * 4 + 2] = h16(0.5f); grey[i * 4 + 3] = h16(1); }
    uploadTex(tOut.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, grey, 4);
    std::vector<uint16_t> mv(W * H * 2);
    for (int i = 0; i < W * H; i++) { mv[i * 2] = h16((float)-shift); mv[i * 2 + 1] = h16(0); } // pixels; scale 1/W -> UV
    uploadTex(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, mv, 2);
    std::vector<float> dlt(W * H * 3, 0), hist2(NHIST * W * H * 4, 0);
    dlt[(y0 * W + x0) + 0 * W * H] = 0.4f; // R plane NCHW... wait our deltaAt reads gDelta[o], gDelta[n+o], gDelta[2n+o] so NCHW yes
    // I used (y0*W+x0) + 0*n for R. Good.
    for (int s = 0; s < NHIST; s++) for (int i = 0; i < W * H; i++) {
        hist2[(s * W * H + i) * 4 + 0] = -float(shift) / W; // already in UV? hist stores mv after * mvScale in pack.
        // hist is written in CSPack as mvAtDisplay which is Load*scale, i.e. UV. So store UV: -shift/W.
        hist2[(s * W * H + i) * 4 + 1] = 0;
        hist2[(s * W * H + i) * 4 + 2] = 0.5f;
    }
    uploadBuf(tDelta.Get(), dlt.data(), dlt.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    uploadBuf(tHist.Get(), hist2.data(), hist2.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    P.strength = 1; P.age = (float)lag; P.srcFrame = 4; P.frameId = 8; P.histN = 8; P.tonemap = 2; P.flags = 8 | 32; P.depthTol = 1.0f;
    runApply();
    auto out1 = readOut();
    auto lumAt = [&](int x, int y) { int i = (y * W + x) * 3; return 0.2126f * out1[i] + 0.7152f * out1[i + 1] + 0.0722f * out1[i + 2]; };
    // With tonemap==2 (none), toDisplay = sRGB(saturate(c)), delta added in that space, then inverse.
    // Mid grey 0.5 linear -> sRGB ~0.735, + 0.4 on R, etc. We just look for a luma bump near (x1,y1) and not at (x0,y0).
    float lOld = lumAt(x0, y0), lNew = lumAt(x1, y1), lBg = lumAt(10, 10);
    // search a 5x5 around expected
    float peak = 0; int px = -1, py = -1;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float l = lumAt(x, y); if (l > peak) { peak = l; px = x; py = y; }
    }
    int dist = std::abs(px - x1) + std::abs(py - y1);
    bool landed = dist <= 2 && peak - lBg > 0.05f;
    printf("{\"mv_lag\": %d, \"src\": [%d, %d], \"expected\": [%d, %d], \"peak\": [%d, %d], \"peak_luma\": %.4f, \"src_luma\": %.4f, \"bg_luma\": %.4f, \"landed\": %s, \"no_ghost_at_src\": %s}\n",
           lag, x0, y0, x1, y1, px, py, peak, lOld, lBg, landed ? "true" : "false", (lOld - lBg < 0.05f) ? "true" : "false");
    if (!landed || (lOld - lBg >= 0.05f)) fails++;

    printf("{\"ok\": %s, \"fails\": %d}\n", fails ? "false" : "true", fails);
    if (g_log) { fclose(g_log); g_log = nullptr; }
    CloseHandle(ev);
    TerminateProcess(GetCurrentProcess(), fails ? 4 : 0);
    return fails ? 4 : 0;
}
