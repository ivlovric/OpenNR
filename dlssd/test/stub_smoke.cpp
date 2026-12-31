// Offline smoke test for OpenNR_dlssd.dll on WARP: fake RR parameter block, fake G-buffer, N evaluations.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
struct ID3D11Resource;
#include "nvsdk_ngx_defs.h"
#include "nvsdk_ngx_params.h"
using Microsoft::WRL::ComPtr;

struct Params : NVSDK_NGX_Parameter {
    struct V { int t = 0; unsigned long long u = 0; double d = 0; void* p = nullptr; };
    std::map<std::string, V> m;
    void Set(const char* n, unsigned long long v) override { m[n] = { 1, v, (double)v }; }
    void Set(const char* n, float v) override { m[n] = { 2, (unsigned long long)v, v }; }
    void Set(const char* n, double v) override { m[n] = { 2, (unsigned long long)v, v }; }
    void Set(const char* n, unsigned int v) override { m[n] = { 1, v, (double)v }; }
    void Set(const char* n, int v) override { m[n] = { 1, (unsigned long long)(long long)v, (double)v }; }
    void Set(const char* n, ID3D11Resource* v) override { m[n] = { 3, 0, 0, v }; }
    void Set(const char* n, ID3D12Resource* v) override { m[n] = { 3, 0, 0, v }; }
    void Set(const char* n, void* v) override { m[n] = { 3, 0, 0, v }; }
    template <class T> NVSDK_NGX_Result num(const char* n, T* o) const { auto it = m.find(n); if (it == m.end()) return NVSDK_NGX_Result_Fail; *o = it->second.t == 3 ? T{} : (it->second.t == 2 ? (T)it->second.d : (T)it->second.u); return NVSDK_NGX_Result_Success; }
    NVSDK_NGX_Result Get(const char* n, unsigned long long* o) const override { return num(n, o); }
    NVSDK_NGX_Result Get(const char* n, float* o) const override { return num(n, o); }
    NVSDK_NGX_Result Get(const char* n, double* o) const override { return num(n, o); }
    NVSDK_NGX_Result Get(const char* n, unsigned int* o) const override { return num(n, o); }
    NVSDK_NGX_Result Get(const char* n, int* o) const override { return num(n, o); }
    NVSDK_NGX_Result Get(const char* n, ID3D11Resource** o) const override { auto it = m.find(n); if (it == m.end()) return NVSDK_NGX_Result_Fail; *o = (ID3D11Resource*)it->second.p; return NVSDK_NGX_Result_Success; }
    NVSDK_NGX_Result Get(const char* n, ID3D12Resource** o) const override { auto it = m.find(n); if (it == m.end()) return NVSDK_NGX_Result_Fail; *o = (ID3D12Resource*)it->second.p; return NVSDK_NGX_Result_Success; }
    NVSDK_NGX_Result Get(const char* n, void** o) const override { auto it = m.find(n); if (it == m.end()) return NVSDK_NGX_Result_Fail; *o = it->second.p; return NVSDK_NGX_Result_Success; }
    void Reset() override { m.clear(); }
};

typedef NVSDK_NGX_Result (*PInit)(unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
typedef NVSDK_NGX_Result (*PCreate)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
typedef NVSDK_NGX_Result (*PEval)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, NVSDK_NGX_Parameter*, void*);
typedef NVSDK_NGX_Result (*PRel)(NVSDK_NGX_Handle*);
typedef NVSDK_NGX_Result (*PShut)(ID3D12Device*);

static ComPtr<ID3D12Device> dev;
static ComPtr<ID3D12Resource> Tex(UINT w, UINT h, DXGI_FORMAT f, bool uav, const void* data, UINT bpp, ComPtr<ID3D12GraphicsCommandList> cl, std::vector<ComPtr<ID3D12Resource>>& keep) {
    D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = f; d.SampleDesc.Count = 1; d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ComPtr<ID3D12Resource> t;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&t)))) { printf("tex fail\n"); exit(2); }
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT64 total; dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES up{ D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> ub; dev->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ub));
    BYTE* p; ub->Map(0, nullptr, (void**)&p);
    for (UINT y = 0; y < h; y++) memcpy(p + fp.Offset + y * fp.Footprint.RowPitch, (const BYTE*)data + size_t(y) * w * bpp, size_t(w) * bpp);
    ub->Unmap(0, nullptr);
    D3D12_TEXTURE_COPY_LOCATION dst{ t.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; dst.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION src{ ub.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; src.PlacedFootprint = fp;
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = { t.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
    cl->ResourceBarrier(1, &b);
    keep.push_back(ub);
    return t;
}
static uint16_t Half(float f) { uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00); return (uint16_t)(s | (e << 10) | (m >> 13)); }

int main(int argc, char** argv) {
    const wchar_t* dllPath = L"OpenNR_dlssd.dll";
    int frames = argc > 1 ? atoi(argv[1]) : 30;
    bool hw = argc > 2 && !strcmp(argv[2], "hw");
    ComPtr<IDXGIFactory4> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter> ad;
    if (hw) fac->EnumAdapters(0, &ad); else fac->EnumWarpAdapter(IID_PPV_ARGS(&ad));
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) { printf("device fail\n"); return 2; }
    DXGI_ADAPTER_DESC add; ad->GetDesc(&add); printf("adapter: %ls\n", add.Description);
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12CommandAllocator> al; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fe; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)); UINT64 fv = 0; HANDLE ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); al->Reset(); cl->Reset(al.Get(), nullptr); };

    HMODULE m = LoadLibraryW(dllPath); if (!m) { printf("load fail %lu\n", GetLastError()); return 3; }
    auto init = (PInit)GetProcAddress(m, "NVSDK_NGX_D3D12_Init_Ext"); auto create = (PCreate)GetProcAddress(m, "NVSDK_NGX_D3D12_CreateFeature");
    auto eval = (PEval)GetProcAddress(m, "NVSDK_NGX_D3D12_EvaluateFeature"); auto rel = (PRel)GetProcAddress(m, "NVSDK_NGX_D3D12_ReleaseFeature");
    auto shut = (PShut)GetProcAddress(m, "NVSDK_NGX_D3D12_Shutdown1");
    if (!init || !create || !eval || !rel || !shut) { printf("exports missing\n"); return 4; }

    const UINT W = argc > 3 ? (UINT)atoi(argv[3]) : 160, H = W * 9 / 16, OW = W * 2, OH = H * 2;
    const bool stat = argc > 6 && !strcmp(argv[6], "static"); const int ahead = argc > 7 ? std::max(1, atoi(argv[7])) : 1;
    const float ffRate = argc > 8 ? (float)atof(argv[8]) : 0.0f;
    const float noiseAmp = argc > 4 ? (float)atof(argv[4]) : 0.0f;
    std::vector<ComPtr<ID3D12Resource>> keep;
    std::vector<uint16_t> col(W * H * 4), mvd(W * H * 2); std::vector<float> dep(W * H); std::vector<uint32_t> nrm(W * H), alb(W * H); std::vector<uint8_t> rough(W * H);
    for (UINT y = 0; y < H; y++) for (UINT x = 0; x < W; x++) { size_t i = y * W + x;
        auto hsh = [](uint32_t v) { v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b; v ^= v >> 16; return (v & 0xffff) / 65535.0f * 2.0f - 1.0f; };
        col[i * 4 + 0] = Half(std::max(0.0f, x / float(W) + noiseAmp * hsh(uint32_t(i) * 3 + 1))); col[i * 4 + 1] = Half(std::max(0.0f, y / float(H) + noiseAmp * hsh(uint32_t(i) * 3 + 2))); col[i * 4 + 2] = Half(std::max(0.0f, 0.25f + noiseAmp * hsh(uint32_t(i) * 3 + 3))); col[i * 4 + 3] = Half(1);
        if (ffRate > 0.0f) { auto h2 = [](uint32_t v) { v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b; v ^= v >> 16; return (v & 0xffff) / 65535.0f; }; if (h2(uint32_t(i) * 7 + 5) < ffRate) { col[i * 4 + 0] = Half(60.0f); col[i * 4 + 1] = Half(40.0f); col[i * 4 + 2] = Half(30.0f); } }
        mvd[i * 2] = Half(stat ? 0.0f : 0.5f); mvd[i * 2 + 1] = Half(stat ? 0.0f : -0.25f); dep[i] = stat ? 0.5f + 0.0005f * (x % 64) : 0.001f * (x + 1);
        nrm[i] = (512u) | (256u << 10) | (1023u << 20) | (3u << 30); alb[i] = 0xff000000u | (x & 0xff) | ((y & 0xff) << 8) | (0x80 << 16); rough[i] = uint8_t(x * 255 / W); }
    auto color = Tex(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false, col.data(), 8, cl, keep);
    auto depth = Tex(W, H, DXGI_FORMAT_R32_TYPELESS, false, dep.data(), 4, cl, keep);
    auto mv = Tex(W, H, DXGI_FORMAT_R16G16_FLOAT, false, mvd.data(), 4, cl, keep);
    auto normals = Tex(W, H, DXGI_FORMAT_R10G10B10A2_UNORM, false, nrm.data(), 4, cl, keep);
    auto albedo = Tex(W, H, DXGI_FORMAT_R8G8B8A8_TYPELESS, false, alb.data(), 4, cl, keep);
    auto roughness = Tex(W, H, DXGI_FORMAT_R8_UNORM, false, rough.data(), 1, cl, keep);
    std::vector<uint16_t> z(OW * OH * 4, 0);
    auto out = Tex(OW, OH, DXGI_FORMAT_R16G16B16A16_FLOAT, true, z.data(), 8, cl, keep);
    flush();

    if (init(1234, L".", dev.Get(), NVSDK_NGX_Version_API, nullptr) != NVSDK_NGX_Result_Success) { printf("init fail\n"); return 5; }
    Params P;
    P.Set("DLSS.Feature.Create.Flags", (int)(NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted));
    P.Set("Width", W); P.Set("Height", H); P.Set("OutWidth", OW); P.Set("OutHeight", OH);
    NVSDK_NGX_Handle* h = nullptr;
    if (create(cl.Get(), NVSDK_NGX_Feature_RayReconstruction, &P, &h) != NVSDK_NGX_Result_Success || !h) { printf("create fail\n"); return 6; }
    float w2v[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
    float n = 0.1f, fa = 1000.f, t = 1.0f / tanf(0.5f * 1.0471976f);
    float v2c[16] = { t / (16.f / 9.f),0,0,0, 0,t,0,0, 0,0,fa / (fa - n),1, 0,0,-n * fa / (fa - n),0 };
    P.Set("Color", color.Get()); P.Set("Depth", depth.Get()); P.Set("MotionVectors", mv.Get()); P.Set("Output", out.Get());
    P.Set("GBuffer.Normals", normals.Get()); P.Set("GBuffer.Albedo", albedo.Get()); P.Set("GBuffer.Roughness", roughness.Get());
    P.Set("GBuffer.Emissive", (ID3D12Resource*)nullptr);
    P.Set("WorldToViewMatrix", (void*)w2v); P.Set("ViewToClipMatrix", (void*)v2c);
    P.Set("MV.Scale.X", 1.0f); P.Set("MV.Scale.Y", 1.0f); P.Set("DLSS.Pre.Exposure", 1.0f);
    for (int i = 0; i < frames; i++) {
        w2v[12] = stat ? 0.0f : -0.1f * i; // camera moves +x (row-vector translation)
        P.Set("Jitter.Offset.X", 0.25f * ((i & 1) ? 1 : -1)); P.Set("Jitter.Offset.Y", 0.0f); P.Set("Reset", i == 0 ? 1 : 0);
        auto r = eval(cl.Get(), h, &P, nullptr);
        if (r != NVSDK_NGX_Result_Success) { printf("eval %d fail %x\n", i, (unsigned)r); return 7; }
        if ((i + 1) % ahead == 0 || i == frames - 1) { flush(); if (argc > 5) Sleep((DWORD)atoi(argv[5]) * ahead); }
    }
    // read output centre pixel
    D3D12_RESOURCE_DESC od = out->GetDesc(); D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT64 total; dev->GetCopyableFootprints(&od, 0, 1, 0, &fp, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES rp{ D3D12_HEAP_TYPE_READBACK }; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb; dev->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb));
    D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition = { out.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE }; cl->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION dst{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; dst.PlacedFootprint = fp; D3D12_TEXTURE_COPY_LOCATION src{ out.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr); flush();
    uint16_t* p; rb->Map(0, nullptr, (void**)&p);
    auto hf = [](uint16_t hv) { uint32_t s = (hv & 0x8000) << 16, e = (hv >> 10) & 31, mm = hv & 1023; uint32_t x = e ? (s | ((e - 15 + 127) << 23) | (mm << 13)) : s; float f; memcpy(&f, &x, 4); return f; };
    int cx = OW / 2, cy = OH / 2; uint16_t* px = (uint16_t*)((BYTE*)p + cy * fp.Footprint.RowPitch) + cx * 4;
    printf("output centre (%d,%d) = %.4f %.4f %.4f %.4f (bilinear expects ~%.4f %.4f 0.25 1)\n", cx, cy, hf(px[0]), hf(px[1]), hf(px[2]), hf(px[3]), (cx * 0.5f) / W, (cy * 0.5f) / H);
    {   // mean absolute deviation of the interior from the clean gradient (output = 2x bilinear of the colour input)
        double mad = 0; long cnt = 0; int bad = 0;
        for (UINT oy = OH / 8; oy < OH - OH / 8; oy++) for (UINT ox = OW / 8; ox < OW - OW / 8; ox++) {
            uint16_t* q = (uint16_t*)((BYTE*)p + oy * fp.Footprint.RowPitch) + ox * 4; float r = hf(q[0]), g = hf(q[1]), bb = hf(q[2]);
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bb)) { bad++; continue; }
            mad += (fabs(r - (ox * 0.5f) / W) + fabs(g - (oy * 0.5f) / H) + fabs(bb - 0.25f)) / 3.0; cnt++; }
        printf("MAD vs clean gradient: %.5f over %ld px, nonfinite %d, noise amp %.3f\n", cnt ? mad / cnt : -1.0, cnt, bad, noiseAmp);
    }
    rb->Unmap(0, nullptr);
    rel(h); shut(dev.Get());
    printf("SMOKE OK, %d frames\n", frames);
    return 0;
}
