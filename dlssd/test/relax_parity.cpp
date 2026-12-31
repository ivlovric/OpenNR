// [relax 2026-12-13] ReLAX real-frame harness (copy of kp_parity): f16 inputs + roughness, writes every frame output.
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
#include <cstdlib>
#pragma comment(lib, "version.lib")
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

static std::vector<char> RdF(const std::string& p) { std::vector<char> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) { printf("missing %s\n", p.c_str()); exit(9); } fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); v.resize(n); fread(v.data(), 1, n, f); fclose(f); return v; }
// [hybrid2 2026-12-14] Agility SDK 621 (same as hlsl_sm610_bench) so SM 6.10 LinAlg PSOs can be created
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = 621; }
extern "C" { __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
int main(int argc, char** argv) {
    const std::string D = argc > 1 ? argv[1] : "parity_kpcn"; const int N = argc > 2 ? atoi(argv[2]) : 6; const UINT W = 1920, H = 1080;
    ComPtr<IDXGIFactory4> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac)); ComPtr<IDXGIAdapter> ad; fac->EnumAdapters(0, &ad);
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) { printf("device fail\n"); return 2; }
    DXGI_ADAPTER_DESC add; ad->GetDesc(&add); printf("adapter: %ls\n", add.Description);
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12CommandAllocator> al; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fe; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)); UINT64 fv = 0; HANDLE ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); al->Reset(); cl->Reset(al.Get(), nullptr); };
    HMODULE m = LoadLibraryW(L"OpenNR_dlssd.dll"); if (!m) { printf("load fail %lu\n", GetLastError()); return 3; }
    auto init = (PInit)GetProcAddress(m, "NVSDK_NGX_D3D12_Init_Ext"); auto create = (PCreate)GetProcAddress(m, "NVSDK_NGX_D3D12_CreateFeature");
    auto eval = (PEval)GetProcAddress(m, "NVSDK_NGX_D3D12_EvaluateFeature"); auto rel = (PRel)GetProcAddress(m, "NVSDK_NGX_D3D12_ReleaseFeature"); auto shut = (PShut)GetProcAddress(m, "NVSDK_NGX_D3D12_Shutdown1");
    std::vector<ComPtr<ID3D12Resource>> keep;
    struct Fr { ComPtr<ID3D12Resource> c, a, n, z, mv, r; }; std::vector<Fr> F(N);
    for (int i = 0; i < N; i++) { auto pf = [&](const char* k) { return D + "\\f" + std::to_string(i) + "_" + k + ".bin"; };
        auto c = RdF(pf("hdr")), a = RdF(pf("alb")), n = RdF(pf("nrm")), z = RdF(pf("z")), mv = RdF(pf("mv")), r = RdF(pf("rgh"));
        F[i].c = Tex(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false, c.data(), 8, cl, keep); F[i].a = Tex(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false, a.data(), 8, cl, keep);
        F[i].n = Tex(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false, n.data(), 8, cl, keep); F[i].z = Tex(W, H, DXGI_FORMAT_R32_FLOAT, false, z.data(), 4, cl, keep);
        F[i].mv = Tex(W, H, DXGI_FORMAT_R16G16_FLOAT, false, mv.data(), 4, cl, keep); F[i].r = Tex(W, H, DXGI_FORMAT_R16_FLOAT, false, r.data(), 2, cl, keep); flush(); }
    std::vector<uint16_t> z0(W * H * 4, 0); auto out = Tex(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, true, z0.data(), 8, cl, keep); flush();
    if (init(1234, L".", dev.Get(), NVSDK_NGX_Version_API, nullptr) != NVSDK_NGX_Result_Success) { printf("init fail\n"); return 5; }
    Params P; P.Set("DLSS.Feature.Create.Flags", (int)(NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted));
    P.Set("Width", W); P.Set("Height", H); P.Set("OutWidth", W); P.Set("OutHeight", H);
    NVSDK_NGX_Handle* h = nullptr; if (create(cl.Get(), NVSDK_NGX_Feature_RayReconstruction, &P, &h) != NVSDK_NGX_Result_Success || !h) { printf("create fail\n"); return 6; }
    P.Set("Output", out.Get()); P.Set("MV.Scale.X", 1.0f); P.Set("MV.Scale.Y", 1.0f); P.Set("DLSS.Pre.Exposure", 1.0f);
    ComPtr<ID3D12QueryHeap> qh; D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 256, 0 }; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    auto setF = [&](int i) { P.Set("Color", F[i].c.Get()); P.Set("Depth", F[i].z.Get()); P.Set("MotionVectors", F[i].mv.Get()); P.Set("GBuffer.Normals", F[i].n.Get()); P.Set("GBuffer.Albedo", F[i].a.Get()); P.Set("GBuffer.Roughness", F[i].r.Get()); };
    const bool BENCH = getenv("OPENNR_ZT_BENCH") != nullptr; const char* eo_ = getenv("OPENNR_PAR_OUT"); const std::string OD = eo_ ? std::string(eo_) : D; const char* el_ = getenv("OPENNR_PAR_LAST"); const int LASTK = el_ ? atoi(el_) : 1000000;
    for (int i = 0; i < N; i++) { setF(i); P.Set("Reset", i == 0 ? 1 : 0); if (eval(cl.Get(), h, &P, nullptr) != NVSDK_NGX_Result_Success) { printf("eval fail\n"); return 7; } flush(); if (BENCH) continue;
    D3D12_RESOURCE_DESC od = out->GetDesc(); D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT64 total; dev->GetCopyableFootprints(&od, 0, 1, 0, &fp, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES rp{ D3D12_HEAP_TYPE_READBACK }; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb; dev->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb));
    D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition = { out.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE }; cl->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION dst{ rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; dst.PlacedFootprint = fp; D3D12_TEXTURE_COPY_LOCATION src{ out.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr); b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; cl->ResourceBarrier(1, &b); flush();
    BYTE* p; rb->Map(0, nullptr, (void**)&p); if (i >= N - LASTK) { FILE* fo = fopen((OD + "\\o" + std::to_string(i) + ".bin").c_str(), "wb"); for (UINT y = 0; y < H; y++) fwrite(p + y * fp.Footprint.RowPitch, 1, W * 8, fo); fclose(fo); } rb->Unmap(0, nullptr);
    }
    D3D12_HEAP_PROPERTIES rp{ D3D12_HEAP_TYPE_READBACK }; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // GPU time: 40 evals of the last frame (history valid), timestamps around each eval
    UINT64 freq = 0; q->GetTimestampFrequency(&freq); std::vector<double> ms;
    ComPtr<ID3D12Resource> tb; bd.Width = 16; dev->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tb));
    const int NW = BENCH ? 100 : 0, NT = BENCH ? 500 : 40; for (int k = 0; k < NW; k++) { setF(k % N); P.Set("Reset", 0); eval(cl.Get(), h, &P, nullptr); flush(); }
    for (int k = 0; k < NT; k++) { if (BENCH) setF(k % N); P.Set("Reset", 0); cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0); eval(cl.Get(), h, &P, nullptr); cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tb.Get(), 0); flush(); UINT64* t; tb->Map(0, nullptr, (void**)&t); ms.push_back(double(t[1] - t[0]) * 1000.0 / freq); tb->Unmap(0, nullptr); }
    if (BENCH) { eval(cl.Get(), h, &P, nullptr); flush(); }
    std::sort(ms.begin(), ms.end()); double sum = 0; for (double v : ms) sum += v; size_t n_ = ms.size();
    printf("GPU eval time 1920x1080: median %.3f ms, min %.3f ms, max %.3f ms\n", ms[n_ / 2], ms.front(), ms.back());
    printf("BENCH n %d warmup %d: median %.3f p5 %.3f p95 %.3f mean %.3f ms\n", (int)n_, NW, ms[(size_t)(0.50 * (n_ - 1) + 0.5)], ms[(size_t)(0.05 * (n_ - 1) + 0.5)], ms[(size_t)(0.95 * (n_ - 1) + 0.5)], sum / n_);
    { HMODULE dc = GetModuleHandleW(L"D3D12Core.dll"); wchar_t wp[MAX_PATH] = L"?"; if (dc) GetModuleFileNameW(dc, wp, MAX_PATH); DWORD hv_ = 0; DWORD sz_ = dc ? GetFileVersionInfoSizeW(wp, &hv_) : 0; char vs[64] = "?"; if (sz_) { std::vector<char> vb(sz_); if (GetFileVersionInfoW(wp, 0, sz_, vb.data())) { VS_FIXEDFILEINFO* fi = nullptr; UINT fl = 0; if (VerQueryValueW(vb.data(), L"\\", (void**)&fi, &fl) && fi) sprintf(vs, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS)); } } printf("D3D12Core loaded: %ls version %s | timestamp freq %llu\n", wp, vs, (unsigned long long)freq); }
    rel(h); shut(dev.Get()); printf("PARITY_RUN_OK\n"); return 0;
}
