// [hdrvox] HDR voxel-write validation (copy of voxtest.cpp, not shipped). Usage:
//   opennr_voxtest_hdr <adapter: warp|N> <W> <H> <rgb.bin f32 NCHW> <gdepth.bin f32> <out.bin> <iters> <hdr 0|1> <tonemap 0|1|2>
// Same as opennr_voxtest plus VoxProbe::Opts{hdr,tonemap}; also prints max voxel radiance (vox L.rgb where w > 0).
// Runs VoxProbe::Record once (and `iters` timed repeats), writes the [7,H/8,W/8] f32 output and the median.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
#include "vox_probe_host.h"
using Microsoft::WRL::ComPtr;
static std::vector<char> ReadAll(const char* fn) { std::vector<char> v; FILE* f = fopen(fn, "rb"); if (!f) return v; fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET); fread(v.data(), 1, v.size(), f); fclose(f); return v; }
int main(int argc, char** argv) {
    if (argc < 10) { printf("usage: opennr_voxtest_hdr warp|N W H rgb.bin gdepth.bin out.bin iters hdr tonemap\n"); return 2; }
    VoxProbe::Opts vo; vo.hdr = atoi(argv[8]) != 0; vo.tonemap = (uint32_t)atoi(argv[9]); printf("hdr %d tonemap %u\n", (int)vo.hdr, vo.tonemap);
    const bool warp = std::string(argv[1]) == "warp"; const int W = atoi(argv[2]), H = atoi(argv[3]); const int iters = argc > 7 ? atoi(argv[7]) : 0;
    ComPtr<IDXGIFactory4> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad;
    if (warp) fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)); else fac->EnumAdapters1(atoi(argv[1]), &ad);
    if (!ad) { printf("no adapter\n"); return 1; }
    DXGI_ADAPTER_DESC1 dd; ad->GetDesc1(&dd); printf("adapter: %ls\n", dd.Description);
    if (!warp && wcsstr(dd.Description, L"B580") && !GetEnvironmentVariableA("OPENNR_ALLOW_HW", nullptr, 0)) { printf("refusing B580 without OPENNR_ALLOW_HW=1\n"); return 3; }
    ComPtr<ID3D12Device> d; if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) { printf("device failed\n"); return 1; }
    auto rgb = ReadAll(argv[4]), dep = ReadAll(argv[5]);
    if (rgb.size() != (size_t)W * H * 12 || dep.size() != (size_t)W * H * 4) { printf("bad input sizes %zu %zu\n", rgb.size(), dep.size()); return 1; }
    VoxProbe vp; if (!vp.Init(d.Get(), W, H)) { printf("init failed: %s\n", vp.err); return 1; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12CommandAllocator> ca; d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fe; d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)); HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); UINT64 fv = 0;
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); ca->Reset(); cl->Reset(ca.Get(), nullptr); };
    auto mkbuf = [&](UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES s) { ComPtr<ID3D12Resource> r; D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl }; d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, s, nullptr, IID_PPV_ARGS(&r)); return r; };
    const UINT64 outB = (UINT64)VoxProbe::OutFloats(W, H) * 4;
    auto bRgb = mkbuf(rgb.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bDep = mkbuf(dep.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bOut = mkbuf(outB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto up = mkbuf(rgb.size() + dep.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    const UINT64 voxB = (UINT64)VoxProbe::kNC * VoxProbe::kN3 * 16;
    auto rbv = mkbuf(voxB, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rb = mkbuf(outB + 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    void* p = nullptr; up->Map(0, nullptr, &p); memcpy(p, rgb.data(), rgb.size()); memcpy((char*)p + rgb.size(), dep.data(), dep.size()); up->Unmap(0, nullptr);
    cl->CopyBufferRegion(bRgb.Get(), 0, up.Get(), 0, rgb.size()); cl->CopyBufferRegion(bDep.Get(), 0, up.Get(), rgb.size(), dep.size());
    flush();
    vp.RecordZero(cl.Get(), bOut->GetGPUVirtualAddress(), VoxProbe::OutFloats(W, H));
    if (!vp.Record(cl.Get(), bRgb->GetGPUVirtualAddress(), bDep->GetGPUVirtualAddress(), bOut->GetGPUVirtualAddress(), W, H, vo)) { printf("record failed\n"); return 1; }
    cl->CopyBufferRegion(rb.Get(), 0, bOut.Get(), 0, outB);
    cl->CopyBufferRegion(rbv.Get(), 0, vp.vox.Get(), 0, voxB);
    cl->CopyBufferRegion(rb.Get(), outB, vp.hist.Get(), (UINT64)(196608) * 4, 32);
    flush();
    if (d->GetDeviceRemovedReason() != S_OK) { printf("device removed 0x%08lx\n", (unsigned long)d->GetDeviceRemovedReason()); return 1; }
    rb->Map(0, nullptr, &p);
    FILE* f = fopen(argv[6], "wb"); fwrite(p, 1, outB, f); fclose(f);
    const uint32_t* hr = (const uint32_t*)((char*)p + outB); float med; memcpy(&med, &hr[5], 4);
    printf("median_n %u median %.9g fallback %u\n", hr[0], med, hr[6]);
    rb->Unmap(0, nullptr);
    { const float* v = nullptr; rbv->Map(0, nullptr, (void**)&v); float mx = 0; double sm = 0; size_t n = 0, gt1 = 0;
      for (size_t i = 0; i < (size_t)VoxProbe::kNC * VoxProbe::kN3; i++) if (v[i * 4 + 3] > 0) { const float m = std::max(v[i * 4], std::max(v[i * 4 + 1], v[i * 4 + 2])); mx = std::max(mx, m); sm += m; n++; gt1 += m > 1.0f; }
      printf("vox_L occupied %zu max %.6g mean %.6g frac_gt1 %.6f\n", n, mx, n ? sm / n : 0.0, n ? double(gt1) / n : 0.0); rbv->Unmap(0, nullptr); }
    if (iters > 0) {   // timing: whole probe (GPU timestamps)
        D3D12_QUERY_HEAP_DESC qh{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 }; ComPtr<ID3D12QueryHeap> heap; d->CreateQueryHeap(&qh, IID_PPV_ARGS(&heap));
        auto tb = mkbuf(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        UINT64 freq = 1; q->GetTimestampFrequency(&freq); std::vector<double> ms;
        for (int i = 0; i < iters; i++) {
            cl->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            vp.Record(cl.Get(), bRgb->GetGPUVirtualAddress(), bDep->GetGPUVirtualAddress(), bOut->GetGPUVirtualAddress(), W, H, vo);
            cl->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            cl->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tb.Get(), 0);
            flush();
            UINT64* t = nullptr; tb->Map(0, nullptr, (void**)&t); ms.push_back(double(t[1] - t[0]) * 1000.0 / double(freq)); tb->Unmap(0, nullptr);
        }
        std::sort(ms.begin(), ms.end()); printf("probe_ms median %.3f min %.3f max %.3f (n=%d)\n", ms[ms.size() / 2], ms.front(), ms.back(), iters);
    }
    printf("ok\n"); return 0;
}
