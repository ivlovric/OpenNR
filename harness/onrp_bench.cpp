// onrp_bench - standalone D3D12 test for the OpenNR HLSL backend (same onrp_runtime.h as the plugin).
//   onrp_bench.exe model.onrp io_dir [iters] [--profile]
// io_dir/<input>.f32 (raw fp32 NCHW) for every program input; writes io_dir/<output>.hlsl.f32 and prints JSON timings.
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
#include "../src/onrp_runtime.h"
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
using Microsoft::WRL::ComPtr;

static ComPtr<ID3D12Resource> Buf(ID3D12Device* d, D3D12_HEAP_TYPE ht, UINT64 n, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) {
    ComPtr<ID3D12Resource> r; D3D12_HEAP_PROPERTIES hp{ ht };
    D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
    if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) { printf("{\"error\":\"buffer alloc\"}\n"); exit(2); }
    return r;
}

int wmain(int argc, wchar_t** argv) {
    if (argc < 3) { printf("usage: onrp_bench model.onrp io_dir [iters] [--profile]\n"); return 1; }
    int iters = argc > 3 ? _wtoi(argv[3]) : 50; bool profile = false;
    for (int i = 3; i < argc; i++) if (!wcscmp(argv[i], L"--profile")) profile = true;
    if (iters <= 0) iters = 50;
    onrp::Program prog; std::string err;
    if (!prog.Load(argv[1], err)) { printf("{\"error\":\"load: %s\"}\n", err.c_str()); return 2; }
    ComPtr<IDXGIFactory6> fac; CreateDXGIFactory2(0, IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad; fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 add{}; ad->GetDesc1(&add);
    ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("{\"error\":\"device\"}\n"); return 2; }
    char an[128]; WideCharToMultiByte(CP_UTF8, 0, add.Description, -1, an, sizeof an, nullptr, nullptr);
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fence; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)); UINT64 fv = 0;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto submit = [&]() {
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fence.Get(), ++fv);
        fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE);
        if (FAILED(dev->GetDeviceRemovedReason())) { printf("{\"error\":\"device removed 0x%08lx\"}\n", (unsigned long)dev->GetDeviceRemovedReason()); exit(3); }
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
    };
    LARGE_INTEGER t0, t1, fq; QueryPerformanceFrequency(&fq); QueryPerformanceCounter(&t0);
    onrp::Runner run;
    if (!run.Init(dev.Get(), prog, err)) { printf("{\"error\":\"init: %s\"}\n", err.c_str()); return 2; }
    QueryPerformanceCounter(&t1); double initMs = 1000.0 * double(t1.QuadPart - t0.QuadPart) / double(fq.QuadPart);
    ID3D12Resource* ext[onrp::kMaxExt] = {}; std::vector<ComPtr<ID3D12Resource>> keep, ups;
    float params[4] = { 1, 1, 1, 1 };
    const onrp::Io* outIo = nullptr;
    for (auto& x : prog.io) {
        if (x.kind == onrp::IO_PARAM) continue;
        auto b = Buf(dev.Get(), D3D12_HEAP_TYPE_DEFAULT, UINT64(x.numel) * 4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ext[x.slot] = b.Get(); keep.push_back(b);
        if (x.kind == onrp::IO_OUT) { outIo = &x; continue; }
        std::wstring fn = std::wstring(argv[2]) + L"\\" + std::wstring(x.name.begin(), x.name.end()) + L".f32";
        FILE* f = _wfopen(fn.c_str(), L"rb"); if (!f) { printf("{\"error\":\"missing input %s\"}\n", x.name.c_str()); return 2; }
        std::vector<float> v(x.numel); size_t got = fread(v.data(), 4, x.numel, f); fclose(f);
        if (got != x.numel) { printf("{\"error\":\"short input %s\"}\n", x.name.c_str()); return 2; }
        auto u = Buf(dev.Get(), D3D12_HEAP_TYPE_UPLOAD, UINT64(x.numel) * 4, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mp; u->Map(0, nullptr, &mp); memcpy(mp, v.data(), v.size() * 4); u->Unmap(0, nullptr); ups.push_back(u);
        cl->CopyBufferRegion(b.Get(), 0, u.Get(), 0, UINT64(x.numel) * 4);
    }
    submit();
    if (!outIo) { printf("{\"error\":\"no output\"}\n"); return 2; }
    const UINT nOps = (UINT)prog.ops.size(), nTs = profile ? nOps + 1 : 2;
    D3D12_QUERY_HEAP_DESC qh{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, nTs, 0 }; ComPtr<ID3D12QueryHeap> qheap; dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&qheap));
    auto rb = Buf(dev.Get(), D3D12_HEAP_TYPE_READBACK, UINT64(nTs) * 8, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    UINT64 tsf = 0; q->GetTimestampFrequency(&tsf);
    std::vector<double> ms; std::vector<double> perOp(nOps, 0.0);
    // first run (also uploads weights) + output check
    run.Record(cl.Get(), ext, params); submit();
    for (int it = 0; it < iters + 5; it++) {
        if (!profile) {
            cl->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            run.Record(cl.Get(), ext, params);
            cl->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        } else {
            run.Record(cl.Get(), ext, params);   // binds root sig / heap; then re-run op by op with timestamps
            D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            cl->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for (UINT i = 0; i < nOps; i++) { cl->ResourceBarrier(1, &ub); run.RecordOp(cl.Get(), i); cl->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i + 1); }
        }
        cl->ResolveQueryData(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nTs, rb.Get(), 0);
        submit();
        if (it < 5) continue;
        UINT64* t; D3D12_RANGE r{ 0, nTs * 8 }; rb->Map(0, &r, (void**)&t);
        ms.push_back(1000.0 * double(t[nTs - 1] - t[0]) / double(tsf));
        if (profile) for (UINT i = 0; i < nOps; i++) perOp[i] += 1000.0 * double(t[i + 1] - t[i]) / double(tsf) / iters;
        D3D12_RANGE w0{ 0, 0 }; rb->Unmap(0, &w0);
    }
    // read back output
    auto ob = Buf(dev.Get(), D3D12_HEAP_TYPE_READBACK, UINT64(outIo->numel) * 4, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_RESOURCE_BARRIER tb{}; tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; tb.Transition.pResource = ext[outIo->slot];
    tb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES; tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON; tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cl->ResourceBarrier(1, &tb);
    cl->CopyBufferRegion(ob.Get(), 0, ext[outIo->slot], 0, UINT64(outIo->numel) * 4); submit();
    float* o; ob->Map(0, nullptr, (void**)&o);
    std::wstring on = std::wstring(argv[2]) + L"\\" + std::wstring(outIo->name.begin(), outIo->name.end()) + L".hlsl.f32";
    FILE* f = _wfopen(on.c_str(), L"wb"); fwrite(o, 4, outIo->numel, f); fclose(f); ob->Unmap(0, nullptr);
    std::sort(ms.begin(), ms.end());
    double mean = 0; for (double v : ms) mean += v; mean /= ms.size();
    printf("{\"adapter\":\"%s\",\"ops\":%u,\"shaders\":%zu,\"arena_mb\":%.1f,\"init_ms\":%.1f,\"iters\":%d,\"profile\":%d,\"gpu_ms_median\":%.3f,\"gpu_ms_mean\":%.3f,\"gpu_ms_min\":%.3f,\"gpu_ms_max\":%.3f",
        an, nOps, prog.shaders.size(), prog.h.arenaBytes / 1048576.0, initMs, iters, (int)profile, ms[ms.size() / 2], mean, ms.front(), ms.back());
    if (profile) { printf(",\"per_op_ms\":["); for (UINT i = 0; i < nOps; i++) printf("%s%.4f", i ? "," : "", perOp[i]); printf("]"); }
    printf("}\n");
    return 0;
}
