// reproduce the live game diffuser path offline (SnapshotInputs + RunChunked, srcW x srcH != net res, delta / full RGB)
#include "diffuser_engine.h"
#include <cstdlib>
#include <chrono>
extern "C" {
    __declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
using Microsoft::WRL::ComPtr;
static bool ReadRaw(const std::string& p, std::vector<float>& out, size_t count) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
    out.resize(count); bool ok = fread(out.data(), 4, count, f) == count; fclose(f); return ok;
}
static bool WriteRaw(const std::string& p, const std::vector<float>& data) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "wb") || !f) return false;
    bool ok = fwrite(data.data(), 4, data.size(), f) == data.size(); fclose(f); return ok;
}
int main(int argc, char** argv) {
    // args: srcW srcH delta(0/1) outPath [staged 0/1] [resMode]
    uint32_t sW = argc > 1 ? atoi(argv[1]) : 854, sH = argc > 2 ? atoi(argv[2]) : 480;
    bool delta = argc > 3 ? atoi(argv[3]) != 0 : true;
    std::string outPath = argc > 4 ? argv[4] : "game_path_out.f32";
    bool staged = argc > 5 ? atoi(argv[5]) != 0 : false;
    int resMode = argc > 6 ? atoi(argv[6]) : 2;
    std::string pkgDir = getenv("OPENNR_DIFF_PKG") ? getenv("OPENNR_DIFF_PKG") : "models\\linalg\\klein_5d20s_1step\\";
    printf("pkg %s\n", pkgDir.c_str());
    ComPtr<IDXGIFactory6> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad; fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    ComPtr<ID3D12Device> dev; D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12Fence> fence; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); uint64_t fv = 0;
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    UINT64 tsFreq = 1; q->GetTimestampFrequency(&tsFreq);
    ComPtr<ID3D12QueryHeap> qh; D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16, 0 }; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf; DiffuserEngine::MkBuf(dev.Get(), 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);
    DiffuserEngine eng; std::string err;
    if (!eng.Load(dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev, pkgDir, true, err)) { printf("LOAD FAILED: %s\n", err.c_str()); return 3; }
    printf("loaded sm610=%d w8a8=%d w4a8=%d i8=%d colMajW8=%d colVAttn=%d fullVae=%d vram=%.1fMB\n", (int)eng.useSm610, (int)eng.useW8A8, (int)eng.useW4A8, eng.psoAttn128I8 ? 1 : 0, (int)eng.useColMajW8, (int)eng.useColVAttn, (int)eng.useFullVaeEnc, eng.TotalVramBytes()/1048576.0);
    if (!eng.SetResolution(resMode, dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev)) { printf("SetResolution failed\n"); return 4; }
    printf("res %ux%u contentW %u Hp %u padTop %u lat %ux%u S_TOT %u scratch B0..B4 MB: %.1f %.1f %.1f %.1f %.1f | OFF_A %u RGB %u DEP %u OUT %u AQ %u\n", eng.W, eng.H, eng.contentW, eng.Hp, eng.padTop, eng.latH, eng.latW, eng.S_TOT,
        eng.bSzAlloc[0]/1048576.0, eng.bSzAlloc[1]/1048576.0, eng.bSzAlloc[2]/1048576.0, eng.bSzAlloc[3]/1048576.0, eng.bSzAlloc[4]/1048576.0,
        eng.OFF_A, eng.OFF_RGB_IO, eng.OFF_DEP_IO, eng.OFF_OUT_IO, eng.OFF_AQ);
    char pfx[256]; sprintf_s(pfx, "game_path_in_%ux%u", sW, sH);
    const size_t nRgb = 3ull * sH * sW, nDep = (size_t)sH * sW;
    std::vector<float> rgb, dep;
    if (!ReadRaw(std::string(pfx) + "_X.f32", rgb, nRgb) || !ReadRaw(std::string(pfx) + "_D.f32", dep, nDep)) { printf("ReadRaw failed %s\n", pfx); return 5; }
    ComPtr<ID3D12Resource> upRgb, upDep, outDelta, rbOut;
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upRgb);
    DiffuserEngine::MkBuf(dev.Get(), nDep * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upDep);
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, outDelta);
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbOut);
    { void* p = nullptr; upRgb->Map(0, nullptr, &p); memcpy(p, rgb.data(), nRgb * 4ull); upRgb->Unmap(0, nullptr);
      upDep->Map(0, nullptr, &p); memcpy(p, dep.data(), nDep * 4ull); upDep->Unmap(0, nullptr); }
    // poison the output buffer so unwritten regions show up
    {
        ComPtr<ID3D12Resource> upP; DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upP);
        std::vector<float> poison(nRgb, -7.0f); void* p = nullptr; upP->Map(0, nullptr, &p); memcpy(p, poison.data(), nRgb * 4ull); upP->Unmap(0, nullptr);
        eng.TransBuf(cl.Get(), outDelta.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        cl->CopyBufferRegion(outDelta.Get(), 0, upP.Get(), 0, nRgb * 4ull);
        eng.TransBuf(cl.Get(), outDelta.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        cl->Close(); ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; q->Signal(fence.Get(), v); if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 60000); }
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
    }
    double gpuMs = 0;
    if (!staged) {
        if (!eng.SnapshotInputs(q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev, upRgb.Get(), upDep.Get(), sW, sH)) { printf("snapshot failed\n"); return 6; }
        if (!eng.RunChunked(q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev, nullptr, nullptr, outDelta.Get(), nullptr, 0, nullptr, 0, delta, gpuMs, qh.Get(), tsBuf.Get(), tsFreq, sW, sH)) { printf("run failed\n"); return 7; }
    } else {
        auto bind = [&]() { ID3D12DescriptorHeap* hs[] = { eng.heap.Get() }; cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(eng.rs.Get()); cl->SetComputeRootDescriptorTable(1, eng.heap->GetGPUDescriptorHandleForHeapStart()); };
        auto submit = [&]() { cl->Close(); ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls); uint64_t v = ++fv; q->Signal(fence.Get(), v); if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 60000); } ca->Reset(); cl->Reset(ca.Get(), nullptr); };
        uint32_t mImg = eng.aux.at("mod_img"), mTxt = eng.aux.at("mod_txt"), mSng = eng.aux.at("mod_sng");
        bind(); eng.RecordEncoderAndInput(cl.Get(), upRgb.Get(), upDep.Get(), sW, sH); submit();
        bind(); for (int i = 0; i < eng.nDouble; i++) eng.RecordDoubleBlock(cl.Get(), i, mImg, mTxt); submit();
        bind(); for (int i = 0; i < eng.nSingle; i++) eng.RecordSingleBlock(cl.Get(), i, mSng); submit();
        bind(); eng.RecordDecoderAndOutput(cl.Get(), outDelta.Get(), delta, sW, sH); submit();
    }
    eng.TransBuf(cl.Get(), outDelta.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl->CopyBufferRegion(rbOut.Get(), 0, outDelta.Get(), 0, nRgb * 4ull);
    eng.TransBuf(cl.Get(), outDelta.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    cl->Close(); { ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls); }
    uint64_t v = ++fv; q->Signal(fence.Get(), v); if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 60000); }
    std::vector<float> out(nRgb); void* p = nullptr; D3D12_RANGE r{ 0, nRgb * 4ull };
    rbOut->Map(0, &r, &p); memcpy(out.data(), p, nRgb * 4ull); D3D12_RANGE w{ 0, 0 }; rbOut->Unmap(0, &w);
    WriteRaw(outPath, out);
    size_t pois = 0; for (float f : out) if (f == -7.0f) pois++;
    printf("DONE src %ux%u delta %d staged %d gpu %.1f ms removed 0x%08lx unwritten %zu -> %s\n", sW, sH, (int)delta, (int)staged, gpuMs, (unsigned long)dev->GetDeviceRemovedReason(), pois, outPath.c_str());
    return 0;
}
