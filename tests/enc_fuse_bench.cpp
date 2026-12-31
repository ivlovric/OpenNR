// OpenNR perf/enc-fuse benchmark + encoder-latent & end-to-end parity verifier
// Usage: enc_fuse_bench.exe <pkgDir> <outPrefix> [runs=5] [warmup=2] [forceCs62=0] [wantSm610=1] [frames=1]
#include "diffuser_engine.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <dxgi1_4.h>

extern "C" {
    __declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using Microsoft::WRL::ComPtr;

static bool ReadRaw(const std::string& p, std::vector<float>& out, size_t count) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
    out.resize(count); bool ok = fread(out.data(), 4, count, f) == count; fclose(f); return ok;
}
static bool WriteRawBytes(const std::string& p, const void* data, size_t bytes) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "wb") || !f) return false;
    bool ok = fwrite(data, 1, bytes, f) == bytes; fclose(f); return ok;
}

static double Median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: enc_fuse_bench.exe <pkgDir> <outPrefix> [runs=5] [warmup=2] [forceCs62=0] [wantSm610=1] [frames=1]\n");
        return 1;
    }
    std::string pkgDir = argv[1];
    std::string outPfx = argv[2];
    int runs = argc > 3 ? atoi(argv[3]) : 5;
    int warmup = argc > 4 ? atoi(argv[4]) : 2;
    bool forceCs62 = argc > 5 ? (atoi(argv[5]) != 0) : false;
    bool wantSm610 = argc > 6 ? (atoi(argv[6]) != 0) : true;
    int nFrames = argc > 7 ? atoi(argv[7]) : 1;

    ComPtr<IDXGIFactory6> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad;
    fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);

    ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("D3D12CreateDevice failed\n"); return 2; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12Fence> fence; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); uint64_t fv = 0;
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    UINT64 tsFreq = 1; q->GetTimestampFrequency(&tsFreq);
    ComPtr<ID3D12QueryHeap> qh; D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16, 0 }; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf; DiffuserEngine::MkBuf(dev.Get(), 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);

    DiffuserEngine eng;
    std::string err;
    if (!eng.Load(dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev, pkgDir, wantSm610, err)) {
        printf("LOAD FAILED: %s\n", err.c_str()); return 3;
    }
    eng.forceCs62Conv = forceCs62;
    const uint32_t W = 960, H = 540;
    if (!eng.SetResolution(2, dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev)) {
        printf("SetResolution failed\n"); return 4;
    }
    printf("LOADED arch=%dD+%dS mlpH=%u sm610=%d forceCs62=%d fullVae=%d encFast=%u noEncFuse=%d\n",
        eng.nDouble, eng.nSingle, eng.mlpHidden, (int)eng.useSm610, (int)eng.forceCs62Conv, (int)eng.useFullVaeEnc,
        eng.encFastCount, getenv("OPENNR_DIFFUSER_NO_ENCFUSE") ? 1 : 0);

    const size_t nRgb = 3ull * H * W, nDep = (size_t)H * W;
    std::vector<float> baseRgb, baseDep;
    if (!ReadRaw("ref_540p_X.f32", baseRgb, nRgb) || !ReadRaw("ref_540p_D.f32", baseDep, nDep)) {
        printf("ReadRaw input failed\n"); return 5;
    }

    const uint32_t latElems = 32u * (eng.Hp / 8u) * (eng.W / 8u);
    const size_t latBytes = (size_t)latElems * 2ull;
    ComPtr<ID3D12Resource> upRgb, upDep, rbOut, rbLat;
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upRgb);
    DiffuserEngine::MkBuf(dev.Get(), nDep * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upDep);
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbOut);
    DiffuserEngine::MkBuf(dev.Get(), latBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbLat);

    auto uploadFrame = [&](int fi) {
        std::vector<float> rgb = baseRgb, dep = baseDep;
        if (fi == 1) {
            for (size_t i = 0; i < nRgb; i++) rgb[i] = std::min(1.0f, std::max(0.0f, rgb[i] * 0.75f + 0.12f));
        } else if (fi == 2) {
            // Horizontal flip + tint for a distinct spatial pattern
            for (uint32_t c = 0; c < 3; c++)
                for (uint32_t y = 0; y < H; y++)
                    for (uint32_t x = 0; x < W; x++)
                        rgb[(c * H + y) * W + x] = baseRgb[(c * H + y) * W + (W - 1 - x)];
        }
        void* p = nullptr;
        upRgb->Map(0, nullptr, &p); memcpy(p, rgb.data(), nRgb * 4ull); upRgb->Unmap(0, nullptr);
        upDep->Map(0, nullptr, &p); memcpy(p, dep.data(), nDep * 4ull); upDep->Unmap(0, nullptr);
    };

    auto waitStage = [&](double& stageMs) -> bool {
        cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsBuf.Get(), 0);
        if (FAILED(cl->Close())) return false;
        ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; q->Signal(fence.Get(), v);
        if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); if (WaitForSingleObject(ev, 60000) != WAIT_OBJECT_0) return false; }
        UINT64* ts = nullptr; D3D12_RANGE r{ 0, 16 };
        tsBuf->Map(0, &r, (void**)&ts);
        stageMs = (double)(ts[1] - ts[0]) * 1000.0 / (double)tsFreq;
        D3D12_RANGE w{ 0, 0 }; tsBuf->Unmap(0, &w);
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
        return true;
    };

    auto bind = [&]() {
        ID3D12DescriptorHeap* hs[] = { eng.heap.Get() };
        cl->SetDescriptorHeaps(1, hs);
        cl->SetComputeRootSignature(eng.rs.Get());
        cl->SetComputeRootDescriptorTable(1, eng.heap->GetGPUDescriptorHandleForHeapStart());
    };

    auto runOnce = [&](double& encMs, double& ditMs, double& decMs, bool saveLat, const std::string& latFile, bool saveOut, const std::string& outFile) -> bool {
        uint32_t mImg = eng.aux.at("mod_img"), mTxt = eng.aux.at("mod_txt"), mSng = eng.aux.at("mod_sng");
        // Stage 1: Encoder
        cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        bind();
        eng.RecordEncoderAndInput(cl.Get(), upRgb.Get(), upDep.Get(), W, H);
        if (!waitStage(encMs)) return false;

        // Optional: dump Full VAE encoder latent (B0 before dit_io? Wait: RecordEncoderAndInput runs dit_io at end!
        // Let's dump B0 ONLY from a dedicated RecordFullVaeEncoder pass below when saveLat is true!)
        if (saveLat) {
            double dummy = 0;
            cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            bind();
            // PrePost RGB -> B0, then RecordFullVaeEncoder -> B0[0..latBytes)
            uint32_t cp[16] = { 0, W, H, eng.Hp, eng.padTop, eng.OFF_RGB_IO, 0, W, H, 0,0,0,0,0,0,0 };
            cl->SetPipelineState(eng.psoPrePost.Get()); eng.SetCB(cl.Get(), cp);
            cl->Dispatch(((W/2)+15)/16, (eng.Hp+15)/16, 1); eng.UavBar(cl.Get());
            eng.RecordFullVaeEncoder(cl.Get());
            eng.TransBuf(cl.Get(), eng.b[0].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cl->CopyBufferRegion(rbLat.Get(), 0, eng.b[0].Get(), 0, latBytes);
            eng.TransBuf(cl.Get(), eng.b[0].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            if (!waitStage(dummy)) return false;
            void* p = nullptr; D3D12_RANGE rr{ 0, latBytes };
            rbLat->Map(0, &rr, &p);
            WriteRawBytes(latFile, p, latBytes);
            D3D12_RANGE rw{ 0, 0 }; rbLat->Unmap(0, &rw);
            // Re-run RecordEncoderAndInput so DiT gets clean state
            cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            bind();
            eng.RecordEncoderAndInput(cl.Get(), upRgb.Get(), upDep.Get(), W, H);
            if (!waitStage(dummy)) return false;
        }

        // Stage 2: DiT (double + single blocks)
        ditMs = 0.0;
        for (int i = 0; i < eng.nDouble; i++) {
            double ms = 0;
            cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            bind();
            eng.RecordDoubleBlock(cl.Get(), i, mImg, mTxt);
            if (!waitStage(ms)) return false;
            ditMs += ms;
        }
        for (int i = 0; i < eng.nSingle; i++) {
            double ms = 0;
            cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            bind();
            eng.RecordSingleBlock(cl.Get(), i, mSng);
            if (!waitStage(ms)) return false;
            ditMs += ms;
        }

        // Stage 3: Decoder + Output
        cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        bind();
        eng.RecordDecoderAndOutput(cl.Get(), rbOut.Get(), false, W, H);
        if (!waitStage(decMs)) return false;

        if (saveOut) {
            void* p = nullptr; D3D12_RANGE rr{ 0, nRgb * 4ull };
            rbOut->Map(0, &rr, &p);
            WriteRawBytes(outFile, p, nRgb * 4ull);
            D3D12_RANGE rw{ 0, 0 }; rbOut->Unmap(0, &rw);
        }
        return true;
    };

    uploadFrame(0);
    for (int i = 0; i < warmup; i++) {
        double e, d, c;
        if (!runOnce(e, d, c, false, "", false, "")) { printf("WARMUP FAIL\n"); return 6; }
    }

    std::vector<double> vEnc, vDit, vDec, vTot;
    for (int i = 0; i < runs; i++) {
        double e, d, c;
        bool save = (i == 0);
        if (!runOnce(e, d, c, save, outPfx + "_lat_f0.f16", save, outPfx + "_out_f0.f32")) { printf("RUN FAIL\n"); return 7; }
        vEnc.push_back(e); vDit.push_back(d); vDec.push_back(c); vTot.push_back(e + d + c);
    }

    for (int fi = 1; fi < nFrames; fi++) {
        uploadFrame(fi);
        double e, d, c;
        if (!runOnce(e, d, c, true, outPfx + "_lat_f" + std::to_string(fi) + ".f16", true, outPfx + "_out_f" + std::to_string(fi) + ".f32")) {
            printf("FRAME %d FAIL\n", fi); return 8;
        }
    }

    printf("TIMING_MEDIAN Enc=%.2f ms DiT=%.2f ms Dec=%.2f ms Total=%.2f ms (runs=%d)\n",
        Median(vEnc), Median(vDit), Median(vDec), Median(vTot), runs);
    CloseHandle(ev);
    return 0;
}
