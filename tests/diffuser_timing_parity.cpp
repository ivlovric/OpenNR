// Standalone DX12 verifier for 1-Step FLUX.2-Klein 5D+20S (taef2_dec_fixed + SM 6.10 conv2d + .kstyle)
#include "diffuser_engine.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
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
static bool WriteRaw(const std::string& p, const std::vector<float>& data) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "wb") || !f) return false;
    bool ok = fwrite(data.data(), 4, data.size(), f) == data.size(); fclose(f); return ok;
}

int main() {
    std::string pkgDir = getenv("OPENNR_DIFF_PKG") ? getenv("OPENNR_DIFF_PKG") : "models\\linalg\\klein_5d20s_1step\\";
    printf("pkg %s\n", pkgDir.c_str());
    ComPtr<IDXGIFactory6> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad;
    fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
    printf("Adapter: %ls\n", desc.Description);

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
    auto tL0 = std::chrono::steady_clock::now();
    if (!eng.Load(dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev, pkgDir, true, err)) {
        printf("LOAD FAILED: %s\n", err.c_str()); return 3;
    }
    double loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tL0).count();
    printf("Loaded 5D+20S in %.0f ms (sm610=%d w8a8=%d fullVae=%d convSm610=%d arch=%dD+%dS styles=%zu VRAM=%.1f MB)\n",
        loadMs, (int)eng.useSm610, (int)eng.useW8A8, (int)eng.useFullVaeEnc, eng.psoConvSm610 ? 1 : 0,
        eng.nDouble, eng.nSingle, eng.styleNames.size(), eng.TotalVramBytes() / 1048576.0);
    for (size_t i = 0; i < eng.styleNames.size(); i++) printf("  style[%zu]: %s\n", i, eng.styleNames[i].c_str());

    auto runCase = [&](const char* label, int resMode, uint32_t W, uint32_t H, const std::string& inPfx, const std::string& outPath, bool forceCs62, bool doWarmup) -> bool {
        eng.forceCs62Conv = forceCs62;
        if (!eng.SetResolution(resMode, dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev)) {
            printf("SetResolution(%d) failed\n", resMode); return false;
        }
        const size_t nRgb = 3ull * H * W, nDep = (size_t)H * W;
        std::vector<float> rgb, dep;
        if (!ReadRaw(inPfx + "_X.f32", rgb, nRgb) || !ReadRaw(inPfx + "_D.f32", dep, nDep)) {
            printf("ReadRaw failed for %s\n", inPfx.c_str()); return false;
        }
        ComPtr<ID3D12Resource> upRgb, upDep, rbOut;
        DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upRgb);
        DiffuserEngine::MkBuf(dev.Get(), nDep * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upDep);
        DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbOut);
        {
            void* p = nullptr; upRgb->Map(0, nullptr, &p); memcpy(p, rgb.data(), nRgb * 4ull); upRgb->Unmap(0, nullptr);
            upDep->Map(0, nullptr, &p); memcpy(p, dep.data(), nDep * 4ull); upDep->Unmap(0, nullptr);
        }

        auto execTimed = [&](double& encMs, double& ditMs, double& decMs, double& totMs, bool save) -> bool {
            uint32_t mImg = eng.aux.at("mod_img"), mTxt = eng.aux.at("mod_txt"), mSng = eng.aux.at("mod_sng");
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
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            };
            // Stage 1: Full VAE Enc + DepthAdapter + Input
            bind(); eng.RecordEncoderAndInput(cl.Get(), upRgb.Get(), upDep.Get(), W, H);
            if (!waitStage(encMs)) return false;
            // Stage 2: DiT 5D+20S (in 4 chunks to avoid TDR)
            ditMs = 0.0;
            double sMs = 0.0;
            bind(); for (int i = 0; i < eng.nDouble; i++) eng.RecordDoubleBlock(cl.Get(), i, mImg, mTxt);
            if (!waitStage(sMs)) return false; ditMs += sMs;
            bind(); for (int i = 0; i < eng.nSingle / 2; i++) eng.RecordSingleBlock(cl.Get(), i, mSng);
            if (!waitStage(sMs)) return false; ditMs += sMs;
            bind(); for (int i = eng.nSingle / 2; i < eng.nSingle; i++) eng.RecordSingleBlock(cl.Get(), i, mSng);
            if (!waitStage(sMs)) return false; ditMs += sMs;
            // Stage 3: TAEF2 Dec + Post + Readback
            bind(); eng.RecordDecoderAndOutput(cl.Get(), nullptr, false, W, H);
            if (save) {
                eng.TransBuf(cl.Get(), eng.b[4].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cl->CopyBufferRegion(rbOut.Get(), 0, eng.b[4].Get(), eng.OFF_OUT_IO, nRgb * 4ull);
                eng.TransBuf(cl.Get(), eng.b[4].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            if (!waitStage(decMs)) return false;
            totMs = encMs + ditMs + decMs;
            return true;
        };

        double eMs=0, dMs=0, oMs=0, tMs=0;
        if (doWarmup) {
            if (!execTimed(eMs, dMs, oMs, tMs, false)) { printf("[%s] warmup failed\n", label); return false; }
        }
        if (!execTimed(eMs, dMs, oMs, tMs, !outPath.empty())) { printf("[%s] run failed\n", label); return false; }
        printf("TIMING %-22s (%ux%u, conv=%s, VRAM=%.1f MB): FullVAE_Enc=%.1f ms | DiT_5D20S=%.1f ms | TAEF2_Dec=%.1f ms | TOTAL=%.1f ms\n",
            label, W, H, forceCs62 ? "cs62" : "sm610", eng.TotalVramBytes() / 1048576.0, eMs, dMs, oMs, tMs);

        if (!outPath.empty()) {
            std::vector<float> out(nRgb);
            void* p = nullptr; D3D12_RANGE r{ 0, nRgb * 4ull };
            rbOut->Map(0, &r, &p); memcpy(out.data(), p, nRgb * 4ull); D3D12_RANGE w{ 0, 0 }; rbOut->Unmap(0, &w);
            WriteRaw(outPath, out);
        }
        return true;
    };

    const char* tag = getenv("OPENNR_DIFF_TAG") ? getenv("OPENNR_DIFF_TAG") : "m";
    std::string o540 = std::string("game_path_") + tag + "_540_rgb.f32";
    std::string o576 = std::string("game_path_") + tag + "_576_rgb.f32";
    if (!runCase("540p_sm610", 2, 960, 540, "ref_540p", o540, false, true)) return 10;
    if (!runCase("576p_sm610", 3, 1024, 576, "ref_576p", o576, false, true)) return 12;
    {
        ComPtr<IDXGIAdapter3> ad3; DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
        if (SUCCEEDED(ad.As(&ad3)) && SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi)))
            printf("DXGI_LOCAL_USAGE %.1f MB (engine weights+scratch %.1f MB)\n", vi.CurrentUsage / 1048576.0, eng.TotalVramBytes() / 1048576.0);
    }
    // Hot-swap .kstyle to cinematic_noir
    int noirIdx = -1;
    for (size_t i = 0; i < eng.styleNames.size(); i++) if (eng.styleNames[i] == "cinematic_noir") noirIdx = (int)i;
    if (noirIdx >= 0) {
        auto ts0 = std::chrono::steady_clock::now();
        bool ok = eng.SetStyle(noirIdx, dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev);
        double swMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        printf("KSTYLE_SWAP cinematic_noir (idx=%d): ok=%d in %.2f ms\n", noirIdx, (int)ok, swMs);
        if (!runCase("576p_noir_sm610", 3, 1024, 576, "ref_576p_noir", "dx12_576p_noir.f32", false, false)) return 13;
    }
    printf("VERIFY_OK\n");
    return 0;
}
