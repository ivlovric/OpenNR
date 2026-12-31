// Standalone SM 6.10 INT8 FlashAttention-2 benchmark + correctness checker
// Compares baseline (quant_qkv + flash_attn_bq128_i8) vs v2_32x32 (drop-in) vs v3_directkv (quant_qkv_colv + direct ColMajor K/V).
// Real 540p Klein DiT shape: S=4592, H=24, D=128 (plus S=1024, 2048).
// Usage: attn_bench.exe [csoDir=gemm_attn_bench\cso] [csvOut=gemm_attn_bench\attn_bench.csv] [repeats=10]

#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
    __declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using Microsoft::WRL::ComPtr;

static constexpr double kPeakInt8Tops = 233.0;

static bool ReadFileBin(const std::string& p, std::vector<uint8_t>& out) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    bool ok = fread(out.data(), 1, (size_t)sz, f) == (size_t)sz;
    fclose(f); return ok;
}

static bool MkBuf(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE ht,
                  D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& out) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = fl;
    return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&out)));
}

static uint16_t FloatToHalf(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = ((int32_t)((x >> 23) & 0xFFu)) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static float HalfToFloat(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; f = s | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

int main(int argc, char** argv) {
    std::string csoDir = argc > 1 ? argv[1] : "gemm_attn_bench\\cso";
    std::string csvOut = argc > 2 ? argv[2] : "gemm_attn_bench\\attn_bench.csv";
    int repeats = argc > 3 ? atoi(argv[3]) : 10;

    ComPtr<IDXGIFactory6> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad; fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
    printf("Adapter: %ls\n", desc.Description);

    ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return 2;

    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12Fence> fence; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); uint64_t fv = 0;
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    UINT64 tsFreq = 1; q->GetTimestampFrequency(&tsFreq);
    printf("TimestampFrequency: %llu Hz, repeats=%d\n", (unsigned long long)tsFreq, repeats);

    auto submitWait = [&]() -> bool {
        if (FAILED(cl->Close())) return false;
        ID3D12CommandList* lists[] = { cl.Get() }; q->ExecuteCommandLists(1, lists);
        fv++; q->Signal(fence.Get(), fv);
        if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); }
        ca->Reset(); cl->Reset(ca.Get(), nullptr); return true;
    };

    // Root signature matching diffuser_engine.h
    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 3; rg[0].BaseShaderRegister = 0; rg[0].OffsetInDescriptorsFromTableStart = 0;
    rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].BaseShaderRegister = 0; rg[1].OffsetInDescriptorsFromTableStart = 3;
    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
    ComPtr<ID3DBlob> sig, eb; ComPtr<ID3D12RootSignature> rs;
    D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &eb);
    dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs));

    auto loadPso = [&](const char* fname, ComPtr<ID3D12PipelineState>& out) -> bool {
        std::vector<uint8_t> bl; std::string full = csoDir + "\\" + fname;
        if (!ReadFileBin(full, bl)) { printf("Missing CSO: %s\n", full.c_str()); return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bl.data(), bl.size() };
        HRESULT hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
        if (FAILED(hr)) { printf("PSO FAILED: %s (hr=0x%08X)\n", fname, (unsigned)hr); return false; }
        return true;
    };

    ComPtr<ID3D12PipelineState> psoQ, psoQCol, psoBase, psoV2, psoV3, psoV4;
    if (!loadPso("quant_qkv.cso", psoQ) || !loadPso("quant_qkv_colv.cso", psoQCol) ||
        !loadPso("flash_attn_bq128_i8.cso", psoBase) ||
        !loadPso("flash_attn_bq128_i8_v2_32x32.cso", psoV2) ||
        !loadPso("flash_attn_bq128_i8_v3_directkv.cso", psoV3) || !loadPso("flash_attn_bq64_i8_v4_gsq.cso", psoV4)) return 4;

    const uint32_t kMaxS = 4592, kH = 24;
    const uint64_t kFp16Sz = (uint64_t)kMaxS * kH * 128ull * 2ull; // ~28.2 MB each for Q, K, V, O
    const uint64_t kB0Sz   = 64ull * 1024 * 1024;                 // holds Q/K/V int8 (~44 MB) + scales (~1.5 MB)

    ComPtr<ID3D12Resource> dummy, b0, b1, b2, b3, b4, upQ, upK, upV, rbRef, rbCand;
    MkBuf(dev.Get(), 4096,    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, dummy);
    MkBuf(dev.Get(), kB0Sz,   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b0);
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b1); // O output
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b2); // Q fp16
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b3); // K fp16
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b4); // V fp16

    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_UPLOAD,   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upQ);
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_UPLOAD,   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upK);
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_UPLOAD,   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upV);
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbRef);
    MkBuf(dev.Get(), kFp16Sz, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbCand);

    auto fillFp16 = [](ID3D12Resource* r, uint64_t n, uint32_t seed) {
        uint16_t* p = nullptr; r->Map(0, nullptr, (void**)&p);
        uint32_t x = seed;
        for (uint64_t i = 0; i < n; i++) {
            x = x * 1664525u + 1013904223u;
            float v = ((float)((int32_t)((x >> 16) & 0xFFFFu) - 32768)) / 32768.0f * 1.5f;
            p[i] = FloatToHalf(v);
        }
        r->Unmap(0, nullptr);
    };
    fillFp16(upQ.Get(), kFp16Sz / 2, 0x11111111u);
    fillFp16(upK.Get(), kFp16Sz / 2, 0x22222222u);
    fillFp16(upV.Get(), kFp16Sz / 2, 0x33333333u);

    auto mkTr = [](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        x.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b }; return x;
    };
    cl->CopyBufferRegion(b2.Get(), 0, upQ.Get(), 0, kFp16Sz);
    cl->CopyBufferRegion(b3.Get(), 0, upK.Get(), 0, kFp16Sz);
    cl->CopyBufferRegion(b4.Get(), 0, upV.Get(), 0, kFp16Sz);
    D3D12_RESOURCE_BARRIER tr[3] = {
        mkTr(b2.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        mkTr(b3.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        mkTr(b4.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    };
    cl->ResourceBarrier(3, tr);
    if (!submitWait()) return 8;

    ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE ch = heap->GetCPUDescriptorHandleForHeapStart();
    auto mkSrv = [&](ID3D12Resource* r, uint64_t bytes) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        dev->CreateShaderResourceView(r, &d, ch); ch.ptr += inc;
    };
    auto mkUav = [&](ID3D12Resource* r, uint64_t bytes) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        dev->CreateUnorderedAccessView(r, nullptr, &d, ch); ch.ptr += inc;
    };
    mkSrv(dummy.Get(), 4096); mkSrv(dummy.Get(), 4096); mkSrv(dummy.Get(), 4096);
    mkUav(b0.Get(), kB0Sz); mkUav(b1.Get(), kFp16Sz); mkUav(b2.Get(), kFp16Sz); mkUav(b3.Get(), kFp16Sz); mkUav(b4.Get(), kFp16Sz);

    auto bind = [&]() {
        ID3D12DescriptorHeap* hs[] = { heap.Get() };
        cl->SetDescriptorHeaps(1, hs);
        cl->SetComputeRootSignature(rs.Get());
        cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
    };
    auto uavBar = [&]() { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cl->ResourceBarrier(1, &b); };

    const UINT kMaxQ = (UINT)(repeats * 4 + 16);
    ComPtr<ID3D12QueryHeap> qh;
    D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kMaxQ, 0 };
    dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf;
    MkBuf(dev.Get(), (uint64_t)kMaxQ * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);

    struct AttnVar { const char* name; ID3D12PipelineState* qPso; bool qCol; ID3D12PipelineState* aPso; uint32_t bq; };
    AttnVar vars[] = {
        { "base_bq128_i8", psoQ.Get(),    false, psoBase.Get(), 128 },
        { "v2_32x32",      psoQ.Get(),    false, psoV2.Get(),   128 },
        { "v3_directkv",   psoQCol.Get(), true,  psoV3.Get(),   128 }, { "v4_bq64_gsq", psoQCol.Get(), true, psoV4.Get(), 64 },
    };

    const uint32_t seqLens[] = { 1024, 2048, 4592 };
    FILE* fp = nullptr; fopen_s(&fp, csvOut.c_str(), "w");
    if (fp) fprintf(fp, "S,H,D,variant,quant_ms,attn_avg_ms,attn_min_ms,total_ms,attn_tops,pct_233,max_abs_diff\n");

    printf("\n=== FLASH ATTENTION-2 INT8 BENCHMARK (H=%u, D=128, repeats=%d) ===\n", kH, repeats);
    printf("%-6s %-15s %8s %9s %9s %9s %8s %7s %10s\n", "S", "variant", "quant_ms", "attn_avg", "attn_min", "total_ms", "TOPS", "%233", "maxAbsDiff");

    for (uint32_t S : seqLens) {
        uint32_t sPad = ((S + 31u) / 32u) * 32u;
        uint32_t qkvSz = ((sPad * kH * 128u) + 255u) & ~255u;
        uint32_t scSz  = ((S * kH * 4u) + 255u) & ~255u;
        uint32_t qOff = 0u, kOff = qkvSz, vOff = 2u * qkvSz;
        uint32_t qScOff = 3u * qkvSz, kScOff = qScOff + scSz, vScOff = kScOff + scSz;
        uint64_t oBytes = (uint64_t)S * kH * 128ull * 2ull;
        double ops = 4.0 * (double)kH * (double)S * (double)S * 128.0;

        auto runOne = [&](const AttnVar& v, ID3D12Resource* rbOut, double& qMsOut, double& aAvgOut, double& aMinOut) -> bool {
            uint32_t cq[16] = { S, kH, qOff, kOff, vOff, qScOff, kScOff, vScOff };
            uint32_t ca[16] = { S, kH, qOff, kOff, vOff, 1u, 0u, qScOff, kScOff, vScOff };
            // Warmup (2 runs)
            bind();
            for (int w = 0; w < 2; w++) {
                cl->SetPipelineState(v.qPso); cl->SetComputeRoot32BitConstants(0, 16, cq, 0);
                if (v.qCol) cl->Dispatch((S + 31u) / 32u, kH, 3u); else cl->Dispatch(S, kH, 3u);
                uavBar();
                cl->SetPipelineState(v.aPso); cl->SetComputeRoot32BitConstants(0, 16, ca, 0);
                cl->Dispatch((S + v.bq - 1u) / v.bq, kH, 1u);
                uavBar();
            }
            if (!submitWait()) return false;

            // Timed
            bind();
            for (int r = 0; r < repeats; r++) {
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 4 + 0));
                cl->SetPipelineState(v.qPso); cl->SetComputeRoot32BitConstants(0, 16, cq, 0);
                if (v.qCol) cl->Dispatch((S + 31u) / 32u, kH, 3u); else cl->Dispatch(S, kH, 3u);
                uavBar();
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 4 + 1));
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 4 + 2));
                cl->SetPipelineState(v.aPso); cl->SetComputeRoot32BitConstants(0, 16, ca, 0);
                cl->Dispatch((S + v.bq - 1u) / v.bq, kH, 1u);
                uavBar();
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 4 + 3));
            }
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)(repeats * 4), tsBuf.Get(), 0);
            D3D12_RESOURCE_BARRIER s1 = mkTr(b1.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cl->ResourceBarrier(1, &s1);
            cl->CopyBufferRegion(rbOut, 0, b1.Get(), 0, oBytes);
            D3D12_RESOURCE_BARRIER s2 = mkTr(b1.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cl->ResourceBarrier(1, &s2);
            if (!submitWait()) return false;

            const UINT64* ts = nullptr; tsBuf->Map(0, nullptr, (void**)&ts);
            double qSum = 0.0, aSum = 0.0, aMin = 1e30;
            for (int r = 0; r < repeats; r++) {
                double qm = (double)(ts[r * 4 + 1] - ts[r * 4 + 0]) * 1000.0 / (double)tsFreq;
                double am = (double)(ts[r * 4 + 3] - ts[r * 4 + 2]) * 1000.0 / (double)tsFreq;
                qSum += qm; aSum += am; if (am < aMin) aMin = am;
            }
            tsBuf->Unmap(0, nullptr);
            qMsOut = qSum / repeats; aAvgOut = aSum / repeats; aMinOut = aMin;
            return true;
        };

        double qBase = 0, aBase = 0, aMinBase = 0;
        if (!runOne(vars[0], rbRef.Get(), qBase, aBase, aMinBase)) return 10;
        double topsBase = ops / (aBase * 1e-3) / 1e12;
        printf("%-6u %-15s %8.4f %9.4f %9.4f %9.4f %8.2f %6.1f%% %10.6f\n",
               S, vars[0].name, qBase, aBase, aMinBase, qBase + aBase, topsBase, 100.0 * topsBase / kPeakInt8Tops, 0.0);
        if (fp) fprintf(fp, "%u,%u,128,%s,%.5f,%.5f,%.5f,%.5f,%.3f,%.2f,0.000000\n",
                        S, kH, vars[0].name, qBase, aBase, aMinBase, qBase + aBase, topsBase, 100.0 * topsBase / kPeakInt8Tops);

        const uint16_t* pRef = nullptr; rbRef->Map(0, nullptr, (void**)&pRef);
        for (int vi = 1; vi < 4; vi++) {
            double qm = 0, aa = 0, am = 0;
            if (!runOne(vars[vi], rbCand.Get(), qm, aa, am)) return 11;
            const uint16_t* pC = nullptr; rbCand->Map(0, nullptr, (void**)&pC);
            uint64_t nE = oBytes / 2; float maxAbs = 0.0f;
            for (uint64_t i = 0; i < nE; i++) {
                if (pRef[i] != pC[i]) {
                    float d = fabsf(HalfToFloat(pRef[i]) - HalfToFloat(pC[i]));
                    if (d > maxAbs) maxAbs = d;
                }
            }
            rbCand->Unmap(0, nullptr);
            double tops = ops / (aa * 1e-3) / 1e12;
            printf("%-6u %-15s %8.4f %9.4f %9.4f %9.4f %8.2f %6.1f%% %10.6f\n",
                   S, vars[vi].name, qm, aa, am, qm + aa, tops, 100.0 * tops / kPeakInt8Tops, maxAbs);
            if (fp) fprintf(fp, "%u,%u,128,%s,%.5f,%.5f,%.5f,%.5f,%.3f,%.2f,%.6f\n",
                            S, kH, vars[vi].name, qm, aa, am, qm + aa, tops, 100.0 * tops / kPeakInt8Tops, maxAbs);
        }
        rbRef->Unmap(0, nullptr);
    }
    if (fp) fclose(fp);
    printf("\nATTN_BENCH_OK (csv: %s)\n", csvOut.c_str());
    return 0;
}
