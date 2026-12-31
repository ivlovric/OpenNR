// Standalone W8A8 SM 6.10 LinAlg Matrix GEMM microbenchmark + correctness checker (Iteration 3)
// Supports both RowMajor ([N/128][K][128], wBuf=0) and ColMajor ([N/128][K/32][128][32], wBuf=1) weight layouts,
// verifying repack_w_colmaj + all variants against final with exact 0-bit-diff FP16 comparison.
// Usage: gemm_bench.exe [csoDir=gemm_attn_bench\cso] [csvOut=gemm_attn_bench\gemm_bench_iter3.csv] [repeats=20]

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
    FILE* f = nullptr;
    if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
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

struct Variant {
    const char* name;
    const char* csoFile;
    uint32_t tileM;
    uint32_t tileN;
    uint32_t wBuf; // 0 = RowMajor [N/128][K][128], 1 = ColMajor [N/128][K/32][128][32]
    ComPtr<ID3D12PipelineState> pso;
};

struct Shape { const char* name; uint32_t M, N, K; };

int main(int argc, char** argv) {
    std::string csoDir = argc > 1 ? argv[1] : "gemm_attn_bench\\cso";
    std::string csvOut = argc > 2 ? argv[2] : "gemm_attn_bench\\gemm_bench_iter3.csv";
    int repeats = argc > 3 ? atoi(argv[3]) : 20;

    ComPtr<IDXGIFactory6> fac;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) return 1;
    ComPtr<IDXGIAdapter1> ad;
    fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
    printf("Adapter: %ls (Vendor 0x%04X)\n", desc.Description, desc.VendorId);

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
        ID3D12CommandList* lists[] = { cl.Get() };
        q->ExecuteCommandLists(1, lists);
        fv++;
        if (FAILED(q->Signal(fence.Get(), fv))) return false;
        if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); }
        ca->Reset(); cl->Reset(ca.Get(), nullptr); return true;
    };

    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 3; rg[0].BaseShaderRegister = 0; rg[0].OffsetInDescriptorsFromTableStart = 0;
    rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].BaseShaderRegister = 0; rg[1].OffsetInDescriptorsFromTableStart = 3;
    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
    ComPtr<ID3DBlob> sig, eb; ComPtr<ID3D12RootSignature> rs;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &eb)) ||
        FAILED(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)))) return 3;

    auto loadPso = [&](const char* fname, ComPtr<ID3D12PipelineState>& out) -> bool {
        std::vector<uint8_t> bl; std::string full = csoDir + "\\" + fname;
        if (!ReadFileBin(full, bl)) { printf("Missing CSO: %s\n", full.c_str()); return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bl.data(), bl.size() };
        HRESULT hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
        if (FAILED(hr)) { printf("PSO FAILED: %s (hr=0x%08X)\n", fname, (unsigned)hr); return false; }
        return true;
    };

    ComPtr<ID3D12PipelineState> psoRepackRow, psoRepackCol;
    if (!loadPso("repack_w.cso", psoRepackRow) || !loadPso("repack_w_colmaj.cso", psoRepackCol)) return 4;

    std::vector<Variant> variants = {
        { "final",              "linear_w8a8_final.cso",                  128, 128, 0, nullptr },
        { "v2s_64x16_sb",       "linear_w8a8_v2s_64x16_sb.cso",           128, 128, 0, nullptr },
        { "v3_64x16_colmaj",    "linear_w8a8_v3_64x16_colmaj.cso",        128, 128, 1, nullptr },
        { "v3_64x16_directb",   "linear_w8a8_v3_64x16_colmaj_directb.cso",128, 128, 1, nullptr },
        { "v3_128x16_sb",       "linear_w8a8_v3_128x16_sb.cso",           128, 128, 0, nullptr },
        { "v3_128x16_colmaj",   "linear_w8a8_v3_128x16_colmaj.cso",       128, 128, 1, nullptr },
    };
    for (auto& v : variants) {
        if (!loadPso(v.csoFile, v.pso)) return 5;
        printf("Loaded PSO: %-18s (tile %ux%u, wBuf=%u)\n", v.name, v.tileM, v.tileN, v.wBuf);
    }

    const uint64_t kSzA  = 68ull * 1024 * 1024;
    const uint64_t kSzW  = 88ull * 1024 * 1024;
    const uint64_t kSzC  = 160ull * 1024 * 1024;
    const uint64_t kSzWA = 256ull * 1024;
    const uint64_t kSzS  = 64ull * 1024;
    const uint32_t kGateOff = 128u * 1024u;
    const uint64_t kCheckCBytes = 4080ull * 9216ull * 2ull;

    ComPtr<ID3D12Resource> w0, w1, wa, b0, b1, b2, b3, b4;
    ComPtr<ID3D12Resource> upA, upW, upWA, upS, upInitC, rbRef, rbCand;
    if (!MkBuf(dev.Get(), kSzW,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, w0) ||
        !MkBuf(dev.Get(), kSzW,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, w1) ||
        !MkBuf(dev.Get(), kSzWA, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, wa) ||
        !MkBuf(dev.Get(), kSzW,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b0) ||
        !MkBuf(dev.Get(), kSzC,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b1) ||
        !MkBuf(dev.Get(), kSzC,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b2) ||
        !MkBuf(dev.Get(), kSzS,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, b3) ||
        !MkBuf(dev.Get(), 4096,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b4)) {
        printf("Default alloc failed\n"); return 6;
    }

    if (!MkBuf(dev.Get(), kSzA, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upA) ||
        !MkBuf(dev.Get(), kSzW, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upW) ||
        !MkBuf(dev.Get(), kSzWA, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upWA) ||
        !MkBuf(dev.Get(), kSzS, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upS) ||
        !MkBuf(dev.Get(), kCheckCBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upInitC) ||
        !MkBuf(dev.Get(), kCheckCBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbRef) ||
        !MkBuf(dev.Get(), kCheckCBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbCand)) {
        printf("Staging alloc failed\n"); return 7;
    }

    auto fillI8 = [](ID3D12Resource* r, uint64_t n, uint32_t seed) {
        int8_t* p = nullptr; r->Map(0, nullptr, (void**)&p);
        uint32_t x = seed;
        for (uint64_t i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; p[i] = (int8_t)((int32_t)((x >> 24) & 0x7Fu) - 64); }
        r->Unmap(0, nullptr);
    };
    fillI8(upA.Get(), kSzA, 0x12345678u);
    fillI8(upW.Get(), kSzW, 0x9ABCDEF0u);
    {
        float* p = nullptr; upWA->Map(0, nullptr, (void**)&p);
        for (uint32_t i = 0; i < 32768u; i++) p[i] = 0.002f + 0.0005f * (float)(i % 17);
        for (uint32_t i = 0; i < 32768u; i++) p[32768u + i] = 0.5f + 0.03f * (float)(i % 11);
        upWA->Unmap(0, nullptr);
    }
    {
        float* p = nullptr; upS->Map(0, nullptr, (void**)&p);
        for (uint32_t i = 0; i < 16384u; i++) p[i] = 0.003f + 0.0004f * (float)(i % 13);
        upS->Unmap(0, nullptr);
    }
    {
        uint16_t* p = nullptr; upInitC->Map(0, nullptr, (void**)&p);
        for (uint64_t i = 0; i < kCheckCBytes / 2; i++) p[i] = (uint16_t)(0x3800u + (i % 256u));
        upInitC->Unmap(0, nullptr);
    }

    auto mkTr = [](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        x.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b }; return x;
    };

    cl->CopyBufferRegion(b0.Get(), 0, upA.Get(), 0, kSzA);
    cl->CopyBufferRegion(w0.Get(), 0, upW.Get(), 0, kSzW);
    cl->CopyBufferRegion(w1.Get(), 0, upW.Get(), 0, kSzW);
    cl->CopyBufferRegion(wa.Get(), 0, upWA.Get(), 0, kSzWA);
    cl->CopyBufferRegion(b3.Get(), 0, upS.Get(), 0, kSzS);
    cl->CopyBufferRegion(b1.Get(), 0, upInitC.Get(), 0, kCheckCBytes);
    cl->CopyBufferRegion(b2.Get(), 0, upInitC.Get(), 0, kCheckCBytes);
    D3D12_RESOURCE_BARRIER tr[7] = {
        mkTr(w0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        mkTr(w1.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        mkTr(wa.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        mkTr(b0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        mkTr(b1.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        mkTr(b2.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        mkTr(b3.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    };
    cl->ResourceBarrier(7, tr);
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
    mkSrv(w0.Get(), kSzW); mkSrv(w1.Get(), kSzW); mkSrv(wa.Get(), kSzWA);
    mkUav(b0.Get(), kSzW); mkUav(b1.Get(), kSzC); mkUav(b2.Get(), kSzC); mkUav(b3.Get(), kSzS); mkUav(b4.Get(), 4096);

    auto bind = [&]() {
        ID3D12DescriptorHeap* hs[] = { heap.Get() };
        cl->SetDescriptorHeaps(1, hs);
        cl->SetComputeRootSignature(rs.Get());
        cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
    };
    auto uavBar = [&]() { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cl->ResourceBarrier(1, &b); };

    // Helper: repack raw [N][K] from upW -> w0 (RowMajor [N/128][K][128]) AND w1 (ColMajor [N/128][K/32][128][32])
    auto prepareRepacked = [&](uint32_t N, uint32_t K) -> bool {
        uint64_t bytes = (uint64_t)((N + 127u) / 128u) * 128ull * K;
        // 1) Copy raw [N][K] into w0
        D3D12_RESOURCE_BARRIER t0 = mkTr(w0.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        cl->ResourceBarrier(1, &t0);
        cl->CopyBufferRegion(w0.Get(), 0, upW.Get(), 0, (uint64_t)N * K);
        D3D12_RESOURCE_BARRIER t1 = mkTr(w0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cl->ResourceBarrier(1, &t1);
        // 2) Repack ColMajor: w0 (raw) -> b0 -> copy to w1
        bind();
        uint32_t cb[16] = { N, K, 0u, 0u };
        cl->SetPipelineState(psoRepackCol.Get());
        cl->SetComputeRoot32BitConstants(0, 16, cb, 0);
        cl->Dispatch(K / 32u, (N + 127u) / 128u, 1u);
        uavBar();
        D3D12_RESOURCE_BARRIER c1[2] = {
            mkTr(b0.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            mkTr(w1.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)
        };
        cl->ResourceBarrier(2, c1);
        cl->CopyBufferRegion(w1.Get(), 0, b0.Get(), 0, bytes);
        D3D12_RESOURCE_BARRIER c2[2] = {
            mkTr(b0.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            mkTr(w1.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
        };
        cl->ResourceBarrier(2, c2);
        // 3) Repack RowMajor: w0 (raw) -> b0 -> copy to w0
        bind();
        cl->SetPipelineState(psoRepackRow.Get());
        cl->SetComputeRoot32BitConstants(0, 16, cb, 0);
        cl->Dispatch((K + 7u) / 8u, (N + 127u) / 128u, 1u);
        uavBar();
        D3D12_RESOURCE_BARRIER c3[2] = {
            mkTr(b0.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            mkTr(w0.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)
        };
        cl->ResourceBarrier(2, c3);
        cl->CopyBufferRegion(w0.Get(), 0, b0.Get(), 0, bytes);
        D3D12_RESOURCE_BARRIER c4[2] = {
            mkTr(b0.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            mkTr(w0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
        };
        cl->ResourceBarrier(2, c4);
        // 4) Restore A into b0
        cl->CopyBufferRegion(b0.Get(), 0, upA.Get(), 0, kSzA);
        D3D12_RESOURCE_BARRIER c5 = mkTr(b0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cl->ResourceBarrier(1, &c5);
        return submitWait();
    };

    auto dispatchVar = [&](const Variant& v, uint32_t M, uint32_t N, uint32_t K, uint32_t dstBuf, uint32_t mode) {
        uint32_t cb[16] = { M, N, K, 0u, dstBuf, v.wBuf, 0u, 0u, 0u, 0u, mode, kGateOff, K, N, 0u, 0u };
        cl->SetPipelineState(v.pso.Get());
        cl->SetComputeRoot32BitConstants(0, 16, cb, 0);
        cl->Dispatch((N + v.tileN - 1u) / v.tileN, (M + v.tileM - 1u) / v.tileM, 1u);
    };

    // ---- 1. Correctness check (repacking real [N][K] -> both RowMajor W0 and ColMajor W1!) ----
    printf("\n=== CORRECTNESS CHECK vs final (end-to-end with repack_w + repack_w_colmaj) ===\n");
    struct CheckCase { const char* label; uint32_t M, N, K, mode; };
    const CheckCase checks[] = {
        { "sq1024_m0",  1024, 1024, 1024, 0 },
        { "dit1008_m0", 1008, 3072, 3072, 0 },
        { "dit4080_m0", 4080, 9216, 3072, 0 },
        { "dit1008_m1", 1008, 3072, 3072, 1 },
    };
    bool allOk = true;
    for (const auto& ck : checks) {
        if (!prepareRepacked(ck.N, ck.K)) { printf("prepareRepacked failed\n"); return 9; }
        uint64_t bytes = (uint64_t)ck.M * ck.N * 2ull;
        if (ck.mode == 1) {
            D3D12_RESOURCE_BARRIER t1 = mkTr(b1.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->ResourceBarrier(1, &t1);
            cl->CopyBufferRegion(b1.Get(), 0, upInitC.Get(), 0, bytes);
            D3D12_RESOURCE_BARRIER t2 = mkTr(b1.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cl->ResourceBarrier(1, &t2);
        }
        bind();
        dispatchVar(variants[0], ck.M, ck.N, ck.K, 1u, ck.mode);
        uavBar();
        D3D12_RESOURCE_BARRIER s1 = mkTr(b1.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cl->ResourceBarrier(1, &s1);
        cl->CopyBufferRegion(rbRef.Get(), 0, b1.Get(), 0, bytes);
        D3D12_RESOURCE_BARRIER s2 = mkTr(b1.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cl->ResourceBarrier(1, &s2);
        if (!submitWait()) return 9;

        const uint16_t* pRef = nullptr; rbRef->Map(0, nullptr, (void**)&pRef);
        for (size_t vi = 1; vi < variants.size(); vi++) {
            if (ck.mode == 1) {
                D3D12_RESOURCE_BARRIER t1 = mkTr(b2.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                cl->ResourceBarrier(1, &t1);
                cl->CopyBufferRegion(b2.Get(), 0, upInitC.Get(), 0, bytes);
                D3D12_RESOURCE_BARRIER t2 = mkTr(b2.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cl->ResourceBarrier(1, &t2);
            }
            bind();
            dispatchVar(variants[vi], ck.M, ck.N, ck.K, 2u, ck.mode);
            uavBar();
            D3D12_RESOURCE_BARRIER r1 = mkTr(b2.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cl->ResourceBarrier(1, &r1);
            cl->CopyBufferRegion(rbCand.Get(), 0, b2.Get(), 0, bytes);
            D3D12_RESOURCE_BARRIER r2 = mkTr(b2.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cl->ResourceBarrier(1, &r2);
            if (!submitWait()) return 10;

            const uint16_t* pCand = nullptr; rbCand->Map(0, nullptr, (void**)&pCand);
            uint64_t nElem = (uint64_t)ck.M * ck.N, bitDiffs = 0; float maxAbs = 0.0f;
            for (uint64_t i = 0; i < nElem; i++) {
                if (pRef[i] != pCand[i]) {
                    bitDiffs++;
                    float d = fabsf(HalfToFloat(pRef[i]) - HalfToFloat(pCand[i]));
                    if (d > maxAbs) maxAbs = d;
                }
            }
            rbCand->Unmap(0, nullptr);
            bool ok = (maxAbs <= 1e-3f);
            if (!ok) allOk = false;
            printf("  %-11s %-18s: bitDiffs=%llu/%llu maxAbs=%.6f [%s]\n",
                   ck.label, variants[vi].name, (unsigned long long)bitDiffs, (unsigned long long)nElem,
                   maxAbs, ok ? "PASS" : "FAIL");
        }
        rbRef->Unmap(0, nullptr);
    }

    // ---- 2. Performance benchmark ----
    const UINT kMaxQ = (UINT)(repeats * 2 + 16);
    ComPtr<ID3D12QueryHeap> qh;
    D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kMaxQ, 0 };
    dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf;
    MkBuf(dev.Get(), (uint64_t)kMaxQ * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);

    const Shape shapes[] = {
        { "sq_1024",       1024,  1024,  1024 },
        { "sq_2048",       2048,  2048,  2048 },
        { "sq_3072",       3072,  3072,  3072 },
        { "sq_4096",       4096,  4096,  4096 },
        { "sq_8192",       8192,  8192,  8192 },
        { "qkv_mlp_1792",  1792, 27648,  3072 },
        { "qkv_mlp_1008",  1008, 27648,  3072 },
        { "to_out",        4592,  3072, 12288 },
        { "ff_in",         4080, 18432,  3072 },
        { "ff_out",        4080,  3072,  9216 },
        { "qkv_img",       4080,  9216,  3072 },
        { "out_img",       4080,  3072,  3072 },
        { "ffc_in",         512, 18432,  3072 },
        { "ffc_out",        512,  3072,  9216 },
        { "qkv_txt",        512,  9216,  3072 },
        { "out_txt",        512,  3072,  3072 },
    };

    FILE* fp = nullptr; fopen_s(&fp, csvOut.c_str(), "w");
    if (fp) fprintf(fp, "shape,M,N,K,variant,avg_ms,min_ms,avg_tops,min_tops,pct_233\n");

    printf("\n=== PERFORMANCE BENCHMARK (repeats=%d, peak=%.0f INT8 TOPS) ===\n", repeats, kPeakInt8Tops);
    printf("%-13s %-18s %9s %9s %8s %8s %7s\n", "shape", "variant", "avg_ms", "min_ms", "avgTOPS", "minTOPS", "%peak");
    for (const auto& sh : shapes) {
        double ops = 2.0 * (double)sh.M * (double)sh.N * (double)sh.K;
        for (const auto& v : variants) {
            bind();
            for (int w = 0; w < 3; w++) { dispatchVar(v, sh.M, sh.N, sh.K, 1u, 0u); uavBar(); }
            if (!submitWait()) return 11;

            bind();
            for (int r = 0; r < repeats; r++) {
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 2));
                dispatchVar(v, sh.M, sh.N, sh.K, 1u, 0u);
                uavBar();
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 2 + 1));
            }
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)(repeats * 2), tsBuf.Get(), 0);
            if (!submitWait()) return 12;

            const UINT64* ts = nullptr; tsBuf->Map(0, nullptr, (void**)&ts);
            double sumMs = 0.0, minMs = 1e30;
            for (int r = 0; r < repeats; r++) {
                double ms = (double)(ts[r * 2 + 1] - ts[r * 2]) * 1000.0 / (double)tsFreq;
                sumMs += ms; if (ms < minMs) minMs = ms;
            }
            tsBuf->Unmap(0, nullptr);
            double avgMs = sumMs / repeats;
            double avgTops = ops / (avgMs * 1e-3) / 1e12;
            double minTops = ops / (minMs * 1e-3) / 1e12;
            double pct = 100.0 * avgTops / kPeakInt8Tops;
            printf("%-13s %-18s %9.4f %9.4f %8.2f %8.2f %6.1f%%\n",
                   sh.name, v.name, avgMs, minMs, avgTops, minTops, pct);
            if (fp) fprintf(fp, "%s,%u,%u,%u,%s,%.5f,%.5f,%.3f,%.3f,%.2f\n",
                            sh.name, sh.M, sh.N, sh.K, v.name, avgMs, minMs, avgTops, minTops, pct);
        }
    }
    if (fp) fclose(fp);
    printf("\nGEMM_BENCH_OK (csv: %s)\n", csvOut.c_str());
    return allOk ? 0 : 20;
}
