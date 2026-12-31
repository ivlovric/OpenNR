// Standalone conv microbench for the FullVAE encoder conv shapes at 960x540 (profiler diffuser_profile).
// Compares conv2d_sm610 (baseline) with FP16 variants (direct-B same tile, 64x16 direct-B) bit-exactly,
// and the INT8 W8A8 64x16 kernel by PSNR / max abs diff vs the FP16 baseline.
// The bench also writes its inputs (in/skip/int8 input) and all four outputs per shape to dumpDir,
// so tools/check_conv_bench_ref.py can compare every variant against an FP32 CPU reference.
// Buffers are 512 MB: the largest shape (d0, 544x960x128) needs 2*133.7 MB + 66.8 MB of uploads
// (input + skip + INT8 input); the old 160 MB upload buffer overflowed there.
// D3D12SDKPath is relative to the exe directory, so D3D12\D3D12Core.dll (Agility 1.621) must sit next to the exe
// (build_conv_bench.bat copies it); the bench can then be started from any working directory.
// Usage: conv_bench.exe [csoDir=conv_bench\cso] [repeats=10] [dumpDir] (optional; when given, inputs/outputs are written there, ~2 GB)
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
    __declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
using Microsoft::WRL::ComPtr;

static bool ReadFileBin(const std::string& p, std::vector<uint8_t>& out) {
    FILE* f = nullptr;
    if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    bool ok = fread(out.data(), 1, (size_t)sz, f) == (size_t)sz;
    fclose(f); return ok;
}
static bool MkBuf(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& out) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = fl;
    return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&out)));
}
static uint16_t F2H(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u; int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15; uint32_t m = x & 0x7FFFFF;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFF);
    uint32_t h = s | ((uint32_t)e << 10) | (m >> 13);
    if ((m & 0x1000) && ((m & 0xFFF) || (h & 1))) h++;
    return (uint16_t)h;
}
static float H2F(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (!m) f = s; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = s | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float o; memcpy(&o, &f, 4); return o;
}
static uint32_t rng = 12345;
static float frand() { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) & 0xFFFFFF) / 8388608.0f - 1.0f; }

struct Shape { const char* name; uint32_t op, Cin, Cout, Hin, Win, stride, flags; int count; };

int main(int argc, char** argv) {
    std::string csoDir = argc > 1 ? argv[1] : "conv_bench\\cso";
    int repeats = argc > 2 ? atoi(argv[2]) : 10;
    std::string dumpDir = argc > 3 ? argv[3] : ""; // empty = no dumps
    int dumpOnly = argc > 4 ? atoi(argv[4]) : -1;
    if (!dumpDir.empty()) CreateDirectoryA(dumpDir.c_str(), nullptr);
    auto dumpBin = [&](const std::string& fn, const void* data, size_t bytes, int shapeIdx) {
        if (dumpDir.empty() || (dumpOnly >= 0 && dumpOnly != shapeIdx)) return;
        FILE* f = nullptr; std::string full = dumpDir + "\\" + fn;
        if (fopen_s(&f, full.c_str(), "wb") || !f) { printf("dump failed %s\n", full.c_str()); return; }
        fwrite(data, 1, bytes, f); fclose(f);
    };

    ComPtr<IDXGIFactory6> fac; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) return 1;
    ComPtr<IDXGIAdapter1> ad; fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
    printf("Adapter: %ls\n", desc.Description);
    ComPtr<ID3D12Device> dev; if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return 2;
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12Fence> fence; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); uint64_t fv = 0;
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    UINT64 tsFreq = 1; q->GetTimestampFrequency(&tsFreq);
    auto submitWait = [&]() -> bool {
        cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l);
        fv++; q->Signal(fence.Get(), fv);
        if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 20000); }
        HRESULT rr = dev->GetDeviceRemovedReason();
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
        if (FAILED(rr)) { printf("DEVICE REMOVED 0x%08X\n", (unsigned)rr); return false; }
        return true;
    };

    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 3; rg[0].BaseShaderRegister = 0;
    rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].BaseShaderRegister = 0; rg[1].OffsetInDescriptorsFromTableStart = 3;
    D3D12_ROOT_PARAMETER rp[2] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
    ComPtr<ID3DBlob> sig, eb; ComPtr<ID3D12RootSignature> rs;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &eb)) || FAILED(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)))) return 3;
    auto loadPso = [&](const char* fn, ComPtr<ID3D12PipelineState>& out) {
        std::vector<uint8_t> bl; std::string full = csoDir + "\\" + fn;
        if (!ReadFileBin(full, bl)) { printf("Missing %s\n", full.c_str()); return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bl.data(), bl.size() };
        if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out)))) { printf("PSO fail %s\n", fn); return false; }
        return true;
    };
    ComPtr<ID3D12PipelineState> pBase, pSame, p64, pI8;
    if (!loadPso("conv2d_sm610.cso", pBase) || !loadPso("directb_sametile.cso", pSame) || !loadPso("fp16_64x16_directb.cso", p64) || !loadPso("int8_64x16_directb.cso", pI8)) return 4;

    const uint64_t kAct = 512ull << 20, kWA = 64ull << 20, kRB = 512ull << 20;
    ComPtr<ID3D12Resource> b0, b1, b2, b3, b4, wa, up, rb;
    MkBuf(dev.Get(), kAct, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b0);
    MkBuf(dev.Get(), kAct, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b1);
    MkBuf(dev.Get(), kAct, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b2);
    MkBuf(dev.Get(), kAct, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b3);
    MkBuf(dev.Get(), kAct, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b4); // int8 activations
    MkBuf(dev.Get(), kWA, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, wa);
    MkBuf(dev.Get(), kWA, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up);
    MkBuf(dev.Get(), kRB, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rb);
    ComPtr<ID3D12Resource> upA;
    MkBuf(dev.Get(), kAct, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upA);
    if (!b0 || !wa || !rb || !upA) { printf("alloc failed\n"); return 5; }

    ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE ch = heap->GetCPUDescriptorHandleForHeapStart();
    auto mkSrv = [&](ID3D12Resource* r, uint64_t bytes) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        dev->CreateShaderResourceView(r, &d, ch); ch.ptr += inc;
    };
    auto mkUav = [&](ID3D12Resource* r, uint64_t bytes) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        dev->CreateUnorderedAccessView(r, nullptr, &d, ch); ch.ptr += inc;
    };
    mkSrv(wa.Get(), kWA); mkSrv(wa.Get(), kWA); mkSrv(wa.Get(), kWA);
    mkUav(b0.Get(), kAct); mkUav(b1.Get(), kAct); mkUav(b2.Get(), kAct); mkUav(b3.Get(), kAct); mkUav(b4.Get(), kAct);
    auto bind = [&]() {
        ID3D12DescriptorHeap* hs[] = { heap.Get() };
        cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(rs.Get());
        cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
    };
    auto tr = [](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) { D3D12_RESOURCE_BARRIER x{}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; x.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b }; return x; };
    auto uavBar = [&]() { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cl->ResourceBarrier(1, &b); };

    ComPtr<ID3D12QueryHeap> qh; D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 256, 0 }; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf; MkBuf(dev.Get(), 256 * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);

    // Encoder shapes at 960x540 (Hp=544 padded), from prof_5d10s_dispatches.csv. flags: bias|fp16W (+skip, +asymPad)
    const uint32_t BIAS = 1, SKIP = 2, W16 = 16, ASYM = 32;
    std::vector<Shape> shapes = {
        { "d0.conv 3x3 128-128 544x960", 0, 128, 128, 544, 960, 1, BIAS | W16, 4 },
        { "d0.down 3x3s2 128-128 544x960", 0, 128, 128, 544, 960, 2, BIAS | W16 | ASYM, 1 },
        { "d1.conv 3x3 128-256 272x480", 0, 128, 256, 272, 480, 1, BIAS | W16, 1 },
        { "d1.short 1x1 128-256 272x480", 1, 128, 256, 272, 480, 1, BIAS | W16, 1 },
        { "d1.conv 3x3 256-256 272x480 +skip", 0, 256, 256, 272, 480, 1, BIAS | W16 | SKIP, 3 },
        { "d1.down 3x3s2 256-256 272x480", 0, 256, 256, 272, 480, 2, BIAS | W16 | ASYM, 1 },
        { "d2.conv 3x3 256-512 136x240", 0, 256, 512, 136, 240, 1, BIAS | W16, 1 },
        { "d2.short 1x1 256-512 136x240", 1, 256, 512, 136, 240, 1, BIAS | W16, 1 },
        { "d2.conv 3x3 512-512 136x240 +skip", 0, 512, 512, 136, 240, 1, BIAS | W16 | SKIP, 3 },
        { "d2.down 3x3s2 512-512 136x240", 0, 512, 512, 136, 240, 2, BIAS | W16 | ASYM, 1 },
        { "d3/mid 3x3 512-512 68x120 +skip", 0, 512, 512, 68, 120, 1, BIAS | W16 | SKIP, 8 },
        { "mid.to_qkv 1x1 512-512 68x120", 1, 512, 512, 68, 120, 1, BIAS | W16, 3 },
        { "mid.to_out 1x1 512-512 68x120 +skip", 1, 512, 512, 68, 120, 1, BIAS | W16 | SKIP, 1 },
        { "conv_out 3x3 512-64 68x120", 0, 512, 64, 68, 120, 1, BIAS | W16, 1 },
        { "quant_conv 1x1 64-32 68x120", 1, 64, 32, 68, 120, 1, BIAS | W16, 1 },
    };

    printf("\n%-40s | %8s %8s %8s %8s | %s\n", "shape", "base", "sameB", "64x16", "int8", "correctness vs baseline");
    double sumBase = 0, sumSame = 0, sum64 = 0, sumI8 = 0;
    double refMax[4] = { 0, 0, 0, 0 }, refPsnrMin[4] = { 999, 999, 999, 999 };
    for (auto& s : shapes) {
        uint32_t taps = s.op == 1 ? 1 : 9;
        uint32_t Hout = s.stride == 2 ? s.Hin / 2 : s.Hin, Wout = s.stride == 2 ? s.Win / 2 : s.Win;
        uint64_t inN = (uint64_t)s.Cin * s.Hin * s.Win, outN = (uint64_t)s.Cout * Hout * Wout;
        uint32_t kTiles16 = (s.Cin / 16) * taps, kTiles32 = (s.Cin / 32) * taps;
        uint32_t ocTiles = (s.Cout + 63) / 64;

        // ---- host data ----
        std::vector<uint16_t> in(inN), skip(outN), w((size_t)s.Cout * s.Cin * taps);
        std::vector<float> bias(s.Cout);
        for (auto& v : in) v = F2H(frand());
        for (auto& v : skip) v = F2H(frand() * 0.5f);
        float wsc = 1.0f / sqrtf((float)(s.Cin * taps));
        for (auto& v : w) v = F2H(frand() * wsc * 1.7f);
        for (auto& v : bias) v = frand() * 0.1f;

        // packed FP16: [ocTile][kTile][ocL][k]
        std::vector<uint16_t> wp((size_t)ocTiles * 64 * kTiles16 * 16, 0);
        for (uint32_t oc = 0; oc < ocTiles * 64; oc++)
            for (uint32_t kt = 0; kt < kTiles16; kt++)
                for (uint32_t kk = 0; kk < 16; kk++) {
                    uint32_t ic, tap;
                    if (s.op == 1) { ic = kt * 16 + kk; tap = 0; } else { ic = (kt / 9) * 16 + kk; tap = kt % 9; }
                    uint16_t val = (oc < s.Cout && ic < s.Cin) ? w[((size_t)oc * s.Cin + ic) * taps + tap] : 0;
                    wp[(((size_t)(oc / 64) * kTiles16 + kt) * 64 + (oc % 64)) * 16 + kk] = val;
                }
        // INT8 weights per-output-channel + packed
        std::vector<int8_t> wq(w.size()); std::vector<float> ws(ocTiles * 64, 0.f);
        for (uint32_t oc = 0; oc < s.Cout; oc++) {
            float mx = 0; for (size_t i = 0; i < (size_t)s.Cin * taps; i++) mx = std::max(mx, fabsf(H2F(w[(size_t)oc * s.Cin * taps + i])));
            ws[oc] = mx / 127.f; float inv = mx > 0 ? 127.f / mx : 0;
            for (size_t i = 0; i < (size_t)s.Cin * taps; i++) wq[(size_t)oc * s.Cin * taps + i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(H2F(w[(size_t)oc * s.Cin * taps + i]) * inv)));
        }
        std::vector<int8_t> wqp((size_t)ocTiles * 64 * kTiles32 * 32, 0);
        for (uint32_t oc = 0; oc < ocTiles * 64; oc++)
            for (uint32_t kt = 0; kt < kTiles32; kt++)
                for (uint32_t kk = 0; kk < 32; kk++) {
                    uint32_t ic, tap;
                    if (s.op == 1) { ic = kt * 32 + kk; tap = 0; } else { ic = (kt / 9) * 32 + kk; tap = kt % 9; }
                    wqp[(((size_t)(oc / 64) * kTiles32 + kt) * 64 + (oc % 64)) * 32 + kk] = (oc < s.Cout && ic < s.Cin) ? wq[((size_t)oc * s.Cin + ic) * taps + tap] : 0;
                }
        // INT8 activations per tensor
        float amx = 0; for (auto v : in) amx = std::max(amx, fabsf(H2F(v)));
        float aSc = amx / 127.f, aInv = amx > 0 ? 127.f / amx : 0;
        std::vector<int8_t> inq(inN);
        for (size_t i = 0; i < inN; i++) inq[i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(H2F(in[i]) * aInv)));

        // WA layout: [w fp16 orig][bias][w fp16 packed][w int8 packed][wscale][ascale]
        uint32_t offW = 0;
        uint32_t offB = (uint32_t)((w.size() * 2 + 255) & ~255ull);
        // bias slot must hold Cout floats (Cout up to 512 -> 2 KB); it was fixed at 1 KB, so for Cout=512
        // bias[256..511] was overwritten by the packed weights and those channels lost their bias.
        uint32_t offWP = (uint32_t)((offB + bias.size() * 4 + 255) & ~255ull);
        uint32_t offWI = (uint32_t)((offWP + wp.size() * 2 + 255) & ~255ull);
        uint32_t offWS = (uint32_t)((offWI + wqp.size() + 255) & ~255ull);
        uint32_t offAS = offWS + (uint32_t)ws.size() * 4;
        {
            uint8_t* p = nullptr; up->Map(0, nullptr, (void**)&p);
            memcpy(p + offW, w.data(), w.size() * 2);
            memcpy(p + offB, bias.data(), bias.size() * 4);
            memcpy(p + offWP, wp.data(), wp.size() * 2);
            memcpy(p + offWI, wqp.data(), wqp.size());
            memcpy(p + offWS, ws.data(), ws.size() * 4);
            memcpy(p + offAS, &aSc, 4);
            up->Unmap(0, nullptr);
            uint8_t* a = nullptr; upA->Map(0, nullptr, (void**)&a);
            memcpy(a, in.data(), inN * 2);
            memcpy(a + ((inN * 2 + 255) & ~255ull), skip.data(), outN * 2);
            memcpy(a + ((inN * 2 + 255) & ~255ull) + ((outN * 2 + 255) & ~255ull), inq.data(), inN);
            upA->Unmap(0, nullptr);
        }
        uint64_t skipOff = (inN * 2 + 255) & ~255ull, i8Off = skipOff + ((outN * 2 + 255) & ~255ull);
        auto t0 = tr(wa.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST); cl->ResourceBarrier(1, &t0);
        cl->CopyBufferRegion(wa.Get(), 0, up.Get(), 0, offAS + 256);
        auto t1 = tr(wa.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); cl->ResourceBarrier(1, &t1);
        D3D12_RESOURCE_BARRIER tb[3] = { tr(b0.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST), tr(b3.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST), tr(b4.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST) };
        cl->ResourceBarrier(3, tb);
        cl->CopyBufferRegion(b0.Get(), 0, upA.Get(), 0, inN * 2);
        cl->CopyBufferRegion(b3.Get(), 0, upA.Get(), skipOff, outN * 2);
        cl->CopyBufferRegion(b4.Get(), 0, upA.Get(), i8Off, inN);
        D3D12_RESOURCE_BARRIER tb2[3] = { tr(b0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), tr(b3.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), tr(b4.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) };
        cl->ResourceBarrier(3, tb2);
        if (!submitWait()) return 6;
        {
            char fn[64];
            snprintf(fn, sizeof fn, "s%02d_in.bin", (int)(&s - &shapes[0])); dumpBin(fn, in.data(), in.size() * 2, (int)(&s - &shapes[0]));
            snprintf(fn, sizeof fn, "s%02d_skip.bin", (int)(&s - &shapes[0])); dumpBin(fn, skip.data(), skip.size() * 2, (int)(&s - &shapes[0]));
            snprintf(fn, sizeof fn, "s%02d_inq.bin", (int)(&s - &shapes[0])); dumpBin(fn, inq.data(), inq.size(), (int)(&s - &shapes[0]));
            snprintf(fn, sizeof fn, "s%02d_w.bin", (int)(&s - &shapes[0])); dumpBin(fn, w.data(), w.size() * 2, (int)(&s - &shapes[0]));
            snprintf(fn, sizeof fn, "s%02d_bias.bin", (int)(&s - &shapes[0])); dumpBin(fn, bias.data(), bias.size() * 4, (int)(&s - &shapes[0]));
            snprintf(fn, sizeof fn, "s%02d_asc.bin", (int)(&s - &shapes[0])); dumpBin(fn, &aSc, 4, (int)(&s - &shapes[0]));
        }

        struct V { const char* n; ID3D12PipelineState* p; int kind; uint32_t dst; }; // kind 0 base grid, 1 64x16 grid, 2 int8
        V vs[4] = { { "base", pBase.Get(), 0, 1 }, { "sameB", pSame.Get(), 0, 2 }, { "64x16", p64.Get(), 1, 2 }, { "int8", pI8.Get(), 2, 2 } };
        double ms[4] = { 0, 0, 0, 0 };
        std::vector<uint16_t> outs[4];
        for (int vi = 0; vi < 4; vi++) {
            bind();
            uint32_t src = vs[vi].kind == 2 ? 4 : 0;
            uint32_t wOff = vs[vi].kind == 0 && vi == 0 ? offW : (vs[vi].kind == 2 ? offWI : offWP);
            uint32_t c[16] = { s.op, s.Cin, s.Cout, s.Hin, s.Win, Hout, Wout, s.stride, src, vs[vi].dst, 3, s.flags, wOff, offB, offWS, offAS };
            uint32_t gx, gy = (Hout + 7) / 8, gz = (s.Cout + 63) / 64;
            if (vs[vi].kind == 0) gx = s.stride == 2 ? (Wout + 7) / 8 : (Wout + 31) / 32;
            else gx = s.stride == 2 ? (Wout + 15) / 16 : (Wout + 31) / 32;
            // warmup + timed
            cl->SetPipelineState(vs[vi].p); cl->SetComputeRoot32BitConstants(0, 16, c, 0); cl->Dispatch(gx, gy, gz); uavBar();
            for (int r = 0; r < repeats; r++) {
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, r * 2);
                cl->SetPipelineState(vs[vi].p); cl->SetComputeRoot32BitConstants(0, 16, c, 0); cl->Dispatch(gx, gy, gz);
                cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, r * 2 + 1);
                uavBar();
            }
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, repeats * 2, tsBuf.Get(), 0);
            ID3D12Resource* dstR = vs[vi].dst == 1 ? b1.Get() : b2.Get();
            auto c0 = tr(dstR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); cl->ResourceBarrier(1, &c0);
            cl->CopyBufferRegion(rb.Get(), 0, dstR, 0, outN * 2);
            auto c1 = tr(dstR, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); cl->ResourceBarrier(1, &c1);
            if (!submitWait()) return 7;
            uint64_t* ts = nullptr; tsBuf->Map(0, nullptr, (void**)&ts);
            std::vector<double> v;
            for (int r = 0; r < repeats; r++) v.push_back((double)(ts[r * 2 + 1] - ts[r * 2]) * 1000.0 / (double)tsFreq);
            tsBuf->Unmap(0, nullptr);
            std::sort(v.begin(), v.end());
            ms[vi] = v[v.size() / 2];
            uint16_t* o = nullptr; rb->Map(0, nullptr, (void**)&o);
            outs[vi].assign(o, o + outN);
            rb->Unmap(0, nullptr);
            { char fn[64]; snprintf(fn, sizeof fn, "s%02d_v%d.bin", (int)(&s - &shapes[0]), vi); dumpBin(fn, outs[vi].data(), outN * 2, (int)(&s - &shapes[0])); }
        }
        // FP32 CPU reference on a fixed sample of output elements (full FP32 conv per sampled element).
        const size_t NS = 2048;
        std::vector<double> refS(NS);
        std::vector<size_t> idxS(NS);
        {
            uint32_t taps = s.op == 1 ? 1 : 9;
            uint64_t h64 = 0x9E3779B97F4A7C15ull ^ (uint64_t)(&s - &shapes[0]);
            for (size_t q = 0; q < NS; q++) {
                h64 ^= h64 << 13; h64 ^= h64 >> 7; h64 ^= h64 << 17;
                size_t idx = (size_t)(h64 % outN);
                idxS[q] = idx;
                uint32_t x = (uint32_t)(idx % Wout), y = (uint32_t)((idx / Wout) % Hout), oc = (uint32_t)(idx / ((size_t)Wout * Hout));
                double acc = 0.0;
                for (uint32_t ic = 0; ic < s.Cin; ic++) {
                    for (uint32_t t = 0; t < taps; t++) {
                        int iy, ix;
                        if (s.op == 1) { iy = (int)y; ix = (int)x; }
                        else if (s.stride == 2) { iy = (int)(y * 2 + t / 3); ix = (int)(x * 2 + t % 3); } // asym pad (0,1,0,1)
                        else { iy = (int)y + (int)(t / 3) - 1; ix = (int)x + (int)(t % 3) - 1; }
                        if (iy < 0 || ix < 0 || iy >= (int)s.Hin || ix >= (int)s.Win) continue;
                        acc += (double)H2F(in[((size_t)ic * s.Hin + iy) * s.Win + ix]) * (double)H2F(w[((size_t)oc * s.Cin + ic) * taps + t]);
                    }
                }
                acc += bias[oc];
                if (s.flags & SKIP) acc += H2F(skip[idx]);
                refS[q] = acc;
            }
        }
        char corr[256] = "";
        std::string cs;
        for (int vi = 1; vi < 3; vi++) {
            uint64_t diff = 0; double se = 0, mx = 0;
            for (size_t i = 0; i < outN; i++) {
                if (outs[vi][i] != outs[0][i]) diff++;
                double a = H2F(outs[0][i]), b = H2F(outs[vi][i]); se += (a - b) * (a - b); mx = std::max(mx, fabs(a - b));
            }
            double ps = se > 0 ? 10 * log10(4.0 / (se / outN)) : 999;
            char cb[128]; snprintf(cb, sizeof cb, "%s: bitdiff %llu maxdiff %.5f PSNR %.2f dB | ", vs[vi].n, (unsigned long long)diff, mx, ps);
            cs += cb;
        }
        double se = 0, mx = 0, sr = 0;
        for (size_t i = 0; i < outN; i++) { double a = H2F(outs[0][i]), b = H2F(outs[3][i]); se += (a - b) * (a - b); sr += a * a; mx = std::max(mx, fabs(a - b)); }
        double psnr = se > 0 ? 10 * log10(4.0 / (se / outN)) : 999; // range [-1,1] -> peak 2
        char ib[96]; snprintf(ib, sizeof ib, "int8 PSNR %.2f dB maxdiff %.4f", psnr, mx);
        printf("%-40s | %8.3f %8.3f %8.3f %8.3f | %s%s\n", s.name, ms[0], ms[1], ms[2], ms[3], cs.c_str(), ib);
        {
            std::string rs = "    vs FP32 ref (2048 samples):";
            for (int vi = 0; vi < 4; vi++) {
                double mx = 0, se = 0;
                for (size_t q = 0; q < NS; q++) { double dd = (double)H2F(outs[vi][idxS[q]]) - refS[q]; mx = std::max(mx, fabs(dd)); se += dd * dd; }
                double ps = se > 0 ? 10 * log10(4.0 / (se / NS)) : 999;
                char rb2[96]; snprintf(rb2, sizeof rb2, " [%s] maxdiff %.5f PSNR %.2f dB", vs[vi].n, mx, ps);
                rs += rb2;
                refMax[vi] = std::max(refMax[vi], mx); refPsnrMin[vi] = std::min(refPsnrMin[vi], ps);
            }
            printf("%s\n", rs.c_str());
        }
        sumBase += ms[0] * s.count; sumSame += ms[1] * s.count; sum64 += ms[2] * s.count; sumI8 += ms[3] * s.count;
    }
    printf("\nWeighted encoder conv sum (ms): base %.2f  sameB %.2f  64x16 %.2f  int8 %.2f\n", sumBase, sumSame, sum64, sumI8);
    printf("Worst sampled FP32-ref error: base maxdiff %.5f PSNR %.2f | sameB %.5f PSNR %.2f | 64x16 %.5f PSNR %.2f | int8 %.5f PSNR %.2f\n", refMax[0], refPsnrMin[0], refMax[1], refPsnrMin[1], refMax[2], refPsnrMin[2], refMax[3], refPsnrMin[3]);
    return 0;
}

