// DirectML GEMM ceiling microbenchmark for Intel Arc B580 (TEST ONLY, not part of the OpenNR plugin).
// Measures what DirectML (vendor metacommands inside the driver) achieves through DX12 for:
//   fp16_gemm   : DML_OPERATOR_GEMM, FP16 A/B/C
//   int8_mmi    : DML_OPERATOR_MATRIX_MULTIPLY_INTEGER, int8 x int8 -> int32
//   int8_to_f16 : DML_OPERATOR_MATRIX_MULTIPLY_INTEGER_TO_FLOAT, int8 x int8 -> FP16 (per-tensor scales)
//   int8_qlmm   : DML_OPERATOR_QUANTIZED_LINEAR_MATRIX_MULTIPLY, int8 x int8 -> int8 (scales)
// Each operator is compiled twice: default (metacommands allowed) and with DML_EXECUTION_FLAG_DISABLE_META_COMMANDS.
// DirectML.dll is loaded explicitly from a local path (default dml\pkg\bin\x64-win\DirectML.dll), never from System32.
// Usage: dml_gemm_bench.exe [DirectML.dll path] [csvOut] [repeats=20]

#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <d3d12sdklayers.h>
#include <wrl/client.h>
#define DML_TARGET_VERSION_USE_LATEST
#include <DirectML.h>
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
static constexpr double kPeakFp16Tflops = 117.0;

typedef HRESULT(WINAPI* PFN_DMLCreateDevice1)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, DML_FEATURE_LEVEL, REFIID, void**);

static bool MkBuf(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE ht,
                  D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& out) {
    out.Reset();
    if (bytes == 0) return true;
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    if (rd.Width < 256) rd.Width = 256;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = fl;
    HRESULT hr = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&out));
    if (FAILED(hr)) printf("CreateCommittedResource(%llu) failed hr=0x%08X\n", (unsigned long long)bytes, (unsigned)hr);
    return SUCCEEDED(hr);
}

static uint64_t BufSize(ID3D12Resource* r) { return r ? r->GetDesc().Width : 0; }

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

enum class OpKind { Fp16Gemm, Int8Mmi, Int8ToF16, Int8Qlmm };

struct OpInfo { OpKind kind; const char* name; };
static const OpInfo kOps[] = {
    { OpKind::Fp16Gemm,  "fp16_gemm" },
    { OpKind::Int8Mmi,   "int8_mmi" },
    { OpKind::Int8ToF16, "int8_to_f16" },
    { OpKind::Int8Qlmm,  "int8_qlmm" },
};

struct Shape { const char* name; uint32_t M, N, K; };
static const Shape kShapes[] = {
    { "sq_1024",       1024,  1024,  1024 },
    { "sq_2048",       2048,  2048,  2048 },
    { "sq_4096",       4096,  4096,  4096 },
    { "sq_8192",       8192,  8192,  8192 },
    { "qkv_mlp_1792",  1792, 27648,  3072 },
    { "to_out",        4592,  3072, 12288 },
    { "ff_in",         4080, 18432,  3072 },
    { "ff_out",        4080,  3072,  9216 },
    { "qkv_img",       4080,  9216,  3072 },
    { "out_img",       4080,  3072,  3072 },
};

// Tensor descriptor storage (keeps size arrays alive while the desc is used).
struct TD {
    UINT sizes[4];
    DML_BUFFER_TENSOR_DESC b{};
    DML_TENSOR_DESC d{};
    void Set(DML_TENSOR_DATA_TYPE t, UINT d0, UINT d1, UINT d2, UINT d3, uint64_t elemBytes, DML_TENSOR_FLAGS flags = DML_TENSOR_FLAG_NONE) {
        sizes[0] = d0; sizes[1] = d1; sizes[2] = d2; sizes[3] = d3;
        b = {};
        b.DataType = t;
        b.Flags = flags;
        b.DimensionCount = 4;
        b.Sizes = sizes;
        b.Strides = nullptr;
        uint64_t bytes = (uint64_t)d0 * d1 * d2 * d3 * elemBytes;
        b.TotalTensorSizeInBytes = (bytes + 3ull) & ~3ull;
        b.GuaranteedBaseOffsetAlignment = 0;
        d.Type = DML_TENSOR_TYPE_BUFFER;
        d.Desc = &b;
    }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool ownedB = (argc > 6 && strcmp(argv[6], "ownedB") == 0);
    std::string dmlPath = argc > 1 ? argv[1] : "dml\\pkg\\bin\\x64-win\\DirectML.dll";
    std::string csvOut = argc > 2 ? argv[2] : "dml\\dml_gemm_bench.csv";
    int repeats = argc > 3 ? atoi(argv[3]) : 20;

    HMODULE hDml = LoadLibraryA(dmlPath.c_str());
    if (!hDml) { printf("LoadLibrary failed for %s (err=%lu)\n", dmlPath.c_str(), GetLastError()); return 1; }
    char loaded[MAX_PATH] = {}; GetModuleFileNameA(hDml, loaded, MAX_PATH);
    printf("DirectML loaded from: %s\n", loaded);
    {
        DWORD dummy = 0; DWORD sz = GetFileVersionInfoSizeA(loaded, &dummy);
        if (sz) {
            std::vector<uint8_t> vi(sz);
            if (GetFileVersionInfoA(loaded, 0, sz, vi.data())) {
                VS_FIXEDFILEINFO* ffi = nullptr; UINT len = 0;
                if (VerQueryValueA(vi.data(), "\\", (void**)&ffi, &len) && ffi)
                    printf("DirectML file version: %u.%u.%u.%u\n", HIWORD(ffi->dwFileVersionMS), LOWORD(ffi->dwFileVersionMS),
                           HIWORD(ffi->dwFileVersionLS), LOWORD(ffi->dwFileVersionLS));
            }
        }
    }
    auto pCreate1 = (PFN_DMLCreateDevice1)GetProcAddress(hDml, "DMLCreateDevice1");
    if (!pCreate1) { printf("DMLCreateDevice1 not found\n"); return 1; }

    ComPtr<IDXGIFactory6> fac;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) return 2;
    ComPtr<IDXGIAdapter1> ad;
    for (UINT i = 0;; i++) {
        ComPtr<IDXGIAdapter1> a;
        if (FAILED(fac->EnumAdapters1(i, &a))) break;
        DXGI_ADAPTER_DESC1 dd{}; a->GetDesc1(&dd);
        if (dd.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (wcsstr(dd.Description, L"B580")) { ad = a; break; }
        if (!ad && dd.VendorId == 0x8086) ad = a;
    }
    if (!ad) { printf("No Intel Arc adapter found\n"); return 2; }
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
    printf("Adapter: %ls (Vendor 0x%04X, VRAM %.1f GB)\n", desc.Description, desc.VendorId, desc.DedicatedVideoMemory / 1073741824.0);

    if ((argc > 4 && strcmp(argv[4], "debug") == 0)) { ComPtr<ID3D12Debug> dbg; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); printf("D3D12 debug layer ON\n"); } else printf("no debug layer\n"); }
    ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("D3D12CreateDevice failed\n"); return 2; }

    ComPtr<IDMLDevice> dml;
    HRESULT hr = pCreate1(dev.Get(), ((argc > 4 && strcmp(argv[4], "debug") == 0) ? DML_CREATE_DEVICE_FLAG_DEBUG : DML_CREATE_DEVICE_FLAG_NONE), DML_FEATURE_LEVEL_1_0, IID_PPV_ARGS(&dml));
    if (FAILED(hr)) { printf("DMLCreateDevice1 failed hr=0x%08X\n", (unsigned)hr); return 3; }
    DML_FEATURE_LEVEL req[] = { DML_FEATURE_LEVEL_1_0, DML_FEATURE_LEVEL_2_0, DML_FEATURE_LEVEL_3_0, DML_FEATURE_LEVEL_4_0,
                                DML_FEATURE_LEVEL_5_0, DML_FEATURE_LEVEL_5_1, DML_FEATURE_LEVEL_5_2, DML_FEATURE_LEVEL_6_0,
                                DML_FEATURE_LEVEL_6_1, DML_FEATURE_LEVEL_6_2, DML_FEATURE_LEVEL_6_3, DML_FEATURE_LEVEL_6_4 };
    DML_FEATURE_QUERY_FEATURE_LEVELS ql{ (UINT)(sizeof(req) / sizeof(req[0])), req };
    DML_FEATURE_DATA_FEATURE_LEVELS fl{};
    hr = dml->CheckFeatureSupport(DML_FEATURE_FEATURE_LEVELS, sizeof(ql), &ql, sizeof(fl), &fl);
    printf("DirectML max supported feature level: 0x%04X (hr=0x%08X)\n", (unsigned)fl.MaxSupportedFeatureLevel, (unsigned)hr);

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
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
        HRESULT rr = dev->GetDeviceRemovedReason();
        if (FAILED(rr)) { printf("DEVICE REMOVED hr=0x%08X\n", (unsigned)rr); return false; }
        return true;
    };
    auto uavBar = [&]() { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cl->ResourceBarrier(1, &b); };

    ComPtr<IDMLCommandRecorder> rec;
    if (FAILED(dml->CreateCommandRecorder(IID_PPV_ARGS(&rec)))) { printf("CreateCommandRecorder failed\n"); return 3; }

    const UINT kMaxQ = (UINT)(repeats * 2 + 16);
    ComPtr<ID3D12QueryHeap> qh;
    D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kMaxQ, 0 };
    dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf;
    MkBuf(dev.Get(), (uint64_t)kMaxQ * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);

    const UINT kHeapSize = 4096;
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = kHeapSize; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap; dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
    UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    FILE* fp = nullptr; fopen_s(&fp, csvOut.c_str(), "w");
    if (fp) fprintf(fp, "shape,M,N,K,op,metacommands,avg_ms,min_ms,avg_tops,min_tops,pct_peak,peak,check\n");

    struct Row { std::string shape; std::string op; bool meta; double avgTops; double minTops; double avgMs; bool ok; };
    std::vector<Row> rows;

    for (const auto& sh : kShapes) {
        const uint64_t M = sh.M, N = sh.N, K = sh.K;
        const double ops = 2.0 * (double)M * (double)N * (double)K;
        printf("\n=== %s  M=%u N=%u K=%u ===\n", sh.name, sh.M, sh.N, sh.K);

        // Upload buffers with constant init: int8 A/B = 1, fp16 A/B = 1.0, scales = 1.0f
        ComPtr<ID3D12Resource> upI8A, upI8B, upF16A, upF16B, upScale;
        ComPtr<ID3D12Resource> A8, B8, A16, B16, S, Out, OutRB;
        const uint64_t szA8 = M * K, szB8 = K * N, szA16 = M * K * 2, szB16 = K * N * 2;
        const uint64_t szOutMax = M * N * 4; // int32 output is the largest
        bool allocOk =
            MkBuf(dev.Get(), szA8, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upI8A) &&
            MkBuf(dev.Get(), szB8, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upI8B) &&
            MkBuf(dev.Get(), szA16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upF16A) &&
            MkBuf(dev.Get(), szB16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upF16B) &&
            MkBuf(dev.Get(), 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upScale) &&
            MkBuf(dev.Get(), szA8, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, A8) &&
            MkBuf(dev.Get(), szB8, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, B8) &&
            MkBuf(dev.Get(), szA16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, A16) &&
            MkBuf(dev.Get(), szB16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, B16) &&
            MkBuf(dev.Get(), 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST, S) &&
            MkBuf(dev.Get(), szOutMax, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Out) &&
            MkBuf(dev.Get(), szOutMax, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, OutRB);
        ComPtr<ID3D12Resource> upFill;
        allocOk = allocOk && MkBuf(dev.Get(), szOutMax, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upFill);
        if (!allocOk) { printf("allocation failed, skipping shape\n"); continue; }
        { void* p = nullptr; upFill->Map(0, nullptr, &p); memset(p, 0xAB, (size_t)szOutMax); upFill->Unmap(0, nullptr); }
        {
            void* p = nullptr;
            upI8A->Map(0, nullptr, &p); memset(p, 1, (size_t)szA8); upI8A->Unmap(0, nullptr);
            upI8B->Map(0, nullptr, &p); memset(p, 1, (size_t)szB8); upI8B->Unmap(0, nullptr);
            upF16A->Map(0, nullptr, &p); for (uint64_t i = 0; i < M * K; i++) ((uint16_t*)p)[i] = 0x3C00; upF16A->Unmap(0, nullptr);
            upF16B->Map(0, nullptr, &p); for (uint64_t i = 0; i < K * N; i++) ((uint16_t*)p)[i] = 0x3C00; upF16B->Unmap(0, nullptr);
            upScale->Map(0, nullptr, &p); *(float*)p = 1.0f; upScale->Unmap(0, nullptr);
        }
        cl->CopyBufferRegion(A8.Get(), 0, upI8A.Get(), 0, szA8);
        cl->CopyBufferRegion(B8.Get(), 0, upI8B.Get(), 0, szB8);
        cl->CopyBufferRegion(A16.Get(), 0, upF16A.Get(), 0, szA16);
        cl->CopyBufferRegion(B16.Get(), 0, upF16B.Get(), 0, szB16);
        cl->CopyBufferRegion(S.Get(), 0, upScale.Get(), 0, 4);
        D3D12_RESOURCE_BARRIER tr[5] = {};
        ID3D12Resource* ins[5] = { A8.Get(), B8.Get(), A16.Get(), B16.Get(), S.Get() };
        for (int i = 0; i < 5; i++) {
            tr[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            tr[i].Transition = { ins[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        }
        cl->ResourceBarrier(5, tr);
        if (!submitWait()) return 10;

        for (const auto& oi : kOps) {
            if (argc > 5 && strcmp(oi.name, argv[5]) != 0) continue;
            for (int metaMode = 0; metaMode < 2; metaMode++) {
                const bool meta = (metaMode == 0);
                const char* tag = meta ? "meta_allowed" : "meta_disabled";

                // ---- tensor descriptors ----
                TD tA, tB, tOut, tS;
                std::vector<const DML_TENSOR_DESC*> inT;
                DML_OPERATOR_DESC od{};
                DML_GEMM_OPERATOR_DESC g{};
                DML_MATRIX_MULTIPLY_INTEGER_OPERATOR_DESC mi{};
                DML_MATRIX_MULTIPLY_INTEGER_TO_FLOAT_OPERATOR_DESC mf{};
                DML_QUANTIZED_LINEAR_MATRIX_MULTIPLY_OPERATOR_DESC qm{};
                std::vector<ID3D12Resource*> inR; // nullptr = optional tensor, bound as DML_BINDING_TYPE_NONE
                uint64_t outElem = 2;
                tS.Set(DML_TENSOR_DATA_TYPE_FLOAT32, 1, 1, 1, 1, 4);
                switch (oi.kind) {
                case OpKind::Fp16Gemm:
                    tA.Set(DML_TENSOR_DATA_TYPE_FLOAT16, 1, 1, sh.M, sh.K, 2);
                    tB.Set(DML_TENSOR_DATA_TYPE_FLOAT16, 1, 1, sh.K, sh.N, 2, ownedB ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE);
                    tOut.Set(DML_TENSOR_DATA_TYPE_FLOAT16, 1, 1, sh.M, sh.N, 2);
                    g.ATensor = &tA.d; g.BTensor = &tB.d; g.CTensor = nullptr; g.OutputTensor = &tOut.d;
                    g.TransA = DML_MATRIX_TRANSFORM_NONE; g.TransB = DML_MATRIX_TRANSFORM_NONE;
                    g.Alpha = 1.0f; g.Beta = 0.0f; g.FusedActivation = nullptr;
                    od.Type = DML_OPERATOR_GEMM; od.Desc = &g;
                    inR = { A16.Get(), B16.Get(), nullptr };
                    outElem = 2;
                    break;
                case OpKind::Int8Mmi:
                    tA.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.M, sh.K, 1);
                    tB.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.K, sh.N, 1, ownedB ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE);
                    tOut.Set(DML_TENSOR_DATA_TYPE_INT32, 1, 1, sh.M, sh.N, 4);
                    mi.ATensor = &tA.d; mi.AZeroPointTensor = nullptr; mi.BTensor = &tB.d; mi.BZeroPointTensor = nullptr; mi.OutputTensor = &tOut.d;
                    od.Type = DML_OPERATOR_MATRIX_MULTIPLY_INTEGER; od.Desc = &mi;
                    inR = { A8.Get(), nullptr, B8.Get(), nullptr };
                    outElem = 4;
                    break;
                case OpKind::Int8ToF16:
                    tA.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.M, sh.K, 1);
                    tB.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.K, sh.N, 1, ownedB ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE);
                    tOut.Set(DML_TENSOR_DATA_TYPE_FLOAT16, 1, 1, sh.M, sh.N, 2);
                    mf.ATensor = &tA.d; mf.AScaleTensor = &tS.d; mf.AZeroPointTensor = nullptr;
                    mf.BTensor = &tB.d; mf.BScaleTensor = &tS.d; mf.BZeroPointTensor = nullptr;
                    mf.BiasTensor = nullptr; mf.OutputTensor = &tOut.d;
                    od.Type = DML_OPERATOR_MATRIX_MULTIPLY_INTEGER_TO_FLOAT; od.Desc = &mf;
                    inR = { A8.Get(), S.Get(), nullptr, B8.Get(), S.Get(), nullptr, nullptr };
                    outElem = 2;
                    break;
                case OpKind::Int8Qlmm:
                    tA.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.M, sh.K, 1);
                    tB.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.K, sh.N, 1, ownedB ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE);
                    tOut.Set(DML_TENSOR_DATA_TYPE_INT8, 1, 1, sh.M, sh.N, 1);
                    qm.ATensor = &tA.d; qm.AScaleTensor = &tS.d; qm.AZeroPointTensor = nullptr;
                    qm.BTensor = &tB.d; qm.BScaleTensor = &tS.d; qm.BZeroPointTensor = nullptr;
                    qm.OutputScaleTensor = &tS.d; qm.OutputZeroPointTensor = nullptr; qm.OutputTensor = &tOut.d;
                    od.Type = DML_OPERATOR_QUANTIZED_LINEAR_MATRIX_MULTIPLY; od.Desc = &qm;
                    inR = { A8.Get(), S.Get(), nullptr, B8.Get(), S.Get(), nullptr, S.Get(), nullptr };
                    outElem = 1;
                    break;
                }

                ComPtr<IDMLOperator> op;
                hr = dml->CreateOperator(&od, IID_PPV_ARGS(&op));
                if (FAILED(hr)) { printf("%-12s %-13s CreateOperator failed hr=0x%08X\n", oi.name, tag, (unsigned)hr); continue; }
                ComPtr<IDMLCompiledOperator> cop;
                DML_EXECUTION_FLAGS ef = meta ? DML_EXECUTION_FLAG_NONE : DML_EXECUTION_FLAG_DISABLE_META_COMMANDS;
                hr = dml->CompileOperator(op.Get(), ef, IID_PPV_ARGS(&cop));
                if (FAILED(hr)) { printf("%-12s %-13s CompileOperator failed hr=0x%08X\n", oi.name, tag, (unsigned)hr); continue; }
                IDMLCompiledOperator* cops[] = { cop.Get() };
                ComPtr<IDMLOperatorInitializer> init;
                hr = dml->CreateOperatorInitializer(1, cops, IID_PPV_ARGS(&init));
                if (FAILED(hr)) { printf("%-12s %-13s CreateOperatorInitializer failed hr=0x%08X\n", oi.name, tag, (unsigned)hr); continue; }

                DML_BINDING_PROPERTIES ip = init->GetBindingProperties();
                DML_BINDING_PROPERTIES ep = cop->GetBindingProperties();
                UINT descCount = std::max(ip.RequiredDescriptorCount, ep.RequiredDescriptorCount);
                if (descCount > kHeapSize) { printf("descriptor heap too small (%u)\n", descCount); continue; }
                uint64_t tmpSize = std::max(ip.TemporaryResourceSize, ep.TemporaryResourceSize);
                ComPtr<ID3D12Resource> tmp, pers;
                if (!MkBuf(dev.Get(), tmpSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tmp)) continue;
                if (!MkBuf(dev.Get(), ep.PersistentResourceSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pers)) continue;

                ComPtr<IDMLBindingTable> bt;
                DML_BINDING_TABLE_DESC btd{ init.Get(), heap->GetCPUDescriptorHandleForHeapStart(), heap->GetGPUDescriptorHandleForHeapStart(), descCount };
                if (FAILED(dml->CreateBindingTable(&btd, IID_PPV_ARGS(&bt)))) { printf("CreateBindingTable failed\n"); continue; }

                auto bufBind = [&](ID3D12Resource* r, DML_BUFFER_BINDING& bb, DML_BINDING_DESC& bd) {
                    bb.Buffer = r; bb.Offset = 0; bb.SizeInBytes = BufSize(r);
                    bd.Type = r ? DML_BINDING_TYPE_BUFFER : DML_BINDING_TYPE_NONE; bd.Desc = r ? &bb : nullptr;
                };

                ID3D12DescriptorHeap* heaps[] = { heap.Get() };

                // ---- initialize (persistent resource) ----
                {
                    btd.Dispatchable = init.Get();
                    bt->Reset(&btd);
                    DML_BUFFER_BINDING bbT{}, bbP{}; DML_BINDING_DESC bdT{}, bdP{};
                    bufBind(tmp.Get(), bbT, bdT); bufBind(pers.Get(), bbP, bdP);
                    if (tmpSize) bt->BindTemporaryResource(&bdT);
                    if (ownedB) {
                        std::vector<DML_BUFFER_BINDING> ib(inR.size());
                        std::vector<DML_BINDING_DESC> idsc(inR.size());
                        for (size_t i = 0; i < inR.size(); i++) {
                            bool isB = (inR[i] != nullptr && inR[i] == (oi.kind == OpKind::Fp16Gemm ? B16.Get() : B8.Get()));
                            bufBind(isB ? inR[i] : nullptr, ib[i], idsc[i]);
                        }
                        DML_BUFFER_ARRAY_BINDING arr{ (UINT)idsc.size(), ib.data() };
                        DML_BINDING_DESC abd{ DML_BINDING_TYPE_BUFFER_ARRAY, &arr };
                        bt->BindInputs(1, &abd);
                    }
                    if (ep.PersistentResourceSize) bt->BindOutputs(1, &bdP);
                    cl->SetDescriptorHeaps(1, heaps);
                    rec->RecordDispatch(cl.Get(), init.Get(), bt.Get());
                    uavBar();
                    if (!submitWait()) return 11;
                }

                // ---- bind execution ----
                std::vector<DML_BUFFER_BINDING> bbs(inR.size());
                std::vector<DML_BINDING_DESC> bds(inR.size());
                btd.Dispatchable = cop.Get();
                bt->Reset(&btd);
                for (size_t i = 0; i < inR.size(); i++) { bool isB = ownedB && inR[i] != nullptr && inR[i] == (oi.kind == OpKind::Fp16Gemm ? B16.Get() : B8.Get()); bufBind(isB ? nullptr : inR[i], bbs[i], bds[i]); }
                bt->BindInputs((UINT)bds.size(), bds.data());
                DML_BUFFER_BINDING bbO{}, bbT{}, bbP{}; DML_BINDING_DESC bdO{}, bdT{}, bdP{};
                bufBind(Out.Get(), bbO, bdO);
                bt->BindOutputs(1, &bdO);
                bufBind(tmp.Get(), bbT, bdT); bufBind(pers.Get(), bbP, bdP);
                if (tmpSize) bt->BindTemporaryResource(&bdT);
                if (ep.PersistentResourceSize) bt->BindPersistentResource(&bdP);

                auto dispatch = [&]() {
                    cl->SetDescriptorHeaps(1, heaps);
                    rec->RecordDispatch(cl.Get(), cop.Get(), bt.Get());
                };

                { D3D12_RESOURCE_BARRIER b1{}; b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b1.Transition = { Out.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST }; cl->ResourceBarrier(1, &b1); cl->CopyBufferRegion(Out.Get(), 0, upFill.Get(), 0, szOutMax); std::swap(b1.Transition.StateBefore, b1.Transition.StateAfter); cl->ResourceBarrier(1, &b1); }
                // warmup
                for (int w = 0; w < 3; w++) { dispatch(); uavBar(); }
                if (!submitWait()) return 12;

                for (int r = 0; r < repeats; r++) {
                    cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 2));
                    dispatch();
                    uavBar();
                    cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, (UINT)(r * 2 + 1));
                }
                cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)(repeats * 2), tsBuf.Get(), 0);

                // correctness readback
                D3D12_RESOURCE_BARRIER toCopy{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
                toCopy.Transition = { Out.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
                cl->ResourceBarrier(1, &toCopy);
                cl->CopyBufferRegion(OutRB.Get(), 0, Out.Get(), 0, M * N * outElem);
                std::swap(toCopy.Transition.StateBefore, toCopy.Transition.StateAfter);
                cl->ResourceBarrier(1, &toCopy);
                if (!submitWait()) return 13;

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
                double peak = (oi.kind == OpKind::Fp16Gemm) ? kPeakFp16Tflops : kPeakInt8Tops;

                // check a few outputs: all inputs are 1 -> every output element should equal K
                bool ok = true; double v0 = 0, vlast = 0;
                {
                    uint8_t* p = nullptr; D3D12_RANGE rr{ 0, (SIZE_T)(M * N * outElem) };
                    OutRB->Map(0, &rr, (void**)&p);
                    uint64_t idx[3] = { 0, (M * N) / 2, M * N - 1 };
                    for (int j = 0; j < 3; j++) {
                        double v = 0;
                        if (outElem == 4 && oi.kind == OpKind::Int8Mmi) v = (double)((int32_t*)p)[idx[j]];
                        else if (oi.kind == OpKind::Int8Qlmm) v = (double)((int8_t*)p)[idx[j]];
                        else v = HalfToFloat(((uint16_t*)p)[idx[j]]);
                        if (j == 0) v0 = v;
                        vlast = v;
                        double expect = (double)K;
                        if (oi.kind == OpKind::Int8Qlmm) expect = std::min(127.0, (double)K); // int8 output saturates
                        if (fabs(v - expect) > 0.01 * expect + 0.5) ok = false;
                    }
                    D3D12_RANGE none{ 0, 0 };
                    OutRB->Unmap(0, &none);
                }
                printf("%-12s %-13s avg %9.4f ms  min %9.4f ms  %8.2f TOPS  %5.1f%% of %.0f  desc=%u tmp=%lluKB pers=%lluKB  check %s (%.1f/%.1f)\n",
                       oi.name, tag, avgMs, minMs, avgTops, 100.0 * avgTops / peak, peak, descCount,
                       (unsigned long long)(tmpSize / 1024), (unsigned long long)(ep.PersistentResourceSize / 1024),
                       ok ? "OK" : "FAIL", v0, vlast);
                if (fp) fprintf(fp, "%s,%u,%u,%u,%s,%s,%.5f,%.5f,%.3f,%.3f,%.2f,%.0f,%s\n", sh.name, sh.M, sh.N, sh.K, oi.name, tag,
                                avgMs, minMs, avgTops, minTops, 100.0 * avgTops / peak, peak, ok ? "OK" : "FAIL");
                rows.push_back({ sh.name, oi.name, meta, avgTops, minTops, avgMs, ok });
            }
        }
    }
    if (fp) fclose(fp);

    printf("\n=== SUMMARY (avg TOPS; meta_allowed / meta_disabled) ===\n");
    printf("%-13s", "shape");
    for (const auto& oi : kOps) printf(" | %-21s", oi.name);
    printf("\n");
    for (const auto& sh : kShapes) {
        printf("%-13s", sh.name);
        for (const auto& oi : kOps) {
            double a = -1, b = -1;
            for (const auto& r : rows) if (r.shape == sh.name && r.op == oi.name) { if (r.meta) a = r.avgTops; else b = r.avgTops; }
            char buf[64];
            snprintf(buf, sizeof(buf), "%.1f / %.1f", a, b);
            printf(" | %-21s", buf);
        }
        printf("\n");
    }
    { ComPtr<ID3D12InfoQueue> iq; if (SUCCEEDED(dev.As(&iq))) { for (UINT64 i = 0; i < iq->GetNumStoredMessages(); i++) { SIZE_T len = 0; iq->GetMessage(i, nullptr, &len); std::vector<uint8_t> mb(len); auto* msg = (D3D12_MESSAGE*)mb.data(); iq->GetMessage(i, msg, &len); printf("D3D12MSG[%d]: %s\n", (int)msg->Severity, msg->pDescription); } } }
    printf("\nDML_GEMM_BENCH_OK (csv: %s)\n", csvOut.c_str());
    return 0;
}
