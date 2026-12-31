// OpenNR_Bench: standalone per-element micro-benchmarks of the OpenNR networks.
// Synthetic weights and inputs only. No model files, no full-network runs, no game required.
// Agility SDK 1.621 (D3D12SDKVersion 621, D3D12SDKPath .\D3D12\).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <shellapi.h>
#include <io.h>

#include "bench_report.h"
#include "bench_refs.h"
#include "real_gpu_vendor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "shell32.lib")

extern "C" {
    __declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using Microsoft::WRL::ComPtr;
using namespace opennr_bench;
using namespace opennr_refs;
namespace fs = std::filesystem;

static std::string gExeDir;

static std::string WideToUtf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static std::string GetWindowsVersionString() {
    typedef LONG(WINAPI* RtlGetVersionPtr)(PRTL_OSVERSIONINFOW);
    HMODULE hMod = GetModuleHandleW(L"ntdll.dll");
    if (hMod) {
        auto fn = (RtlGetVersionPtr)GetProcAddress(hMod, "RtlGetVersion");
        if (fn) {
            RTL_OSVERSIONINFOW rovi{};
            rovi.dwOSVersionInfoSize = sizeof(rovi);
            if (fn(&rovi) == 0) {
                char buf[64];
                snprintf(buf, sizeof(buf), "%lu.%lu.%lu", (unsigned long)rovi.dwMajorVersion,
                         (unsigned long)rovi.dwMinorVersion, (unsigned long)rovi.dwBuildNumber);
                return buf;
            }
        }
    }
    return "unknown";
}

static std::string GetDriverVersionString(IDXGIAdapter1* ad) {
    LARGE_INTEGER umd{};
    if (SUCCEEDED(ad->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) {
        uint64_t v = (uint64_t)umd.QuadPart;
        char buf[64];
        snprintf(buf, sizeof(buf), "%u.%u.%u.%u", (unsigned)((v >> 48) & 0xFFFF), (unsigned)((v >> 32) & 0xFFFF),
                 (unsigned)((v >> 16) & 0xFFFF), (unsigned)(v & 0xFFFF));
        return buf;
    }
    return "unknown";
}

static bool ReadBin(const std::string& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    if (n <= 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t)n);
    f.read((char*)out.data(), n);
    return (bool)f;
}

static double MedianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static uint64_t AlignUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

struct Gpu {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12CommandAllocator> ca;
    ComPtr<ID3D12GraphicsCommandList> cl;
    ComPtr<ID3D12Fence> fence;
    HANDLE ev = nullptr;
    uint64_t fv = 0;
    UINT64 tsFreq = 1;
    ComPtr<ID3D12QueryHeap> qh;
    ComPtr<ID3D12Resource> tsRb;
    ComPtr<ID3D12RootSignature> rsDiff;
    ComPtr<ID3D12RootSignature> rsFocal;
    bool useFocalRs = false;
    ComPtr<ID3D12RootSignature> rsEnh;
    ComPtr<ID3D12DescriptorHeap> heapDiff;
    ComPtr<ID3D12DescriptorHeap> heapEnh;
    UINT inc = 0;

    bool Wait() {
        fv++;
        if (FAILED(q->Signal(fence.Get(), fv))) return false;
        if (fence->GetCompletedValue() < fv) {
            fence->SetEventOnCompletion(fv, ev);
            WaitForSingleObject(ev, 60000);
        }
        return fence->GetCompletedValue() >= fv && dev->GetDeviceRemovedReason() == S_OK;
    }
    bool Begin() { return SUCCEEDED(ca->Reset()) && SUCCEEDED(cl->Reset(ca.Get(), nullptr)); }
    bool Submit() {
        if (FAILED(cl->Close())) return false;
        ID3D12CommandList* l[] = { cl.Get() };
        q->ExecuteCommandLists(1, l);
        return Wait();
    }
};

static ComPtr<ID3D12Resource> MakeBuf(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = heap;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<uint64_t>(bytes, 256);
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = flags;
    ComPtr<ID3D12Resource> r;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
    return r;
}

static void Barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER br{};
    br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    br.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b };
    cl->ResourceBarrier(1, &br);
}
static void UavBarrier(ID3D12GraphicsCommandList* cl) {
    D3D12_RESOURCE_BARRIER br{};
    br.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    cl->ResourceBarrier(1, &br);
}

struct Buf {
    ComPtr<ID3D12Resource> res;
    uint64_t bytes = 0;
};

static bool MakeUav(Gpu& g, Buf& b, uint64_t bytes) {
    b.bytes = AlignUp(bytes, 256);
    b.res = MakeBuf(g.dev.Get(), b.bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return b.res != nullptr;
}
static bool MakeSrvBuf(Gpu& g, Buf& b, uint64_t bytes) {
    b.bytes = AlignUp(bytes, 256);
    b.res = MakeBuf(g.dev.Get(), b.bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    return b.res != nullptr;
}

static bool UploadState(Gpu& g, Buf& b, const void* data, uint64_t bytes, D3D12_RESOURCE_STATES st) {
    if (bytes > b.bytes) return false;
    auto up = MakeBuf(g.dev.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!up) return false;
    void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
    if (FAILED(up->Map(0, &rr, &p))) return false;
    memcpy(p, data, (size_t)bytes);
    up->Unmap(0, nullptr);
    if (!g.Begin()) return false;
    Barrier(g.cl.Get(), b.res.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
    g.cl->CopyBufferRegion(b.res.Get(), 0, up.Get(), 0, bytes);
    Barrier(g.cl.Get(), b.res.Get(), D3D12_RESOURCE_STATE_COPY_DEST, st);
    return g.Submit();
}
static bool Upload(Gpu& g, Buf& b, const void* data, uint64_t bytes) {
    return UploadState(g, b, data, bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}
static bool UploadSrv(Gpu& g, Buf& b, const void* data, uint64_t bytes) {
    return UploadState(g, b, data, bytes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

static bool Readback(Gpu& g, Buf& b, uint64_t bytes, std::vector<uint8_t>& out) {
    bytes = std::min(bytes, b.bytes);
    auto rb = MakeBuf(g.dev.Get(), bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!rb) return false;
    if (!g.Begin()) return false;
    Barrier(g.cl.Get(), b.res.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    g.cl->CopyBufferRegion(rb.Get(), 0, b.res.Get(), 0, bytes);
    Barrier(g.cl.Get(), b.res.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!g.Submit()) return false;
    void* p = nullptr;
    if (FAILED(rb->Map(0, nullptr, &p))) return false;
    out.resize((size_t)bytes);
    memcpy(out.data(), p, (size_t)bytes);
    D3D12_RANGE wr{ 0, 0 };
    rb->Unmap(0, &wr);
    return true;
}

static std::string DrainInfoQueue(ID3D12Device* dev) {
    ComPtr<ID3D12InfoQueue> iq;
    if (!dev || FAILED(dev->QueryInterface(IID_PPV_ARGS(&iq)))) return "";
    UINT64 n = iq->GetNumStoredMessagesAllowedByRetrievalFilter();
    std::string out;
    for (UINT64 i = 0; i < n && i < 8; i++) {
        SIZE_T len = 0;
        if (FAILED(iq->GetMessage(i, nullptr, &len)) || len == 0) continue;
        std::vector<uint8_t> buf(len);
        auto* m = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(iq->GetMessage(i, m, &len)) && m->pDescription) {
            if (!out.empty()) out += " | ";
            out += m->pDescription;
        }
    }
    if (n > 0) iq->ClearStoredMessages();
    return out;
}

static ComPtr<ID3D12PipelineState> LoadPso(Gpu& g, ID3D12RootSignature* rs, const std::string& path,
                                           std::vector<std::string>* psoLog = nullptr, std::string* lastReason = nullptr) {
    std::vector<uint8_t> bl;
    if (!ReadBin(path, bl)) {
        std::string msg = path + ": FILE_NOT_FOUND";
        if (lastReason) *lastReason = msg;
        if (psoLog) psoLog->push_back(msg);
        return nullptr;
    }
    // Drain stale messages before CreateComputePipelineState
    (void)DrainInfoQueue(g.dev.Get());
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rs;
    pd.CS.pShaderBytecode = bl.data();
    pd.CS.BytecodeLength = bl.size();
    ComPtr<ID3D12PipelineState> ps;
    HRESULT hr = g.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&ps));
    if (FAILED(hr)) {
        char buf[64];
        snprintf(buf, sizeof(buf), "0x%08X", (unsigned)hr);
        std::string iqMsg = DrainInfoQueue(g.dev.Get());
        std::string msg = path + ": driver rejected PSO (CreateComputePipelineState hr=" + std::string(buf) + ")";
        if (!iqMsg.empty()) msg += " [D3D12: " + iqMsg + "]";
        if (lastReason) *lastReason = msg;
        if (psoLog) psoLog->push_back(msg);
        return nullptr;
    }
    return ps;
}

struct Disp {
    ID3D12PipelineState* pso = nullptr;
    uint32_t c[16] = {};
    UINT x = 1, y = 1, z = 1;
    bool focal = false;
};

// Minimum of the timed samples of the most recent TimeDispatches call (spread check).
static double gLastMinMs = -1.0;
// Per-element warm-up is by time: at least 'warmup' iterations and at least this much GPU time,
// so short kernels are not measured while the GPU clocks are still ramping.
static const double kElemWarmupMs = 150.0;

static bool TimeDispatches(Gpu& g, bool enh, const std::vector<Disp>& ds, int warmup, int passes, double& medianMs) {
    std::vector<double> ms;
    gLastMinMs = -1.0;
    double warmMs = 0.0;
    int timed = 0;
    for (int it = 0;; it++) {
        const bool warming = timed == 0 && (it < warmup || (warmup > 0 && warmMs < kElemWarmupMs && it < warmup + 20000));
        if (!warming && timed >= passes) break;
        if (!g.Begin()) return false;
        ID3D12DescriptorHeap* hs[] = { enh ? g.heapEnh.Get() : g.heapDiff.Get() };
        g.cl->SetDescriptorHeaps(1, hs);
        const bool focal = !enh && g.useFocalRs;
        g.cl->SetComputeRootSignature(enh ? g.rsEnh.Get() : (focal ? g.rsFocal.Get() : g.rsDiff.Get()));
        g.cl->SetComputeRootDescriptorTable(enh ? 0 : 1, hs[0]->GetGPUDescriptorHandleForHeapStart());
        if (focal) {
            auto fp = hs[0]->GetGPUDescriptorHandleForHeapStart(); fp.ptr += (UINT64)8 * g.inc;
            g.cl->SetComputeRootDescriptorTable(2, fp);
        }
        g.cl->EndQuery(g.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (const auto& d : ds) {
            g.cl->SetPipelineState(d.pso);
            if (!enh) g.cl->SetComputeRoot32BitConstants(0, 16, d.c, 0);
            UINT gx = d.x, gy = d.y;
            if (enh && d.x > 65535u) { gy = (d.x + 65534u) / 65535u; gx = 65535u; }
            g.cl->Dispatch(gx, gy, d.z);
            UavBarrier(g.cl.Get());
        }
        g.cl->EndQuery(g.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        g.cl->ResolveQueryData(g.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, g.tsRb.Get(), 0);
        if (!g.Submit()) return false;
        uint64_t* t = nullptr;
        if (FAILED(g.tsRb->Map(0, nullptr, (void**)&t))) return false;
        double dt = (double)(t[1] - t[0]) * 1000.0 / (double)g.tsFreq;
        D3D12_RANGE wr{ 0, 0 };
        g.tsRb->Unmap(0, &wr);
        if (warming) warmMs += dt;
        else { ms.push_back(dt); timed++; }
    }
    medianMs = MedianOf(ms);
    if (!ms.empty()) gLastMinMs = *std::min_element(ms.begin(), ms.end());
    return true;
}

static void Compare(const std::vector<float>& ref, const std::vector<float>& got, double& maxAbs, double& psnr, bool& pass, double relTol, double absTol) {
    maxAbs = 0; psnr = 0;
    double se = 0, peak = 0;
    bool finite = ref.size() == got.size() && !ref.empty();
    for (size_t i = 0; i < ref.size() && i < got.size(); i++) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { finite = false; continue; }
        double d = fabs((double)got[i] - (double)ref[i]);
        maxAbs = std::max(maxAbs, d);
        se += d * d;
        peak = std::max(peak, fabs((double)ref[i]));
    }
    double mse = ref.empty() ? 1.0 : se / (double)ref.size();
    psnr = mse <= 0 ? 999.0 : 10.0 * log10((peak * peak) / mse);
    pass = finite && maxAbs <= absTol + relTol * peak;
}

static std::mt19937 gRng(12345);
static float RandF(float lo, float hi) { std::uniform_real_distribution<float> d(lo, hi); return d(gRng); }
static int RandI(int lo, int hi) { std::uniform_int_distribution<int> d(lo, hi); return d(gRng); }

static std::vector<uint16_t> ToHalf(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); i++) o[i] = F32ToF16(v[i]);
    return o;
}
static float LdHalf(const std::vector<uint8_t>& b, size_t byteOff) {
    uint16_t h; memcpy(&h, b.data() + byteOff, 2); return F16ToF32(h);
}

// ---------------- shader selection ----------------
struct Shaders {
    bool sm610 = false;
    bool preferPortable = false;
    bool forcePortableFocal = false;
    bool simulated5090 = false;
    LinAlgShapeCaps caps;
    DiffuserShaderPlan plan;
    uint32_t attnI8BQ = 128;
    uint32_t vendor = 0x8086;
    std::string vendorName = "Intel";
    std::string dir;     // cso bundle root
    std::string enhKernels;     // kernels/enhancer
    ComPtr<ID3D12PipelineState> lin, linW4, repack, quantA, quantQkv, attnF16, attnI8, conv, convStats, elem, qk, vae;
    std::string linName, linW4Name, attnF16Name, attnI8Name, convName, vaeName;
    bool colMaj = false;
    bool colV = false;
    bool linFallback = false;
    bool w4Fallback = false;
    bool attnF16Fallback = false;
    ComPtr<ID3D12PipelineState> focalQuant, focalPool, focalAttn;
    std::string focalName, focalReason;
    bool focalTried = false;
    bool convFallback = false;
    bool vaeFallback = false;
    std::string linFbReason, w4FbReason, attnF16FbReason, attnI8FbReason, convFbReason, vaeFbReason;
};

static std::string Cso(const Shaders& s, const char* sub, const std::string& name) {
    return s.dir + "\\" + sub + "\\" + name;
}

// Required LinAlg shape of each bundled SM 6.10 diffuser shader, in M x K x N notation.
static std::string BenchRequiredShape(const std::string& name) {
    static const std::vector<std::pair<const char*, std::vector<const char*>>> shapes = {
        { "I8 8x32x16", { "linear_w8a8_final.cso", "linear_w8a8_nvidia.cso", "linear_w8a8_amd.cso",
            "linear_w8a8_v3_64x16_colmaj_directb.cso", "linear_w4a8.cso", "linear_w4a8_nvidia.cso", "linear_w4a8_amd.cso",
            "flash_attn_bq128_i8.cso", "flash_attn_bq128_i8_nvidia.cso", "flash_attn_bq128_i8_amd.cso",
            "flash_attn_bq64_i8_v4_gsq.cso", "flash_attn_focal_i8.cso" } },
        { "I8 16x32x16", { "flash_attn_bq128_i8_portable.cso", "flash_attn_i8_nv_bq64.cso",
            "flash_attn_focal_i8_nvidia.cso", "flash_attn_focal_i8_portable.cso",
            "linear_w8a8_nv_m16_64x128_db.cso", "linear_w8a8_nv_m16_128x128_db.cso", "linear_w8a8_nv_m16_directB.cso",
            "linear_w4a8_nv_m16_64x128_db.cso", "linear_w4a8_nv_m16_128x128_db.cso" } },
        { "I8 32x32x32", { "linear_w8a8_portable.cso", "linear_w4a8_portable.cso",
            "linear_w8a8_nv_m32_128x128_bk64_sb.cso", "linear_w8a8_nv_m32_64x128_db.cso" } },
        { "F16 8x16x16", { "linear.cso", "flash_attn.cso", "flash_attn_opt12.cso", "conv2d_c64.cso",
            "flash_attn_bq128.cso", "flash_attn_bq128_nvidia.cso", "flash_attn_bq128_amd.cso",
            "conv2d_sm610.cso", "conv2d_sm610_nvidia.cso", "conv2d_sm610_amd.cso", "conv2d_sm610_fp16_64x16_directb.cso",
            "vae_mid_attn_sm610.cso", "vae_mid_attn_sm610_nvidia.cso", "vae_mid_attn_sm610_amd.cso",
            "vae_mid_attn_d256_sm610.cso", "vae_mid_attn_d256_sm610_nvidia.cso", "vae_mid_attn_d256_sm610_amd.cso" } },
        { "F16 16x16x16", { "flash_attn_bq128_portable.cso", "flash_attn_f16_nv_bq64.cso",
            "conv2d_sm610_portable.cso", "conv2d_sm610_nv_32x4.cso", "vae_mid_attn_sm610_portable.cso" } },
    };
    for (const auto& sh : shapes)
        for (const char* n : sh.second)
            if (name == n) return sh.first;
    return "";
}

// Empty when the shader can legally run on this GPU (or capabilities could not be queried).
static std::string BenchMissingShape(const Shaders& s, const std::string& name) {
    if (!s.caps.probed) return "";
    const std::string shape = BenchRequiredShape(name);
    bool ok = true;
    if (shape == "I8 8x32x16") ok = s.caps.i8_8x32x16;
    else if (shape == "I8 16x32x16") ok = s.caps.i8_16x32x16;
    else if (shape == "I8 32x32x32") ok = s.caps.i8_32x32x32;
    else if (shape == "F16 8x16x16") ok = s.caps.f16_8x16x16;
    else if (shape == "F16 16x16x16") ok = s.caps.f16_16x16x16;
    return ok ? std::string() : shape;
}

static std::string BenchVendorSuffix(const Shaders& s) {
    return s.vendor == 0x10DE ? "_nvidia" : (s.vendor == 0x1002 ? "_amd" : "");
}

static bool InitShaders(Gpu& g, Shaders& s, std::vector<std::string>& psoLog, std::string& err) {
    auto* rs = g.rsDiff.Get();
    auto loadLinCs62 = [&]() {
        s.linFallback = true; s.colMaj = false;
        s.linName = "linear_64x64.cso";
        s.lin = LoadPso(g, rs, Cso(s, "cso_cs62", s.linName), &psoLog);
        if (!s.lin) { s.linName = "linear.cso"; s.lin = LoadPso(g, rs, Cso(s, "cso_cs62", s.linName), &psoLog); }
    };
    auto loadW4Cs62 = [&]() {
        s.w4Fallback = true;
        s.linW4Name = "linear_w4a8_cs62.cso";
        s.linW4 = LoadPso(g, rs, Cso(s, "cso_cs62", s.linW4Name), &psoLog);
    };
    auto loadAttnF16Cs62 = [&]() {
        s.attnF16Fallback = true;
        s.attnF16Name = "flash_attn.cso";
        s.attnF16 = LoadPso(g, rs, Cso(s, "cso_cs62", s.attnF16Name), &psoLog);
    };
    auto loadConvCs62 = [&]() {
        s.convFallback = true;
        s.convName = "conv2d.cso";
        s.conv = LoadPso(g, rs, Cso(s, "cso_cs62", s.convName), &psoLog);
        s.convStats = s.conv;
    };
    auto loadVaeCs62 = [&]() {
        s.vaeFallback = true;
        s.vaeName = "vae_mid_attn.cso";
        s.vae = LoadPso(g, rs, Cso(s, "cso_cs62", s.vaeName), &psoLog);
    };

    if (s.sm610) {
        // Mirror src/diffuser_engine.h: vendor + the same per-category LinAlg capability plan.
        const std::string suffix = BenchVendorSuffix(s);
        const bool nv = s.vendor == 0x10DE;
        const DiffuserShaderPlan& plan = s.plan;
        auto pick = [&](ComPtr<ID3D12PipelineState>& dst, std::string& name, std::string& reason,
                        const std::vector<std::string>& choices) -> bool {
            dst.Reset();
            for (const auto& choice : choices) {
                name = choice;
                const std::string missing = BenchMissingShape(s, choice);
                if (!missing.empty()) { reason = "skipped: needs " + missing; continue; }
                dst = LoadPso(g, rs, Cso(s, "cso", choice), &psoLog, &reason);
                if (dst) return true;
            }
            return false;
        };
        const DiffuserShaderPlan p = plan;

        s.colMaj = false;
        s.lin.Reset();
        if (p.preferIntelFastW8 && !nv &&
            pick(s.lin, s.linName, s.linFbReason, { "linear_w8a8_v3_64x16_colmaj_directb.cso" })) {
            s.colMaj = true;
        } else {
            std::vector<std::string> choices;
            if (nv && !s.forcePortableFocal) {
                choices.push_back("linear_w8a8_nv_m32_128x128_bk64_sb.cso");
                choices.push_back("linear_w8a8_nv_m32_64x128_db.cso");
            }
            if (p.preferPortableI8 || nv) choices.push_back("linear_w8a8_portable.cso");
            else {
                choices.push_back("linear_w8a8" + suffix + ".cso");
                // Intel uses the generic final shader.
                if (suffix.empty()) choices.back() = "linear_w8a8_final.cso";
                else choices.push_back("linear_w8a8_final.cso");
                choices.push_back("linear_w8a8_portable.cso");
            }
            pick(s.lin, s.linName, s.linFbReason, choices);
        }
        if (!s.lin) {
            printf("[OpenNR_Bench] WARN: SM 6.10 W8A8 GEMM PSO failed (%s) -> falling back to cs_6_2\n", s.linFbReason.c_str());
            loadLinCs62();
        }

        if (p.preferPortableI8)
            pick(s.linW4, s.linW4Name, s.w4FbReason, { "linear_w4a8_portable.cso" });
        else
            pick(s.linW4, s.linW4Name, s.w4FbReason,
                 suffix.empty() ? std::vector<std::string>{ "linear_w4a8.cso", "linear_w4a8_portable.cso" }
                                : std::vector<std::string>{ "linear_w4a8" + suffix + ".cso", "linear_w4a8.cso", "linear_w4a8_portable.cso" });
        if (!s.linW4) {
            printf("[OpenNR_Bench] WARN: SM 6.10 W4A8 GEMM PSO failed (%s) -> falling back to cs_6_2\n", s.w4FbReason.c_str());
            loadW4Cs62();
        }

        auto f16Choices = [&](const std::string& base) -> std::vector<std::string> {
            if (p.preferPortableF16) return { base + "_portable.cso" };
            std::vector<std::string> v;
            if (!suffix.empty()) v.push_back(base + suffix + ".cso");
            v.push_back(base + ".cso");
            v.push_back(base + "_portable.cso");
            return v;
        };
        pick(s.attnF16, s.attnF16Name, s.attnF16FbReason, f16Choices("flash_attn_bq128"));
        if (!s.attnF16) {
            printf("[OpenNR_Bench] WARN: SM 6.10 FlashAttn FP16 PSO failed (%s) -> falling back to cs_6_2\n", s.attnF16FbReason.c_str());
            loadAttnF16Cs62();
        }

        s.colV = false;
        s.attnI8BQ = 128;
        s.attnI8.Reset();
        if (p.preferIntelFastAttn && !nv) {
            std::string fast;
            s.quantQkv = LoadPso(g, rs, Cso(s, "cso", "quant_qkv_colv.cso"), &psoLog, &s.attnI8FbReason);
            if (s.quantQkv && pick(s.attnI8, fast, s.attnI8FbReason, { "flash_attn_bq64_i8_v4_gsq.cso" })) {
                s.colV = true; s.attnI8BQ = 64; s.attnI8Name = fast;
            }
        }
        if (!s.attnI8) {
            s.quantQkv = LoadPso(g, rs, Cso(s, "cso", "quant_qkv.cso"), &psoLog, &s.attnI8FbReason);
            std::vector<std::string> choices;
            if (nv && !s.forcePortableFocal) choices.push_back("flash_attn_i8_nv_bq64.cso");
            if (p.preferPortableI8 || nv) choices.push_back("flash_attn_bq128_i8_portable.cso");
            else {
                if (!suffix.empty()) choices.push_back("flash_attn_bq128_i8" + suffix + ".cso");
                choices.push_back("flash_attn_bq128_i8.cso");
                choices.push_back("flash_attn_bq128_i8_portable.cso");
            }
            pick(s.attnI8, s.attnI8Name, s.attnI8FbReason, choices);
            if (s.attnI8 && s.attnI8Name == "flash_attn_i8_nv_bq64.cso") s.attnI8BQ = 64;
            if (!s.attnI8) {
                printf("[OpenNR_Bench] WARN: SM 6.10 FlashAttn INT8 PSO failed (%s) -> will skip flash_attn_int8\n", s.attnI8FbReason.c_str());
            }
        }

        pick(s.conv, s.convName, s.convFbReason, f16Choices("conv2d_sm610"));
        if (!s.conv) {
            printf("[OpenNR_Bench] WARN: SM 6.10 Conv2D PSO failed (%s) -> falling back to cs_6_2\n", s.convFbReason.c_str());
            loadConvCs62();
        } else {
            s.convStats = LoadPso(g, rs, Cso(s, "cso", "conv2d.cso"), &psoLog);
        }

        pick(s.vae, s.vaeName, s.vaeFbReason, f16Choices("vae_mid_attn_sm610"));
        if (!s.vae) {
            printf("[OpenNR_Bench] WARN: SM 6.10 VAE mid_attn PSO failed (%s) -> falling back to cs_6_2\n", s.vaeFbReason.c_str());
            loadVaeCs62();
        }

        s.quantA = LoadPso(g, rs, Cso(s, "cso", "quant_a.cso"), &psoLog);
        s.elem = LoadPso(g, rs, Cso(s, "cso", "elem_ops.cso"), &psoLog);
        s.qk = LoadPso(g, rs, Cso(s, "cso", "qknorm_rope.cso"), &psoLog);
    } else {
        loadLinCs62();
        loadW4Cs62();
        loadAttnF16Cs62();
        loadConvCs62();
        loadVaeCs62();
        s.quantA = LoadPso(g, rs, Cso(s, "cso", "quant_a.cso"), &psoLog);
        s.elem = LoadPso(g, rs, Cso(s, "cso_cs62", "elem_ops.cso"), &psoLog);
        s.qk = LoadPso(g, rs, Cso(s, "cso_cs62", "qknorm_rope.cso"), &psoLog);
    }

    std::vector<std::string> missing;
    if (!s.lin) missing.push_back("linear (" + s.linName + ")");
    if (!s.conv) missing.push_back("conv2d (" + s.convName + ")");
    if (!s.elem) missing.push_back("elem_ops.cso");
    if (!s.qk) missing.push_back("qknorm_rope.cso");
    if (!missing.empty()) {
        err = "required shader PSOs failed to load under " + s.dir + ": ";
        for (size_t i = 0; i < missing.size(); i++) { if (i) err += ", "; err += missing[i]; }
        if (!psoLog.empty()) {
            err += "\nDetails:";
            for (const auto& l : psoLog) err += "\n  " + l;
        }
        return false;
    }
    return true;
}

// ---------------- peaks ----------------
struct Peaks { double int8Tops = -1, fp16Tflops = -1, gbps = -1; };
static Peaks PeaksFor(const std::string& gpu) {
    Peaks p;
    if (gpu.find("B580") != std::string::npos) { p.int8Tops = 233.0; p.fp16Tflops = 116.5; p.gbps = 456.0; }
    else if (gpu.find("B570") != std::string::npos) { p.int8Tops = 203.0; p.fp16Tflops = 101.5; p.gbps = 380.0; }
    return p;
}
static void SetPct(ElementRow& e, double peak) {
    e.pctPeak = (peak > 0 && e.medianMs > 0) ? 100.0 * e.achieved / peak : -1.0;
}

// ---------------- GEMM ----------------
struct GemmCase { const char* name; uint32_t M, N, K; bool w4; int priority; };

static void RunGemm(Gpu& g, Shaders& s, const GemmCase& gc, const Peaks& pk, int warmup, int passes, ElementRow& e) {
    e.network = "Diffuser transformer";
    e.name = gc.name;
    e.priority = gc.priority;
    char sh[96];
    snprintf(sh, sizeof(sh), "M%u N%u K%u", gc.M, gc.N, gc.K);
    e.shape = sh;
    const bool fallback = gc.w4 ? s.w4Fallback : s.linFallback;
    e.mode = fallback ? "fallback" : "SM 6.10";
    if (s.sm610 && fallback) e.reason = "SM 6.10 PSO rejected (" + (gc.w4 ? s.w4FbReason : s.linFbReason) + "); ran cs_6_2 fallback";
    e.shader = gc.w4 ? s.linW4Name : s.linName;
    ID3D12PipelineState* pso = gc.w4 ? s.linW4.Get() : s.lin.Get();
    if (!pso) { e.status = "error"; e.reason = "shader missing"; return; }

    const uint32_t M = gc.M, N = gc.N, K = gc.K;
    std::vector<int8_t> W((size_t)N * K), A8((size_t)M * K);
    for (auto& v : W) v = (int8_t)RandI(-40, 40);
    for (auto& v : A8) v = (int8_t)RandI(-127, 127);
    std::vector<float> aScale(M), wScale(N), A16((size_t)M * K);
    for (auto& v : aScale) v = RandF(0.005f, 0.02f);
    for (auto& v : wScale) v = RandF(0.002f, 0.01f);
    for (size_t i = 0; i < A16.size(); i++) A16[i] = RoundF16((float)A8[i] * aScale[i / K]);

    Buf B0, B1, B2, B3, B4, W0, W1, WA;
    const uint64_t aBytes = (size_t)M * K;             // int8
    const uint64_t a16Bytes = (size_t)M * K * 2;       // fp16
    const uint64_t yBytes = (size_t)M * N * 2;
    const uint64_t wRaw = (size_t)N * K;
    if (!MakeUav(g, B0, std::max(aBytes, a16Bytes)) || !MakeUav(g, B1, 256) || !MakeUav(g, B2, 256) ||
        !MakeUav(g, B3, (uint64_t)M * 4 + 65536) || !MakeUav(g, B4, yBytes) ||
        !MakeSrvBuf(g, W0, wRaw + (uint64_t)N * (K / 64) + 4096) || !MakeSrvBuf(g, W1, 256) ||
        !MakeSrvBuf(g, WA, (uint64_t)N * 4 + 256)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }

    // weights
    uint32_t wBufSel = 0, wOff = 0, gsOff = 0;
    std::vector<int8_t> q4; std::vector<uint8_t> sInt;
    if (gc.w4) {
        QuantW4(W.data(), N, K, q4, sInt);
        gsOff = (uint32_t)AlignUp(((uint64_t)((N + 127) / 128)) * K * 64, 256);
        auto packed = PackW4(q4.data(), sInt.data(), N, K, gsOff);
        if (!UploadSrv(g, W0, packed.data(), packed.size())) { e.status = "error"; e.reason = "weight upload failed"; return; }
    } else if (fallback) {
        if (!UploadSrv(g, W0, W.data(), W.size())) { e.status = "error"; e.reason = "weight upload failed"; return; }
    } else if (s.colMaj) {
        auto packed = PackW8Col(W.data(), N, K);
        if (!UploadSrv(g, W0, packed.data(), packed.size())) { e.status = "error"; e.reason = "weight upload failed"; return; }
    } else {
        auto packed = PackW8Row(W.data(), N, K);
        if (!UploadSrv(g, W0, packed.data(), packed.size())) { e.status = "error"; e.reason = "weight upload failed"; return; }
    }
    if (!UploadSrv(g, WA, wScale.data(), wScale.size() * 4)) { e.status = "error"; e.reason = "scale upload failed"; return; }

    const bool useFp16A = fallback && !gc.w4;
    if (useFp16A) {
        auto h = ToHalf(A16);
        if (!Upload(g, B0, h.data(), h.size() * 2)) { e.status = "error"; e.reason = "activation upload failed"; return; }
    } else {
        if (!Upload(g, B0, A8.data(), A8.size()) || !Upload(g, B3, aScale.data(), aScale.size() * 4)) { e.status = "error"; e.reason = "activation upload failed"; return; }
    }
    std::vector<uint8_t> zeros((size_t)yBytes, 0);
    Upload(g, B4, zeros.data(), zeros.size());

    // bind descriptors
    auto cpu = g.heapDiff->GetCPUDescriptorHandleForHeapStart();
    auto srv = [&](UINT slot, ID3D12Resource* r, uint64_t bytes) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        auto h = cpu; h.ptr += (SIZE_T)slot * g.inc;
        g.dev->CreateShaderResourceView(r, &d, h);
    };
    auto uav = [&](UINT slot, ID3D12Resource* r, uint64_t bytes) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        auto h = cpu; h.ptr += (SIZE_T)slot * g.inc;
        g.dev->CreateUnorderedAccessView(r, nullptr, &d, h);
    };
    srv(0, W0.res.Get(), W0.bytes); srv(1, W1.res.Get(), W1.bytes); srv(2, WA.res.Get(), WA.bytes);
    uav(3, B0.res.Get(), B0.bytes); uav(4, B1.res.Get(), B1.bytes); uav(5, B2.res.Get(), B2.bytes);
    uav(6, B3.res.Get(), B3.bytes); uav(7, B4.res.Get(), B4.bytes);

    Disp d; d.pso = pso;
    uint32_t c[16] = { M, N, K, 0, 4, wBufSel, 0, 0, wOff, 0, 0, 0, K, N, 0, gc.w4 ? gsOff : 0 };
    memcpy(d.c, c, sizeof(c));
    uint32_t tile = fallback ? 64u : 128u;
    uint32_t tileM = (!fallback && !gc.w4 && s.linName == "linear_w8a8_nv_m32_64x128_db.cso") ? 64u : tile;
    d.x = (N + tile - 1) / tile; d.y = (M + tileM - 1) / tileM; d.z = 1;
    if (!TimeDispatches(g, false, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;

    double ops = 2.0 * M * N * K;
    e.metric = (fallback && !gc.w4) ? "TFLOPS" : "TOPS";
    e.achieved = e.medianMs > 0 ? ops / (e.medianMs * 1e-3) / 1e12 : 0;
    SetPct(e, (fallback && !gc.w4) ? pk.fp16Tflops : pk.int8Tops);

    std::vector<uint8_t> out;
    if (!Readback(g, B4, yBytes, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    const uint32_t rows = std::min<uint32_t>(M, 16), cols = std::min<uint32_t>(N, 32);
    std::vector<float> ref, got;
    if (useFp16A) RefW8A16(A16.data(), W.data(), wScale.data(), M, N, K, rows, cols, ref);
    else if (gc.w4) RefW4A8(A8.data(), q4.data(), sInt.data(), aScale.data(), wScale.data(), M, N, K, rows, cols, ref);
    else RefW8A8(A8.data(), W.data(), aScale.data(), wScale.data(), M, N, K, rows, cols, ref);
    for (uint32_t m = 0; m < rows; m++)
        for (uint32_t n = 0; n < cols; n++)
            got.push_back(LdHalf(out, ((size_t)m * N + n) * 2));
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.03, 0.01);
}

static void BindDiff(Gpu& g, Buf& W0, Buf& W1, Buf& WA, Buf& B0, Buf& B1, Buf& B2, Buf& B3, Buf& B4) {
    auto cpu = g.heapDiff->GetCPUDescriptorHandleForHeapStart();
    auto srv = [&](UINT slot, ID3D12Resource* r, uint64_t bytes) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        auto h = cpu; h.ptr += (SIZE_T)slot * g.inc;
        g.dev->CreateShaderResourceView(r, &d, h);
    };
    auto uav = [&](UINT slot, ID3D12Resource* r, uint64_t bytes) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = (UINT)(bytes / 4); d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        auto h = cpu; h.ptr += (SIZE_T)slot * g.inc;
        g.dev->CreateUnorderedAccessView(r, nullptr, &d, h);
    };
    srv(0, W0.res.Get(), W0.bytes); srv(1, W1.res.Get(), W1.bytes); srv(2, WA.res.Get(), WA.bytes);
    uav(3, B0.res.Get(), B0.bytes); uav(4, B1.res.Get(), B1.bytes); uav(5, B2.res.Get(), B2.bytes);
    uav(6, B3.res.Get(), B3.bytes); uav(7, B4.res.Get(), B4.bytes);
}

static void BindEnh(Gpu& g, Buf& WB, Buf& AR, Buf& IO) {
    auto cpu = g.heapEnh->GetCPUDescriptorHandleForHeapStart();
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = DXGI_FORMAT_R32_TYPELESS; sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Buffer.NumElements = (UINT)(WB.bytes / 4); sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    g.dev->CreateShaderResourceView(WB.res.Get(), &sd, cpu);
    auto uav = [&](UINT slot, Buf& b) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = (UINT)(b.bytes / 4); d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        auto h = cpu; h.ptr += (SIZE_T)slot * g.inc;
        g.dev->CreateUnorderedAccessView(b.res.Get(), nullptr, &d, h);
    };
    uav(1, AR); uav(2, IO);
}

// ---------------- attention ----------------
static const uint32_t kAttnS = 4592, kAttnH = 24, kAttnD = 128;

static void RunAttnFp16(Gpu& g, Shaders& s, const Peaks& pk, int warmup, int passes, ElementRow& e) {
    e.network = "Diffuser transformer"; e.name = "flash_attn_fp16"; e.priority = 9;
    e.shape = "S4592 H24 D128";
    const bool useSm610 = s.sm610 && !s.attnF16Fallback;
    e.mode = useSm610 ? "SM 6.10" : "fallback";
    e.shader = s.attnF16Name;
    if (s.sm610 && s.attnF16Fallback) e.reason = "SM 6.10 PSO rejected (" + s.attnF16FbReason + "); ran cs_6_2 fallback";
    if (!s.attnF16) { e.status = "error"; e.reason = "shader missing"; return; }
    const size_t n = (size_t)kAttnS * kAttnH * kAttnD;
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = RandF(-1.f, 1.f);
    for (auto& v : K) v = RandF(-1.f, 1.f);
    for (auto& v : V) v = RandF(-1.f, 1.f);
    auto qh = ToHalf(Q), kh = ToHalf(K), vh = ToHalf(V);
    for (size_t i = 0; i < n; i++) { Q[i] = F16ToF32(qh[i]); K[i] = F16ToF32(kh[i]); V[i] = F16ToF32(vh[i]); }
    Buf W0, W1, WA, B0, B1, B2, B3, B4;
    if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, 256) ||
        !MakeUav(g, B0, 256) || !MakeUav(g, B1, n * 2) || !MakeUav(g, B2, n * 2) || !MakeUav(g, B3, n * 2) || !MakeUav(g, B4, n * 2)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    Upload(g, B2, qh.data(), n * 2); Upload(g, B3, kh.data(), n * 2); Upload(g, B4, vh.data(), n * 2);
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
    Disp d; d.pso = s.attnF16.Get();
    uint32_t c[16] = { kAttnS, kAttnH, 2, 3, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    memcpy(d.c, c, sizeof(c));
    uint32_t bq = useSm610 ? 128u : 16u;
    d.x = (kAttnS + bq - 1) / bq; d.y = kAttnH; d.z = 1;
    if (!TimeDispatches(g, false, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;
    double flops = 4.0 * kAttnS * kAttnS * kAttnH * kAttnD;
    e.metric = "TFLOPS";
    e.achieved = e.medianMs > 0 ? flops / (e.medianMs * 1e-3) / 1e12 : 0;
    SetPct(e, pk.fp16Tflops);
    std::vector<uint8_t> out;
    if (!Readback(g, B1, n * 2, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    const uint32_t nq = 2, nh = 2;
    std::vector<float> ref, got;
    RefAttention(Q.data(), K.data(), V.data(), kAttnS, kAttnH, kAttnD, nq, nh, ref);
    for (uint32_t qi = 0; qi < nq; qi++)
        for (uint32_t h = 0; h < nh; h++)
            for (uint32_t dd = 0; dd < kAttnD; dd++)
                got.push_back(LdHalf(out, (((size_t)qi * kAttnH + h) * kAttnD + dd) * 2));
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.05, 0.01);
}

static void RunVaeAttn(Gpu& g, Shaders& s, const Peaks& pk, int warmup, int passes, ElementRow& e) {
    e.network = "Diffuser VAE encoder"; e.name = "vae_mid_attn"; e.priority = 6;
    const uint32_t N = 68 * 120, D = 512;
    e.shape = "N8160 D512";
    const bool useSm610 = s.sm610 && !s.vaeFallback;
    e.mode = useSm610 ? "SM 6.10" : "fallback";
    e.shader = s.vaeName;
    if (s.sm610 && s.vaeFallback) e.reason = "SM 6.10 PSO rejected (" + s.vaeFbReason + "); ran cs_6_2 fallback";
    if (!s.vae) { e.status = "error"; e.reason = "shader missing"; return; }
    const size_t n = (size_t)N * D;
    std::vector<float> Q(n), K(n), V(n);
    for (auto& v : Q) v = RandF(-1.f, 1.f);
    for (auto& v : K) v = RandF(-1.f, 1.f);
    for (auto& v : V) v = RandF(-1.f, 1.f);
    auto qh = ToHalf(Q), kh = ToHalf(K), vh = ToHalf(V);
    for (size_t i = 0; i < n; i++) { Q[i] = F16ToF32(qh[i]); K[i] = F16ToF32(kh[i]); V[i] = F16ToF32(vh[i]); }
    Buf W0, W1, WA, B0, B1, B2, B3, B4;
    if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, 256) ||
        !MakeUav(g, B0, 256) || !MakeUav(g, B1, n * 2) || !MakeUav(g, B2, n * 2) || !MakeUav(g, B3, n * 2) || !MakeUav(g, B4, n * 2)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    Upload(g, B1, qh.data(), n * 2); Upload(g, B2, kh.data(), n * 2); Upload(g, B3, vh.data(), n * 2);
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
    Disp d; d.pso = s.vae.Get();
    uint32_t c[16] = { N, D, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    memcpy(d.c, c, sizeof(c));
    uint32_t bq = !useSm610 ? 16u : ((s.vendor == 0x8086 && !s.plan.preferPortableF16) ? 64u : 32u);
    d.x = (N + bq - 1) / bq; d.y = 1; d.z = 1;
    if (!TimeDispatches(g, false, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;
    double flops = 4.0 * N * N * D;
    e.metric = "TFLOPS";
    e.achieved = e.medianMs > 0 ? flops / (e.medianMs * 1e-3) / 1e12 : 0;
    SetPct(e, pk.fp16Tflops);
    std::vector<uint8_t> out;
    if (!Readback(g, B4, n * 2, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    const uint32_t nq = 4;
    std::vector<float> ref, got;
    RefVaeAttn(Q.data(), K.data(), V.data(), N, D, nq, ref);
    for (uint32_t dd = 0; dd < D; dd++)
        for (uint32_t qi = 0; qi < nq; qi++)
            got.push_back(LdHalf(out, ((size_t)dd * N + qi) * 2));
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.05, 0.01);
}

// ---------------- convolutions ----------------
struct ConvCase {
    const char* network; const char* name;
    uint32_t Cin, Cout, H, W, stride, kh;
    bool asym, fp16w, fusedGn, taef;
    int priority;
};

static void RunConv(Gpu& g, Shaders& s, const ConvCase& cc, const Peaks& pk, int warmup, int passes, ElementRow& e) {
    e.network = cc.network; e.name = cc.name; e.priority = cc.priority;
    const bool useSm610 = s.sm610 && !s.convFallback;
    e.mode = useSm610 ? "SM 6.10" : "fallback";
    e.shader = s.convName;
    if (s.sm610 && s.convFallback) e.reason = "SM 6.10 PSO rejected (" + s.convFbReason + "); ran cs_6_2 fallback";
    ConvSpec cs;
    cs.Cin = cc.Cin; cs.Cout = cc.Cout; cs.Hin = cc.H; cs.Win = cc.W; cs.stride = cc.stride; cs.kh = cc.kh;
    cs.asymPad = cc.asym; cs.inGn = cc.fusedGn; cs.inSilu = cc.fusedGn;
    if (cc.stride == 2) cs.Hout = cc.asym ? (cc.H - 2) / 2 + 1 : (cc.H - 1) / 2 + 1;
    else cs.Hout = cc.H;
    if (cc.stride == 2) cs.Wout = cc.asym ? (cc.W - 2) / 2 + 1 : (cc.W - 1) / 2 + 1;
    else cs.Wout = cc.W;
    char sh[128];
    snprintf(sh, sizeof(sh), "%ux%u %u-%u %ux%u s%u%s", cc.kh, cc.kh, cc.Cin, cc.Cout, cc.H, cc.W, cc.stride, cc.fusedGn ? " GN+SiLU" : "");
    e.shape = sh;
    if (!s.conv) { e.status = "error"; e.reason = "shader missing"; return; }

    const size_t xn = (size_t)cc.Cin * cc.H * cc.W;
    const size_t yn = (size_t)cc.Cout * cs.Hout * cs.Wout;
    const size_t wn = (size_t)cc.Cout * cc.Cin * cc.kh * cc.kh;
    std::vector<float> X(xn), Wt(wn), bias(cc.Cout), gw(cc.Cin), gb(cc.Cin);
    for (auto& v : X) v = RandF(-1.f, 1.f);
    for (auto& v : Wt) v = RandF(-0.2f, 0.2f);
    for (auto& v : bias) v = RandF(-0.1f, 0.1f);
    for (auto& v : gw) v = RandF(0.5f, 1.5f);
    for (auto& v : gb) v = RandF(-0.2f, 0.2f);
    auto xh = ToHalf(X);
    for (size_t i = 0; i < xn; i++) X[i] = F16ToF32(xh[i]);

    std::vector<uint8_t> wbytes;
    if (cc.fp16w) {
        auto wh = ToHalf(Wt);
        for (size_t i = 0; i < wn; i++) Wt[i] = F16ToF32(wh[i]);
        wbytes.resize(wn * 2);
        memcpy(wbytes.data(), wh.data(), wn * 2);
    } else {
        wbytes.resize(wn * 4);
        memcpy(wbytes.data(), Wt.data(), wn * 4);
    }
    // WA layout: weights | bias | gn weight | gn bias
    uint32_t wOff = 0;
    uint32_t bOff = (uint32_t)AlignUp(wbytes.size(), 256);
    uint32_t gnW = bOff + (uint32_t)AlignUp(cc.Cout * 4, 256);
    uint32_t gnB = gnW + (uint32_t)AlignUp(cc.Cin * 4, 256);
    std::vector<uint8_t> wa((size_t)gnB + cc.Cin * 4 + 256, 0);
    memcpy(wa.data() + wOff, wbytes.data(), wbytes.size());
    memcpy(wa.data() + bOff, bias.data(), bias.size() * 4);
    memcpy(wa.data() + gnW, gw.data(), gw.size() * 4);
    memcpy(wa.data() + gnB, gb.data(), gb.size() * 4);

    Buf W0, W1, WA, B0, B1, B2, B3, B4;
    if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, wa.size()) ||
        !MakeUav(g, B0, xn * 2) || !MakeUav(g, B1, yn * 2) || !MakeUav(g, B2, 256) ||
        !MakeUav(g, B3, 65536) || !MakeUav(g, B4, 256)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    UploadSrv(g, WA, wa.data(), wa.size());
    Upload(g, B0, xh.data(), xh.size() * 2);
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);

    uint32_t flags = 1u | (cc.fp16w ? 16u : 0u) | (cc.asym ? 32u : 0u) | (cc.fusedGn ? (64u | 128u) : 0u);
    std::vector<Disp> ds;
    const uint32_t statsBase = 0;
    if (cc.fusedGn) {
        if (!s.convStats) { e.status = "error"; e.reason = "GN stats shader missing"; return; }
        Disp d1; d1.pso = s.convStats.Get();
        uint32_t c1[16] = { 6, cc.Cin, cc.Cin, cc.H, cc.W, cc.H, cc.W, 32, 0, 0, 0, 0, 16, statsBase, gnW, gnB };
        memcpy(d1.c, c1, sizeof(c1)); d1.x = 16; d1.y = 32; d1.z = 1;
        Disp d2; d2.pso = s.convStats.Get();
        uint32_t c2[16] = { 8, cc.Cin, cc.Cin, cc.H, cc.W, cc.H, cc.W, 32, 0, 0, 0, 0, 16, statsBase, gnW, gnB };
        memcpy(d2.c, c2, sizeof(c2)); d2.x = 32; d2.y = 1; d2.z = 1;
        ds.push_back(d1); ds.push_back(d2);
    }
    Disp dc; dc.pso = s.conv.Get();
    uint32_t gnAffine = statsBase + 4096;
    uint32_t c[16] = { 0, cc.Cin, cc.Cout, cc.H, cc.W, cs.Hout, cs.Wout, cc.stride, 0, 1, 0, flags, wOff, bOff, gnAffine, 0 };
    memcpy(dc.c, c, sizeof(c));
    if (useSm610) {
        uint32_t tileW = (cc.stride == 1) ? 32u : 8u;
        dc.x = (cs.Wout + tileW - 1) / tileW; dc.y = (cs.Hout + 7) / 8; dc.z = (cc.Cout + 63) / 64;
    } else {
        dc.x = ((cs.Wout / 2) + 15) / 16; dc.y = (cs.Hout + 15) / 16; dc.z = cc.Cout;
    }
    ds.push_back(dc);
    if (!TimeDispatches(g, false, ds, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;

    double flops = 2.0 * cs.Hout * cs.Wout * cc.Cout * cc.Cin * cc.kh * cc.kh;
    e.metric = "TFLOPS";
    e.achieved = e.medianMs > 0 ? flops / (e.medianMs * 1e-3) / 1e12 : 0;
    SetPct(e, pk.fp16Tflops);

    std::vector<uint8_t> out;
    if (!Readback(g, B1, yn * 2, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    std::vector<float> sc, shft;
    if (cc.fusedGn) RefGnAffine(X.data(), cc.Cin, cc.H, cc.W, 32, gw.data(), gb.data(), sc, shft);
    std::vector<float> ref, got;
    const uint32_t oh = std::min<uint32_t>(cs.Hout, 4), ow = std::min<uint32_t>(cs.Wout, 4);
    for (uint32_t oc = 0; oc < cc.Cout; oc++)
        for (uint32_t oy = 0; oy < oh; oy++)
            for (uint32_t ox = 0; ox < ow; ox++) {
                ref.push_back(RefConvPixel(cs, X.data(), Wt.data(), bias.data(), sc.data(), shft.data(), oc, oy, ox));
                got.push_back(LdHalf(out, (((size_t)oc * cs.Hout + oy) * cs.Wout + ox) * 2));
            }
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.03, 0.01);
}

// ---------------- elementwise ----------------
static void RunQkNorm(Gpu& g, Shaders& s, const Peaks& pk, int warmup, int passes, ElementRow& e) {
    e.network = "Diffuser elementwise"; e.name = "qknorm_rope"; e.priority = 3;
    e.shape = "S4592 H24 D128";
    e.mode = s.sm610 ? "SM 6.10" : "fallback";
    e.shader = "qknorm_rope.cso";
    if (!s.qk) { e.status = "error"; e.reason = "shader missing"; return; }
    const uint32_t S = kAttnS, H = kAttnH, D = 128;
    const size_t n = (size_t)S * H * D;
    std::vector<float> X(n), w(D), cs((size_t)S * D), sn((size_t)S * D);
    for (auto& v : X) v = RandF(-2.f, 2.f);
    for (auto& v : w) v = RandF(0.5f, 1.5f);
    for (size_t i = 0; i < cs.size(); i++) { float a = RandF(-3.14f, 3.14f); cs[i] = cosf(a); sn[i] = sinf(a); }
    auto xh = ToHalf(X);
    for (size_t i = 0; i < n; i++) X[i] = F16ToF32(xh[i]);
    uint32_t normOff = 0, cosOff = 1024, sinOff = cosOff + (uint32_t)cs.size() * 4;
    std::vector<uint8_t> wa((size_t)sinOff + sn.size() * 4 + 256, 0);
    memcpy(wa.data() + normOff, w.data(), D * 4);
    memcpy(wa.data() + cosOff, cs.data(), cs.size() * 4);
    memcpy(wa.data() + sinOff, sn.data(), sn.size() * 4);
    Buf W0, W1, WA, B0, B1, B2, B3, B4;
    if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, wa.size()) ||
        !MakeUav(g, B0, 256) || !MakeUav(g, B1, 256) || !MakeUav(g, B2, n * 2) || !MakeUav(g, B3, 256) || !MakeUav(g, B4, 256)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    UploadSrv(g, WA, wa.data(), wa.size());
    Upload(g, B2, xh.data(), n * 2);
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
    Disp d; d.pso = s.qk.Get();
    uint32_t c[16] = { S, H, 0, 2, 0, normOff, cosOff, sinOff, 0, 0, 0, 0, 0, 0, 0, 0 };
    memcpy(d.c, c, sizeof(c));
    d.x = S; d.y = H; d.z = 1;
    if (!TimeDispatches(g, false, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;
    double bytes = (double)n * 2 * 2 + (double)S * D * 8;
    e.metric = "GB/s";
    e.achieved = e.medianMs > 0 ? bytes / (e.medianMs * 1e-3) / 1e9 : 0;
    SetPct(e, pk.gbps);
    // qknorm_rope modifies B2 in-place; re-upload fresh input and run 1 dispatch for correctness
    if (!Upload(g, B2, xh.data(), n * 2)) { e.status = "error"; e.reason = "re-upload failed"; return; }
    double dummyMs = 0.0;
    if (!TimeDispatches(g, false, { d }, 0, 1, dummyMs)) { e.status = "error"; e.reason = "correctness dispatch failed"; return; }
    std::vector<uint8_t> out;
    if (!Readback(g, B2, n * 2, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    std::vector<float> ref, got, tmp;
    for (uint32_t sIdx = 0; sIdx < 3; sIdx++)
        for (uint32_t h = 0; h < 2; h++) {
            size_t base = ((size_t)sIdx * H + h) * D;
            RefQkNormRope(X.data() + base, w.data(), cs.data() + (size_t)sIdx * D, sn.data() + (size_t)sIdx * D, D, tmp);
            for (uint32_t dd = 0; dd < D; dd++) { ref.push_back(tmp[dd]); got.push_back(LdHalf(out, (base + dd) * 2)); }
        }
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.02, 0.005);
}

static void RunQuantA(Gpu& g, Shaders& s, const Peaks& pk, int warmup, int passes, ElementRow& e) {
    e.network = "Diffuser elementwise"; e.name = "quant_a"; e.priority = 2;
    const uint32_t M = 4080, K = 3072;
    e.shape = "M4080 K3072";
    e.mode = s.sm610 ? "SM 6.10" : "fallback";
    e.shader = "quant_a.cso";
    if (!s.quantA) { e.status = "error"; e.reason = "shader missing"; return; }
    std::vector<float> X((size_t)M * K);
    for (auto& v : X) v = RandF(-2.f, 2.f);
    auto xh = ToHalf(X);
    for (size_t i = 0; i < X.size(); i++) X[i] = F16ToF32(xh[i]);
    Buf W0, W1, WA, B0, B1, B2, B3, B4;
    if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, 256) ||
        !MakeUav(g, B0, X.size()) || !MakeUav(g, B1, 256) || !MakeUav(g, B2, X.size() * 2) || !MakeUav(g, B3, (uint64_t)M * 4 + 256) || !MakeUav(g, B4, 256)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    Upload(g, B2, xh.data(), xh.size() * 2);
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
    Disp d; d.pso = s.quantA.Get();
    uint32_t c[16] = { M, K, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    memcpy(d.c, c, sizeof(c));
    d.x = M; d.y = 1; d.z = 1;
    if (!TimeDispatches(g, false, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;
    double bytes = (double)X.size() * 3;
    e.metric = "GB/s";
    e.achieved = e.medianMs > 0 ? bytes / (e.medianMs * 1e-3) / 1e9 : 0;
    SetPct(e, pk.gbps);
    std::vector<uint8_t> out, scb;
    if (!Readback(g, B0, X.size(), out) || !Readback(g, B3, (uint64_t)M * 4, scb)) { e.status = "error"; e.reason = "readback failed"; return; }
    std::vector<float> ref, got;
    double maxAbs = 0; bool ok = true;
    for (uint32_t m = 0; m < 4; m++) {
        std::vector<int8_t> q; float sc;
        RefQuantRow(X.data() + (size_t)m * K, K, q, sc);
        float gsc; memcpy(&gsc, scb.data() + m * 4, 4);
        maxAbs = std::max(maxAbs, (double)fabsf(gsc - sc));
        if (fabsf(gsc - sc) > 1e-4f * std::max(1.f, fabsf(sc)) + 1e-6f) ok = false;
        for (uint32_t k = 0; k < K; k++) {
            int gv = (int)(int8_t)out[(size_t)m * K + k];
            int diff = std::abs(gv - (int)q[k]);
            maxAbs = std::max(maxAbs, (double)diff);
            if (diff > 1) ok = false;
            ref.push_back((float)q[k]); got.push_back((float)gv);
        }
    }
    double psnr; bool pass;
    Compare(ref, got, e.maxAbsDiff, psnr, pass, 0, 1.0);
    e.psnrDb = psnr;
    e.maxAbsDiff = maxAbs;
    e.pass = ok;
}

static void RunSwiglu(Gpu& g, Shaders& s, const Peaks& pk, const char* name, uint32_t mlpH, int warmup, int passes, ElementRow& e) {
    e.network = "Diffuser elementwise"; e.name = name; e.priority = 2;
    const uint32_t M = 4080;
    char sh[64]; snprintf(sh, sizeof(sh), "M%u mlpH%u", M, mlpH); e.shape = sh;
    e.mode = s.sm610 ? "SM 6.10" : "fallback";
    e.shader = "elem_ops.cso";
    if (!s.elem) { e.status = "error"; e.reason = "shader missing"; return; }
    std::vector<float> X((size_t)M * mlpH * 2);
    for (auto& v : X) v = RandF(-3.f, 3.f);
    auto xh = ToHalf(X);
    for (size_t i = 0; i < X.size(); i++) X[i] = F16ToF32(xh[i]);
    Buf W0, W1, WA, B0, B1, B2, B3, B4;
    if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, 256) ||
        !MakeUav(g, B0, X.size() * 2) || !MakeUav(g, B1, (size_t)M * mlpH * 2) || !MakeUav(g, B2, 256) || !MakeUav(g, B3, 256) || !MakeUav(g, B4, 256)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    Upload(g, B0, xh.data(), xh.size() * 2);
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
    Disp d; d.pso = s.elem.Get();
    uint32_t c[16] = { 0, M, 0, 0, 1, 0, 0, 0, 0, mlpH, 0, 0, 0, 0, 0, 0 };
    memcpy(d.c, c, sizeof(c));
    uint32_t thr = M * (mlpH >> 1);
    d.x = (thr + 255) / 256; d.y = 1; d.z = 1;
    if (!TimeDispatches(g, false, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;
    double bytes = (double)M * mlpH * 2 * 2 + (double)M * mlpH * 2;
    e.metric = "GB/s";
    e.achieved = e.medianMs > 0 ? bytes / (e.medianMs * 1e-3) / 1e9 : 0;
    SetPct(e, pk.gbps);
    std::vector<uint8_t> out;
    if (!Readback(g, B1, (size_t)M * mlpH * 2, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    std::vector<float> ref, got;
    for (uint32_t m = 0; m < 4; m++)
        for (uint32_t c2 = 0; c2 < mlpH; c2++) {
            float gate = X[(size_t)m * mlpH * 2 + c2];
            float val = X[(size_t)m * mlpH * 2 + mlpH + c2];
            ref.push_back(RefSwiglu(gate, val));
            got.push_back(LdHalf(out, ((size_t)m * mlpH + c2) * 2));
        }
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.02, 0.005);
}

// ---------------- OpenNR Enhancer blocks (1080p), synthetic weights ----------------
struct EnhCase {
    const char* name;
    const char* lin;
    const char* plain;
    UINT groupsLin, groupsPlain;
    EnhConvSpec spec;
    int priority;
};

static void RunEnh(Gpu& g, Shaders& s, const EnhCase& rc, const Peaks& pk, int warmup, int passes, std::vector<std::string>& psoLog, ElementRow& e) {
    e.network = "OpenNR Enhancer"; e.name = rc.name; e.priority = rc.priority;
    bool fallback = !s.sm610 || (s.preferPortable && (rc.spec.W % 16 != 0));
    char sh[96];
    snprintf(sh, sizeof(sh), "%ux%u %u-%u s%u", rc.spec.H, rc.spec.W, rc.spec.Cin, rc.spec.Cout, rc.spec.stride);
    e.shape = sh;
    ComPtr<ID3D12PipelineState> pso;
    std::string failReason;
    bool usedM16 = false;
    if (!fallback) {
        if (!s.preferPortable) {
            std::string path = s.enhKernels + "\\cso\\" + rc.lin;
            pso = LoadPso(g, g.rsEnh.Get(), path, &psoLog, &failReason);
        }
        if (!pso) {
            std::string m16Path = s.enhKernels + "\\cso_m16\\" + rc.lin;
            std::string m16Fail;
            pso = LoadPso(g, g.rsEnh.Get(), m16Path, &psoLog, &m16Fail);
            if (pso) { usedM16 = true; }
            else if (failReason.empty()) { failReason = m16Fail; }
        }
        if (!pso) {
            printf("[OpenNR_Bench] WARN: Enhancer SM 6.10 %s failed (%s) -> falling back to cs_6_2\n", rc.name, failReason.c_str());
            fallback = true;
            e.reason = "SM 6.10 PSO rejected (" + failReason + "); ran cs_6_2 fallback";
        }
    }
    if (fallback) {
        std::string path = s.enhKernels + "\\cso_cs62\\" + rc.plain;
        std::string fbFail;
        pso = LoadPso(g, g.rsEnh.Get(), path, &psoLog, &fbFail);
        if (!pso) { e.status = "error"; e.reason = fbFail; return; }
    }
    e.mode = fallback ? "fallback" : "SM 6.10";
    e.shader = fallback ? rc.plain : (usedM16 ? (std::string("cso_m16/") + rc.lin) : rc.lin);

    const uint64_t arenaB = 268369920ull, ioB = 92471296ull, wbB = 1500000ull;
    Buf WB, AR, IO;
    if (!MakeSrvBuf(g, WB, wbB) || !MakeUav(g, AR, arenaB) || !MakeUav(g, IO, ioB)) {
        e.status = "error"; e.reason = "buffer allocation failed"; return;
    }
    std::vector<uint16_t> wb((size_t)wbB / 2);
    for (auto& v : wb) v = F32ToF16(RandF(-0.15f, 0.15f));
    // Replicate row 0 across rows 1..7 of each 8x16 fp16 bias tile (256 B) so SM 6.10 matrix bias load matches cs_6_2
    for (uint32_t n = 0; n < rc.spec.Cout / 16u; n++) {
        size_t base = (rc.spec.bOff + (size_t)n * 256u) / 2u;
        if (base + 128u <= wb.size()) {
            for (uint32_t r = 1; r < 8; r++)
                for (uint32_t cl = 0; cl < 16; cl++)
                    wb[base + r * 16u + cl] = wb[base + cl];
        }
    }
    std::vector<uint16_t> ar((size_t)arenaB / 2, 0);
    // Fill the input tensor region only: rows include halo.
    const EnhConvSpec& sp = rc.spec;
    uint32_t inRows = sp.H * sp.stride + (sp.taps == 9 ? 2 : 0) + 2;
    uint64_t inBytes = (uint64_t)inRows * sp.inRowStride;
    for (uint64_t off = 0; off + 1 < inBytes && sp.inOff + off + 1 < arenaB; off += 2)
        ar[(sp.inOff + off) / 2] = F32ToF16(RandF(-1.f, 1.f));
    if (!UploadSrv(g, WB, wb.data(), wbB) || !Upload(g, AR, ar.data(), arenaB)) {
        e.status = "error"; e.reason = "upload failed"; return;
    }
    BindEnh(g, WB, AR, IO);
    Disp d; d.pso = pso.Get();
    d.x = fallback ? rc.groupsPlain : rc.groupsLin; d.y = 1; d.z = 1;
    if (!TimeDispatches(g, true, { d }, warmup, passes, e.medianMs)) { e.status = "error"; e.reason = "dispatch failed"; return; }
    e.minMs = gLastMinMs;
    double flops = 2.0 * sp.H * sp.W * sp.Cout * sp.Cin * sp.taps;
    e.metric = "TFLOPS";
    e.achieved = e.medianMs > 0 ? flops / (e.medianMs * 1e-3) / 1e12 : 0;
    SetPct(e, pk.fp16Tflops);

    std::vector<uint8_t> out, wbytes, inb;
    if (!Readback(g, AR, arenaB, out)) { e.status = "error"; e.reason = "readback failed"; return; }
    wbytes.resize((size_t)wbB);
    memcpy(wbytes.data(), wb.data(), (size_t)wbB);
    std::vector<float> ref, got;
    const uint32_t oh = std::min<uint32_t>(sp.H, 4), ow = std::min<uint32_t>(sp.W, 4);
    for (uint32_t c = 0; c < sp.Cout; c++)
        for (uint32_t y = 1; y < 1 + oh && y < sp.H; y++)
            for (uint32_t x = 1; x < 1 + ow && x < sp.W; x++) {
                ref.push_back(RefEnhConvPixel(sp, out.data(), wbytes.data(), y, x, c));
                uint32_t row = y + (sp.haloOut ? 1 : 0), col = x + (sp.haloOut ? 1 : 0);
                got.push_back(LdHalf(out, sp.outOff + (size_t)row * sp.outRowStride + (size_t)col * sp.outPixStride + c * 2));
            }
    Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.04, 0.01);
}

static void PrintUsage() {
    printf("OpenNR_Bench - per-element micro-benchmarks of the OpenNR networks\n");
    printf("Synthetic weights and inputs; correctness is checked against a CPU reference.\n");
    printf("Usage: OpenNR_Bench.exe [options]\n");
    printf("  --passes <N>         Timed passes after warmup (default: 10)\n");
    printf("  --warmup <N>         Warmup passes (default: 2)\n");
    printf("  --force-cs62         Force the cs_6_2 fallback shaders\n");
    printf("  --vendor <v>         Select shader variant as if the GPU were intel|amd|nvidia\n");
    printf("  --cso-dir <dir>      Shader bundle dir (default: .\\cso_bundle)\n");
    printf("  --kernels-dir <dir>  OpenNR Enhancer kernel dir (default: .\\kernels\\enhancer)\n");
    printf("  --out-dir <dir>      Directory for report.json and report.txt (default: .)\n");
    printf("  --repo <owner/repo>  GitHub repo for issue submission (default: %s)\n", kDefaultBenchRepo);
    printf("  --no-submit          Do not prompt to open a GitHub issue\n");
    printf("  --help               Show this help\n");
}

#include <map>
static void PrintElemProgress(const ElementRow& e);
#include "synth_focal_attn.h"
#include "ab_suite.h"

static void PrintElemProgress(const ElementRow& e) {
    const char* chk = e.status == "skipped" ? "SKIP" : (e.status != "ok" ? e.status.c_str() : (e.pass ? "pass" : "FAIL"));
    printf("[OpenNR_Bench]   %-26s %-24s %9.3f ms  %s\n", e.name.c_str(), e.shape.c_str(), e.medianMs, chk);
    fflush(stdout);
}

int main(int argc, char** argv) {
    wchar_t exePath[MAX_PATH];
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    gExeDir = fs::path(exePath).parent_path().string();

    std::string csoDir, kerDir, outDir, repo = kDefaultBenchRepo, vendorOverride;
    int passes = 10, warmup = 2;
    bool forceCs62 = false, noSubmit = false, forcePortable = false, test5090 = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--passes") passes = std::max(1, atoi(next().c_str()));
        else if (a == "--warmup") warmup = std::max(0, atoi(next().c_str()));
        else if (a == "--force-cs62") forceCs62 = true;
        else if (a == "--vendor") vendorOverride = next();
        else if (a == "--cso-dir") csoDir = next();
        else if (a == "--kernels-dir") kerDir = next();
        else if (a == "--out-dir") outDir = next();
        else if (a == "--repo") repo = next();
        else if (a == "--no-submit") noSubmit = true;
        else if (a == "--portable") forcePortable = true;
        else if (a == "--test-rtx5090") test5090 = true;
        else if (a == "--help" || a == "-h") { PrintUsage(); return 0; }
        else { printf("Unknown option: %s\n", a.c_str()); PrintUsage(); return 1; }
    }
    if (csoDir.empty()) csoDir = gExeDir + "\\cso_bundle";
    if (outDir.empty()) outDir = gExeDir;
    if (kerDir.empty()) kerDir = gExeDir + "\\kernels\\enhancer";

    BenchReport rep;
    rep.osBuild = GetWindowsVersionString();
    rep.warmup = warmup; rep.passes = passes;

    ComPtr<IDXGIFactory6> fac;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) { printf("ERROR: CreateDXGIFactory1 failed\n"); return 1; }
    ComPtr<IDXGIAdapter1> ad;
    if (FAILED(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)))) { printf("ERROR: No DXGI adapter found\n"); return 1; }
    DXGI_ADAPTER_DESC1 desc{};
    ad->GetDesc1(&desc);
    rep.gpuName = WideToUtf8(desc.Description);
    rep.vendorId = desc.VendorId;
    rep.deviceId = desc.DeviceId;
    rep.subSysId = desc.SubSysId;
    rep.revision = desc.Revision;
    rep.vramMb = desc.DedicatedVideoMemory / (1024ull * 1024ull);
    rep.driverVersion = GetDriverVersionString(ad.Get());

    Gpu g;
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g.dev)))) { printf("ERROR: D3D12CreateDevice failed\n"); return 2; }

    D3D12_FEATURE_DATA_SHADER_MODEL sm{};
    sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6A;
    HRESULT hs = g.dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    if (FAILED(hs)) {
        sm.HighestShaderModel = (D3D_SHADER_MODEL)0x68;
        hs = g.dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    }
    rep.smHr = (uint32_t)hs;
    rep.highestSm = SUCCEEDED(hs) ? (uint32_t)sm.HighestShaderModel : 0u;

    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    HRESULT hl = g.dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof(la));
    rep.linalgHr = (uint32_t)hl;
    rep.linalgTier = SUCCEEDED(hl) ? (uint32_t)la.LinearAlgebraTier : 0u;

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
    if (SUCCEEDED(g.dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)))) {
        rep.waveOps = opt1.WaveOps != FALSE;
        rep.waveLaneMin = opt1.WaveLaneCountMin;
        rep.waveLaneMax = opt1.WaveLaneCountMax;
        rep.totalLaneCount = opt1.TotalLaneCount;
    }
    rep.groupsharedLimitBytes = 32768u;
    rep.groupsharedNote = (rep.vendorId == 0x1002) ? "AMD compute default 32768 B" : "D3D12 compute default 32768 B";

    const bool hasSm610 = SUCCEEDED(hs) && rep.highestSm >= 0x6Au && SUCCEEDED(hl) && rep.linalgTier > 0 && !forceCs62;

    uint32_t vendor = rep.vendorId;
    if (vendorOverride == "amd") vendor = 0x1002;
    else if (vendorOverride == "nvidia" || vendorOverride == "nv") vendor = 0x10DE;
    else if (vendorOverride == "intel") vendor = 0x8086;
    rep.vendorVariant = (vendor == 0x10DE) ? "NVIDIA" : (vendor == 0x1002) ? "AMD" : (vendor == 0x8086) ? "Intel" : "Other";

    printf("[OpenNR_Bench] GPU: %s (%s:%s, %llu MB VRAM)\n", rep.gpuName.c_str(), Hex16(rep.vendorId).c_str(), Hex16(rep.deviceId).c_str(), (unsigned long long)rep.vramMb);
    printf("[OpenNR_Bench] Driver: %s | Windows: %s | SM: %s | LinAlg tier %u | variant %s | %s\n",
           rep.driverVersion.c_str(), rep.osBuild.c_str(), Hex16(rep.highestSm).c_str(), rep.linalgTier,
           rep.vendorVariant.c_str(), hasSm610 ? "SM 6.10" : "cs_6_2 fallback");

    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.q));
    g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence));
    g.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.ca));
    g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.ca.Get(), nullptr, IID_PPV_ARGS(&g.cl));
    g.cl->Close();
    g.q->GetTimestampFrequency(&g.tsFreq);
    D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 };
    g.dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&g.qh));
    g.tsRb = MakeBuf(g.dev.Get(), 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    {
        D3D12_DESCRIPTOR_RANGE rg[2] = {};
        rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 3;
        rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].OffsetInDescriptorsFromTableStart = 3;
        D3D12_ROOT_PARAMETER rp[2] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
        ComPtr<ID3DBlob> sig, er;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er)) ||
            FAILED(g.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g.rsDiff)))) {
            printf("ERROR: diffuser root signature failed\n"); return 3;
        }
    }
    {
        D3D12_DESCRIPTOR_RANGE rg[2] = {};
        rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 1;
        rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 2; rg[1].OffsetInDescriptorsFromTableStart = 1;
        D3D12_ROOT_PARAMETER rp{};
        rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp.DescriptorTable.NumDescriptorRanges = 2; rp.DescriptorTable.pDescriptorRanges = rg;
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 1; rsd.pParameters = &rp;
        ComPtr<ID3DBlob> sig, er;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er)) ||
            FAILED(g.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g.rsEnh)))) {
            printf("ERROR: enhancer root signature failed\n"); return 3;
        }
    }
    {
        // Same constants, t0-t2 and u0-u4 layout; add t3 for the synthetic focal plan.
        D3D12_DESCRIPTOR_RANGE rg[3] = {};
        rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 3;
        rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].OffsetInDescriptorsFromTableStart = 3;
        rg[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[2].NumDescriptors = 1; rg[2].BaseShaderRegister = 3;
        D3D12_ROOT_PARAMETER rp[3] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
        rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = { 1, &rg[2] };
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 3; rsd.pParameters = rp;
        ComPtr<ID3DBlob> sig, er;
        if (SUCCEEDED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er)))
            g.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g.rsFocal));
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 17; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    g.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.heapDiff));
    hd.NumDescriptors = 3;
    g.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.heapEnh));
    g.inc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    Shaders sh;
    sh.sm610 = hasSm610;
    sh.vendor = vendor;
    sh.vendorName = rep.vendorVariant;
    sh.dir = csoDir;
    sh.enhKernels = kerDir;
    // Query native wave-scope Linear Algebra matrix shapes & probe our exact shader shapes
    if (SUCCEEDED(hl) && rep.linalgTier > 0) {
        auto dtName = [](D3D12_LINEAR_ALGEBRA_DATATYPE t) -> const char* {
            switch (t) {
                case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8: return "I8";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8: return "U8";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16: return "I16";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16: return "U16";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32: return "I32";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32: return "U32";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16: return "F16";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32: return "F32";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16: return "BF16";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN: return "F8E4M3";
                case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2: return "F8E5M2";
                default: return "OTHER";
            }
        };
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION en{};
        en.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
        HRESULT he = g.dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &en, sizeof(en));
        if (SUCCEEDED(he) && en.NumEntries > 0) {
            std::vector<D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_ENUMERATION_ENTRY> entries(en.NumEntries);
            en.WaveMatrixMultiply = entries.data();
            if (SUCCEEDED(g.dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &en, sizeof(en)))) {
                printf("[OpenNR_Bench] Native LinAlg wave shapes (%u):\n", en.NumEntries);
                for (UINT i = 0; i < en.NumEntries; i++) {
                    const auto& x = entries[i];
                    char b[160];
                    snprintf(b, sizeof(b), "%s*%s->%s M%u K%u N%u wave %u..%u flags=0x%X",
                             dtName(x.MatrixAComponentType), dtName(x.MatrixBComponentType), dtName(x.AccumulatorComponentType),
                             x.Shape.M, x.Shape.K, x.Shape.N, x.MinWaveSize, x.MaxWaveSize, (unsigned)x.SupportFlags);
                    rep.linalgWaveShapes.push_back(b);
                    printf("  %s\n", b);
                }
            }
        } else {
            char b[96];
            snprintf(b, sizeof(b), "enum query hr=0x%08X entries=%u", (unsigned)he, en.NumEntries);
            rep.linalgWaveShapes.push_back(b);
        }
        struct Probe { const char* label; UINT wave; D3D12_LINEAR_ALGEBRA_DATATYPE a, b, c; UINT M, K, N; };
        const Probe probes[] = {
            { "F16_8x16x16_w16",  16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 8, 16, 16 },
            { "F16_8x16x16_w32",  32, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 8, 16, 16 },
            { "F16_16x16x16_w32", 32, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 16, 16, 16 },
            { "I8_8x32x16_w16",   16, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,  8, 32, 16 },
            { "I8_8x32x16_w32",   32, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,  8, 32, 16 },
            { "I8_16x32x16_w32",  32, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,  16, 32, 16 },
            { "I8_16x16x32_w32",  32, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,  16, 16, 32 },
            { "I8_32x32x32_w32",  32, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,   D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,  32, 32, 32 },
        };
        for (const auto& pr : probes) {
            D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT q{};
            q.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
            q.WaveMatrixMultiply.Inputs.WaveSize = pr.wave;
            q.WaveMatrixMultiply.Inputs.MatrixAComponentType = pr.a;
            q.WaveMatrixMultiply.Inputs.MatrixBComponentType = pr.b;
            q.WaveMatrixMultiply.Inputs.AccumulatorComponentType = pr.c;
            q.WaveMatrixMultiply.Shape = { pr.M, pr.K, pr.N };
            HRESULT hq = g.dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &q, sizeof(q));
            char b[128];
            snprintf(b, sizeof(b), "%s: hr=0x%08X flags=0x%X (%s)", pr.label, (unsigned)hq,
                     (unsigned)q.WaveMatrixMultiply.SupportFlags,
                     (SUCCEEDED(hq) && (q.WaveMatrixMultiply.SupportFlags & D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED)) ? "SUPPORTED" : "NOT_SUPPORTED");
            rep.linalgShapeProbes.push_back(b);
            printf("[OpenNR_Bench] Probe %s\n", b);
        }
    }

    std::string capLog;
    if (sh.sm610) sh.caps = QueryLinAlgShapeCaps(g.dev.Get(), capLog);
    // Default selection mirrors the plugin exactly, including its own capability query.
    const LinAlgShapeCaps pluginCaps = sh.caps;
    // A/B legality also uses the bench's direct probes with the SDK structures, which can
    // report additional shapes that the driver supports but does not enumerate as native.
    if (sh.sm610) {
        for (const auto& pr : rep.linalgShapeProbes) {
            if (pr.find("(SUPPORTED)") == std::string::npos) continue;
            auto is = [&](const char* label) { return pr.rfind(std::string(label) + ":", 0) == 0; };
            if (is("F16_8x16x16_w16") || is("F16_8x16x16_w32")) sh.caps.f16_8x16x16 = true;
            if (is("F16_16x16x16_w32")) sh.caps.f16_16x16x16 = true;
            if (is("I8_8x32x16_w16") || is("I8_8x32x16_w32")) sh.caps.i8_8x32x16 = true;
            if (is("I8_16x32x16_w32")) sh.caps.i8_16x32x16 = true;
            if (is("I8_32x32x32_w32")) sh.caps.i8_32x32x32 = true;
            sh.caps.probed = true;
        }
    }
    LinAlgShapeCaps pluginPlanCaps = pluginCaps;
    if (test5090 && sh.sm610) {
        pluginPlanCaps.probed = true;
        pluginPlanCaps.f16_8x16x16 = false;
        pluginPlanCaps.i8_8x32x16 = false;
        sh.caps.probed = true;
        sh.caps.f16_8x16x16 = false;
        sh.caps.i8_8x32x16 = false;
        sh.vendor = 0x10DE;
        sh.simulated5090 = true;
        rep.vendorVariant = "NVIDIA (diagnostic simulation)";
        printf("[OpenNR_Bench] DIAGNOSTIC: NVIDIA selection with M=8 LinAlg shapes disabled, as on RTX 5090\n");
    }
    sh.plan = SelectDiffuserShaderPlan(sh.vendor, pluginPlanCaps, true);
    if (forcePortable) {
        sh.plan = DiffuserShaderPlan{};
        sh.plan.preferPortableF16 = true;
        sh.plan.preferPortableI8 = true;
    }
    sh.preferPortable = sh.plan.preferPortableF16; // FP16 Enhancer shaders use the plugin's F16 gate
    sh.forcePortableFocal = forcePortable;
    printf("[OpenNR_Bench] Plugin shader gates: portable FP16=%s, portable INT8=%s\n",
           sh.plan.preferPortableF16 ? "yes" : "no", sh.plan.preferPortableI8 ? "yes" : "no");
    std::string err;
    if (!InitShaders(g, sh, rep.psoErrors, err)) { printf("ERROR: %s\n", err.c_str()); return 4; }
    rep.selectedVariant = sh.linName + ", " + sh.convName + ", " + sh.attnF16Name + (sh.attnI8Name.empty() ? "" : ", " + sh.attnI8Name);
    if (EnsureFocalShaders(g, sh)) { rep.focalShader = sh.focalName; rep.focalNote = sh.focalReason; }
    else { rep.focalShader = ""; rep.focalNote = sh.focalReason; }
    printf("[OpenNR_Bench] OpenNR_Bench 3.4.0 - synthetic per-element benchmark, no arguments needed\n");
    printf("[OpenNR_Bench] Selected shaders: %s | focal attention: %s\n", rep.selectedVariant.c_str(),
           rep.focalShader.empty() ? "unavailable" : rep.focalShader.c_str());
    fflush(stdout);

    Peaks pk = PeaksFor(rep.gpuName);

    WarmupGpuClocks(g, sh);

    std::vector<GemmCase> gemms = {
        { "w8a8_qkv_img", 4080, 9216, 3072, false, 10 },
        { "w8a8_out_img", 4080, 3072, 3072, false, 7 },
        { "w8a8_ff_in", 4080, 18432, 3072, false, 9 },
        { "w8a8_ff_out", 4080, 3072, 9216, false, 8 },
        { "w8a8_qkv_txt", 512, 9216, 3072, false, 5 },
        { "w8a8_qkv_mlp", 1792, 27648, 3072, false, 8 },
        { "w8a8_to_out", 4592, 3072, 12288, false, 8 },
        { "w8a8_mlp4608_ff_in", 4080, 9216, 3072, false, 6 },
        { "w8a8_mlp4608_ff_out", 4080, 3072, 4608, false, 5 },
        { "w8a8_mlp4608_qkv_mlp", 1792, 18432, 3072, false, 5 },
        { "w8a8_mlp4608_to_out", 4592, 3072, 7680, false, 5 },
        { "w4a8_qkv_img", 4080, 9216, 3072, true, 7 },
        { "w4a8_ff_in", 4080, 18432, 3072, true, 6 },
        { "w4a8_to_out", 4592, 3072, 12288, true, 6 },
    };
    for (const auto& gc : gemms) {
        ElementRow e;
        printf("[OpenNR_Bench] %s\n", gc.name);
        RunGemm(g, sh, gc, pk, warmup, passes, e);
        rep.elements.push_back(e);
        PrintElemProgress(e);
    }
    {
        ElementRow e; printf("[OpenNR_Bench] flash_attn_fp16\n");
        RunAttnFp16(g, sh, pk, warmup, passes, e); rep.elements.push_back(e);
        PrintElemProgress(e);
    }
    RunAttentionComparison(g, sh, pk, warmup, passes, "540p", 34, 60, rep.elements);
    RunAttentionComparison(g, sh, pk, warmup, passes, "720p", 45, 80, rep.elements);
    RunAttentionComparison(g, sh, pk, warmup, passes, "1080p", 68, 120, rep.elements);
    {
        ElementRow e; printf("[OpenNR_Bench] qknorm_rope\n");
        RunQkNorm(g, sh, pk, warmup, passes, e); rep.elements.push_back(e);
        PrintElemProgress(e);
    }
    {
        ElementRow e; printf("[OpenNR_Bench] quant_a\n");
        RunQuantA(g, sh, pk, warmup, passes, e); rep.elements.push_back(e);
        PrintElemProgress(e);
    }
    {
        ElementRow e; printf("[OpenNR_Bench] swiglu\n");
        RunSwiglu(g, sh, pk, "swiglu", 9216, warmup, passes, e); rep.elements.push_back(e);
        PrintElemProgress(e);
    }
    {
        ElementRow e; printf("[OpenNR_Bench] swiglu_mlp4608\n");
        RunSwiglu(g, sh, pk, "swiglu_mlp4608", 4608, warmup, passes, e); rep.elements.push_back(e);
        PrintElemProgress(e);
    }

    std::vector<ConvCase> convs = {
        { "Diffuser VAE encoder", "enc_d0_3x3_s1", 128, 128, 544, 960, 1, 3, false, true, false, false, 6 },
        { "Diffuser VAE encoder", "enc_d0_3x3_s2", 128, 128, 544, 960, 2, 3, true, true, false, false, 5 },
        { "Diffuser VAE encoder", "enc_d1_3x3_s1", 256, 256, 272, 480, 1, 3, false, true, false, false, 5 },
        { "Diffuser VAE encoder", "enc_d1_3x3_s2", 256, 256, 272, 480, 2, 3, true, true, false, false, 4 },
        { "Diffuser VAE encoder", "enc_d2_3x3_s1", 512, 512, 136, 240, 1, 3, false, true, false, false, 5 },
        { "Diffuser VAE encoder", "enc_d2_3x3_s2", 512, 512, 136, 240, 2, 3, true, true, false, false, 4 },
        { "Diffuser VAE encoder", "enc_mid_3x3_s1", 512, 512, 68, 120, 1, 3, false, true, false, false, 4 },
        { "Diffuser VAE encoder", "enc_gn32_silu_conv", 128, 128, 544, 960, 1, 3, false, true, true, false, 6 },
        { "TAEF2 decoder", "taef_dec1_3x3", 32, 64, 68, 120, 1, 3, false, false, false, true, 4 },
        { "TAEF2 decoder", "taef_dec7_3x3", 64, 64, 136, 240, 1, 3, false, false, false, true, 3 },
        { "TAEF2 decoder", "taef_dec12_3x3", 64, 64, 272, 480, 1, 3, false, false, false, true, 3 },
        { "TAEF2 decoder", "taef_dec17_3x3", 64, 64, 544, 960, 1, 3, false, false, false, true, 4 },
    };
    for (const auto& cc : convs) {
        ElementRow e;
        printf("[OpenNR_Bench] %s\n", cc.name);
        RunConv(g, sh, cc, pk, warmup, passes, e);
        rep.elements.push_back(e);
        PrintElemProgress(e);
    }
    {
        ElementRow e; printf("[OpenNR_Bench] vae_mid_attn\n");
        RunVaeAttn(g, sh, pk, warmup, passes, e); rep.elements.push_back(e);
        PrintElemProgress(e);
    }

    auto R = [](uint32_t inOff, uint32_t outOff, uint32_t wOff, uint32_t bOff,
                uint32_t inRow, uint32_t inPix, uint32_t outRow, uint32_t outPix,
                uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W, uint32_t stride, uint32_t taps,
                bool haloIn, bool haloOut) {
        EnhConvSpec s;
        s.inOff = inOff; s.outOff = outOff; s.wOff = wOff; s.bOff = bOff;
        s.inRowStride = inRow; s.inPixStride = inPix; s.outRowStride = outRow; s.outPixStride = outPix;
        s.Cin = Cin; s.Cout = Cout; s.H = H; s.W = W; s.stride = stride; s.taps = taps;
        s.haloIn = haloIn; s.haloOut = haloOut; s.gelu = true;
        return s;
    };
    std::vector<EnhCase> enhCases = {
        { "E0.0_3x3", "01_E0_0_linalg.cso", "01_E0_0_plain.cso", 16320, 32640,
          R(0, 67039488, 0, 4608, 61504, 32, 61504, 32, 16, 16, 1088, 1920, 1, 9, true, true), 6 },
        { "E1.0_3x3_s2", "03_E1_0_linalg.cso", "03_E1_0_plain.cso", 16320, 16320,
          R(0, 67039488, 9728, 18944, 61504, 32, 61568, 64, 16, 32, 544, 960, 2, 9, true, true), 5 },
        { "E2.0_3x3_s2", "06_E2_0_linalg.cso", "06_E2_0_plain.cso", 4080, 6120,
          R(167695104, 67039488, 57344, 84992, 61568, 64, 46272, 96, 32, 48, 272, 480, 2, 9, true, true), 4 },
        { "E3.0_3x3_s2", "11_E3_0_linalg.cso", "11_E3_0_plain.cso", 1020, 2040,
          R(92396800, 71217408, 174080, 229376, 46272, 96, 30976, 128, 48, 64, 136, 240, 2, 9, true, true), 4 },
        { "B.0.p1_1x1", "16_B_0_p1_linalg.cso", "16_B_0_p1_plain.cso", 765, 3060,
          R(71217408, 72784128, 562176, 635904, 23040, 192, 92160, 768, 96, 384, 68, 120, 1, 1, false, false), 5 },
        { "D0.a_3x3", "41_D0_a_linalg.cso", "41_D0_a_plain.cso", 16320, 32640,
          R(201311232, 0, 1392896, 1397504, 61504, 32, 61504, 32, 16, 16, 1088, 1920, 1, 9, true, true), 4 },
    };
    for (const auto& rc : enhCases) {
        ElementRow e;
        printf("[OpenNR_Bench] OpenNR Enhancer %s\n", rc.name);
        RunEnh(g, sh, rc, pk, warmup, passes, rep.psoErrors, e);
        rep.elements.push_back(e);
        PrintElemProgress(e);
    }

    NvWinners nvWin{};
    std::string nvAbTxt = RunNvAbSuite(g, sh, nvWin);
    std::string nvPlanTxt = RunSyntheticPlan(g, sh, nvWin, false);
    nvPlanTxt += RunSyntheticPlan(g, sh, nvWin, true);

    fs::create_directories(outDir);
    fs::path jsonPath = fs::absolute(fs::path(outDir) / "report.json");
    fs::path txtPath = fs::absolute(fs::path(outDir) / "report.txt");
    std::string tail;
    {
        std::ostringstream t;
        int pass = 0, fail = 0, skip = 0;
        for (const auto& e : rep.elements) {
            if (e.status == "skipped") skip++;
            else if (e.status == "ok" && e.pass) pass++;
            else fail++;
        }
        t << "\n=== Final summary for this GPU ===\n";
        t << "OpenNR_Bench " << rep.toolVersion << " | " << rep.gpuName << " | driver " << rep.driverVersion
          << " | Windows " << rep.osBuild << " | vendor " << rep.vendorVariant << " | LinAlg tier " << rep.linalgTier << "\n";
        {
            std::string convDefault = sh.convName;
            if (sh.sm610 && sh.vendor == 0x8086 && sh.plan.preferIntelFastConv &&
                fs::exists(Cso(sh, "cso", "conv2d_sm610_fp16_64x16_directb.cso")))
                convDefault += " (+ encoder: conv2d_sm610_fp16_64x16_directb.cso)";
            std::string enhDefault = !sh.sm610 ? "cso_cs62" : (sh.preferPortable ? "cso_m16" : "cso");
            auto display = [&](const std::string& n, bool fb) -> std::string {
                if (n.empty()) return "unavailable";
                return fb ? "cso_cs62/" + n : n;
            };
            struct Row { std::string cat, def; };
            const std::vector<Row> rows = {
                { "W8A8 GEMM", display(sh.linName, sh.linFallback) },
                { "W4A8 GEMM", display(sh.linW4Name, sh.w4Fallback) },
                { "INT8 attention", sh.attnI8 ? sh.attnI8Name : std::string("unavailable (FP16 path)") },
                { "FP16 attention", display(sh.attnF16Name, sh.attnF16Fallback) },
                { "Focal attention", rep.focalShader.empty() ? std::string("unavailable") : rep.focalShader },
                { "Conv2D", display(convDefault, sh.convFallback) },
                { "VAE mid attention", display(sh.vaeName, sh.vaeFallback) },
                { "SwiGLU", display("elem_ops.cso", !sh.sm610) },
                { "Enhancer", enhDefault == "cso_m16" ? "kernels/enhancer/cso_m16" : (enhDefault == "cso" ? "kernels/enhancer/cso" : "kernels/enhancer/cso_cs62") },
            };
            t << "\nShader selection per category (A/B best = fastest correct measured variant, geometric mean over that category's A/B cases):\n";
            if (sh.forcePortableFocal || !sh.sm610)
                t << "Diagnostic or fallback run: the first shader column below is the set used in this run.\n";
            if (sh.simulated5090)
                t << "DIAGNOSTIC run: NVIDIA selection simulated with M=8 LinAlg shapes disabled; this is not an actual RTX 5090 run.\n";
            char hdr[256];
            snprintf(hdr, sizeof(hdr), "%-19s | %s\n", "Category", "plugin default -> A/B best");
            t << hdr;
            for (const auto& row : rows) {
                std::string best;
                auto it = nvWin.measured.find(row.cat);
                if (it != nvWin.measured.end()) {
                    double bestScore = 1e300;
                    for (const auto& v : it->second.scores) {
                        if (v.second.second != it->second.groups) continue;
                        const double avg = v.second.first / std::max(1, v.second.second);
                        if (avg < bestScore) { bestScore = avg; best = v.first; }
                    }
                    auto pi = row.cat == "Conv2D" ? row.def.find(" (+ encoder") : std::string::npos;
                    const std::string raw = pi == std::string::npos ? row.def : row.def.substr(0, pi);
                    auto di = it->second.scores.find(raw);
                    if (!best.empty() && di != it->second.scores.end() && di->second.second == it->second.groups) {
                        const double defAvg = di->second.first / std::max(1, di->second.second);
                        char sp[64];
                        snprintf(sp, sizeof(sp), " (%.2fx vs plugin default)", std::exp(defAvg - bestScore));
                        best += sp;
                    }
                }
                if (best.empty()) best = "no A/B measurement";
                char left[64];
                snprintf(left, sizeof(left), "%-19s | ", row.cat.c_str());
                t << left << "plugin default: " << row.def << " | A/B best: " << best << "\n";
            }
            t << "The accepted A/B winner set below keeps the plugin default unless a candidate is clearly faster.\n\n";
        }
        t << "Default shaders: W8A8=" << sh.linName << ", W4A8=" << sh.linW4Name << ", AttnFP16=" << sh.attnF16Name
          << ", AttnI8=" << (sh.attnI8Name.empty() ? std::string("none") : sh.attnI8Name) << ", Conv=" << sh.convName
          << ", Focal=" << (rep.focalShader.empty() ? std::string("unavailable") : rep.focalShader) << "\n";
        t << "Best from A/B suite: W8A8=" << nvWin.w8a8Cso << ", W4A8=" << nvWin.w4a8Cso << ", AttnI8=" << nvWin.attnI8Cso
          << ", Conv2D=" << nvWin.convCso << ", SwiGLU=" << nvWin.swigluCso
          << ", Focal=" << (nvWin.focalCso.empty() ? std::string("unavailable") : nvWin.focalCso) << "\n";
        t << "Correctness: " << pass << " pass, " << fail << " fail/error, " << skip << " skipped\n";
        t << "Please send the complete report file " << txtPath.filename().string()
          << " from the folder next to OpenNR_Bench.exe (or this whole console output) back to the OpenNR team.\n";
        t << "You can also answer Y to the GitHub issue prompt, which opens a pre-filled issue at https://github.com/"
          << repo << "/issues.\n";
        tail = t.str();
    }
    std::string jsonStr = BuildFullReportJson(rep);
    std::string txtStr = BuildReportTxt(rep) + nvAbTxt + nvPlanTxt + tail;
    { std::ofstream f(jsonPath, std::ios::binary); f << jsonStr; }
    { std::ofstream f(txtPath, std::ios::binary); f << txtStr; }
    printf("\n%s\n", txtStr.c_str());
    printf("Saved JSON report: %s\n", jsonPath.string().c_str());
    printf("Saved text report: %s\n", txtPath.string().c_str());

    if (!noSubmit && _isatty(_fileno(stdin))) {
        printf("\nSubmit report as GitHub issue to %s? [Y/n] ", repo.c_str());
        fflush(stdout);
        std::string line;
        if (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == 'y' || line[0] == 'Y') {
                bool trunc = false;
                std::string url = BuildIssueUrl(rep, repo, &trunc);
                printf("Opening browser (%zu chars%s)...\n", url.size(), trunc ? ", compact element table truncated" : "");
                ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            }
        }
    }
    CloseHandle(g.ev);
    return 0;
}
