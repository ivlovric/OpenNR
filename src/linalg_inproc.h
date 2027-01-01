// [inproc-linalg 2026-12-18] Pure DX12 in-process .linalg runtime for OpenNR.dll
// Supports both enhancer .linalg models (plan_linalg.txt + cso\ with SM 6.10 Cooperative Vectors,
// automatic fallback to plan_plain.txt + cso_cs62\ standard HLSL cs_6_2) and the 1-step neural
// diffuser (type=flux2_diffuser via diffuser_engine.h, lazy-loaded ONLY when selected).
// Runs directly on the unwrapped native ID3D12Device (no OpenNR_LinAlgHost.exe, no shared handles,
// zero ONNX / PyTorch runtime dependency).
#pragma once
#include <map>
#include <set>
#include <mutex>
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include "linalg_notice.h"   // [linalg-notice] UI slow-mode notice decision
#include <cstring>
#include <fstream>
#include <sstream>
#include <algorithm>
#include "real_gpu_vendor.h"
#include "diffuser_engine.h"
#include "vrg_pre.h"
#include "vrg_conv1.h"
#include "vrg_conv2.h"
#include "vrg_apply.h"
#include "vrg_hph.h"
#include "vrg_hpv.h"

namespace inproc_linalg {

using Microsoft::WRL::ComPtr;

struct Op {
    std::string name, kind, cso;
    UINT groups = 0;
    double macs = 0;
    ComPtr<ID3D12PipelineState> pso;
};

struct InSlot {
    std::string name;
    UINT64 off = 0, bytes = 0;
};

struct Net {
    std::wstring path;
    std::string planDir, tag;
    UINT64 arenaB = 0, ioB = 0, outOff = 0, outB = 0;
    UINT zeroGroups = 0;
    std::string zeroCso;
    struct ResMode {
        bool loaded = false;
        UINT64 arenaB = 0, outOff = 0, outB = 0;
        UINT zeroGroups = 0;
        std::string zeroCso;
        std::vector<Op> ops;
        ComPtr<ID3D12PipelineState> zpso;
    };
    ResMode resModes[4];   // [matchres] 3 = Match Input (1:1)
    int curResMode = 0;
    bool resFallbackWarned[4] = { false, false, false, false };
    bool matchCapable = false;
    int baseW = 0, baseH = 0;
    std::vector<InSlot> baseIns;
    UINT64 baseRgbOff = 0, baseDepOff = 0, baseVoxOff = 0, baseVoxB = 0, baseStrOff = 0;

    std::vector<Op> ops;
    std::vector<InSlot> ins;
    int W = 0, H = 0, voxC = 9;
    ComPtr<ID3D12Resource> arena, io, wbuf, one, ts;
    ComPtr<ID3D12DescriptorHeap> heap;
    ComPtr<ID3D12PipelineState> zpso;
    ComPtr<ID3D12QueryHeap> qh;
    int nL = 0;
    uint64_t runs = 0;
    bool usedSm610 = false;
    bool isDiffuser = false;
    bool isDiffuserHist = false;
    std::unique_ptr<DiffuserEngine> diff;
    bool hasVoxRgbGate = false;
    UINT64 rgbOff = 0, depOff = 0, voxOff = 0, voxB = 0, strOff = 0;
    ComPtr<ID3D12Resource> voxOrig, voxZero, vrgVox8, vrgFeat, vrgW;
    ComPtr<ID3D12DescriptorHeap> vrgHeap;
    float lastVrgMs = 0.0f;

    void DetachAll() {
        for (auto& o : ops) o.pso.Detach();
        for (int i = 0; i < 4; i++) {
            for (auto& o : resModes[i].ops) o.pso.Detach();
            resModes[i].zpso.Detach();
        }
        arena.Detach(); io.Detach(); wbuf.Detach(); one.Detach(); ts.Detach();
        heap.Detach(); zpso.Detach(); qh.Detach();
        voxOrig.Detach(); voxZero.Detach(); vrgVox8.Detach(); vrgFeat.Detach(); vrgW.Detach(); vrgHeap.Detach();
        if (diff) {
            diff->rs.Detach(); diff->heap.Detach();
            diff->psoLin.Detach(); diff->psoLn.Detach(); diff->psoQk.Detach();
            diff->psoAttn.Detach(); diff->psoElem.Detach(); diff->psoDitIo.Detach();
            diff->psoConv.Detach(); diff->psoPrePost.Detach();
            diff->w0.Detach(); diff->w1.Detach(); diff->wa.Detach();
            for (int i = 0; i < 5; i++) diff->b[i].Detach();
        }
    }
};

struct State {
    ComPtr<ID3D12Device> dev;
    ComPtr<IDXGIAdapter3> ad;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12Fence> f;
    uint64_t fv = 0;
    HANDLE ev = nullptr;
    ComPtr<ID3D12RootSignature> rs, vrgRs;
    ComPtr<ID3D12PipelineState> vrgPsoPre, vrgPsoConv1, vrgPsoConv2, vrgPsoApply, vrgPsoHpH, vrgPsoHpV;
    ComPtr<ID3D12CommandAllocator> ca;
    ComPtr<ID3D12GraphicsCommandList> cl;
    UINT64 tsFreq = 1;
    bool hasSm610 = false;
    bool initialized = false;
    unsigned laTier = 0;     // [linalg-notice] LinearAlgebraTier from the last query
    bool laKnown = false;    // [linalg-notice] query done
    LinAlgShapeCaps shapeCaps{};
    std::unique_ptr<Net> net;

    void ResetAll() {
        if (q && f && ev && dev && dev->GetDeviceRemovedReason() == S_OK) {
            const uint64_t v = ++fv;
            if (SUCCEEDED(q->Signal(f.Get(), v)) && f->GetCompletedValue() < v) {
                f->SetEventOnCompletion(v, ev);
                WaitForSingleObject(ev, 5000);
            }
        }
        net.reset();
        vrgPsoPre.Reset(); vrgPsoConv1.Reset(); vrgPsoConv2.Reset(); vrgPsoApply.Reset(); vrgPsoHpH.Reset(); vrgPsoHpV.Reset(); vrgRs.Reset();
        cl.Reset(); ca.Reset(); rs.Reset(); f.Reset(); q.Reset(); ad.Reset(); dev.Reset();
        if (ev) { CloseHandle(ev); ev = nullptr; }
        fv = 0; tsFreq = 1; hasSm610 = false; initialized = false;
        laTier = 0; laKnown = false; shapeCaps = {};
    }

    void DetachAll() {
        if (net) net->DetachAll();
        vrgPsoPre.Detach(); vrgPsoConv1.Detach(); vrgPsoConv2.Detach(); vrgPsoApply.Detach(); vrgPsoHpH.Detach(); vrgPsoHpV.Detach(); vrgRs.Detach();
        cl.Detach(); ca.Detach(); rs.Detach(); f.Detach(); q.Detach(); ad.Detach(); dev.Detach();
        ev = nullptr;
        initialized = false;
    }
};

static State g_st;

static std::mutex g_diffCapsMx;
static std::map<ID3D12Device*, bool> g_diffDeviceCaps;
static std::set<std::wstring> g_diffUnsupported;

static bool SupportsDiffuser(bool forceHlsl, HRESULT hs, const D3D12_FEATURE_DATA_SHADER_MODEL& sm,
                             HRESULT hl, const D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT& la) {
    return !forceHlsl && SUCCEEDED(hs) && sm.HighestShaderModel >= (D3D_SHADER_MODEL)0x6A &&
           SUCCEEDED(hl) && la.LinearAlgebraTier > 0;
}

static bool QueryDiffuserDevice(ID3D12Device* dev) {
    if (!dev) return false;
    D3D12_FEATURE_DATA_SHADER_MODEL sm{};
    sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6A;
    const HRESULT hs = dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    const HRESULT hl = dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof la);
    char fenv[8] = {};
    const bool forceHlsl = GetEnvironmentVariableA("OPENNR_FORCE_HLSL", fenv, sizeof fenv) > 0 && fenv[0] == '1';
    return SupportsDiffuser(forceHlsl, hs, sm, hl, la);
}

static bool DeviceSupportsDiffuser(ID3D12Device* dev, bool cached = true) {
    if (!dev) return false;
    std::lock_guard<std::mutex> l(g_diffCapsMx);
    auto it = g_diffDeviceCaps.find(dev);
    if (cached && it != g_diffDeviceCaps.end()) return it->second;
    const bool ok = QueryDiffuserDevice(dev);
    g_diffDeviceCaps[dev] = ok;
    return ok;
}

static void SetDiffuserUnsupported(const std::wstring& path, bool unsupported) {
    std::lock_guard<std::mutex> l(g_diffCapsMx);
    if (unsupported) g_diffUnsupported.insert(path); else g_diffUnsupported.erase(path);
}
static bool DiffuserShaderUnavailable(const std::wstring& path) {
    std::lock_guard<std::mutex> l(g_diffCapsMx);
    return g_diffUnsupported.count(path) != 0;
}
static void ClearDiffuserUnsupported() {
    std::lock_guard<std::mutex> l(g_diffCapsMx);
    g_diffUnsupported.clear();
}

static std::string U8(const std::wstring& w) {
    char a[1100];
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, a, sizeof a, nullptr, nullptr);
    return a;
}

static std::string Ver(const wchar_t* path) {
    DWORD h = 0, n = GetFileVersionInfoSizeW(path, &h);
    if (!n) return "?";
    std::vector<char> b(n);
    VS_FIXEDFILEINFO* fi = nullptr; UINT l = 0;
    if (!GetFileVersionInfoW(path, 0, n, b.data()) || !VerQueryValueW(b.data(), L"\\", (void**)&fi, &l) || !fi) return "?";
    char s[64];
    snprintf(s, sizeof s, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS));
    return s;
}

static std::string ModInfo(const wchar_t* name) {
    HMODULE m = GetModuleHandleW(name);
    if (!m) return "not loaded";
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(m, p, MAX_PATH);
    return U8(p) + " " + Ver(p);
}

static void AppendMsg(std::string& dst, const char* fmt, ...) {
    char b[1024];
    va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    if (!dst.empty()) dst += "; ";
    dst += b;
}

static bool WaitGpu() {
    if (!g_st.q || !g_st.f || !g_st.ev) return false;
    const uint64_t v = ++g_st.fv;
    if (FAILED(g_st.q->Signal(g_st.f.Get(), v))) return false;
    if (g_st.f->GetCompletedValue() >= v) return true;
    g_st.f->SetEventOnCompletion(v, g_st.ev);
    return WaitForSingleObject(g_st.ev, 10000) == WAIT_OBJECT_0;
}

static bool Submit() {
    if (FAILED(g_st.cl->Close())) return false;
    ID3D12CommandList* l[] = { g_st.cl.Get() };
    g_st.q->ExecuteCommandLists(1, l);
    const bool ok = WaitGpu();
    g_st.ca->Reset();
    g_st.cl->Reset(g_st.ca.Get(), nullptr);
    return ok;
}

static bool MkBuf(UINT64 sz, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& o, std::string& logOut) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht;
    D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
    const HRESULT hr = g_st.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &r, st, nullptr, IID_PPV_ARGS(&o));
    if (FAILED(hr)) {
        AppendMsg(logOut, "CreateCommittedResource %.1f MB (heap %d) failed hr 0x%08lx removed 0x%08lx",
            sz / 1048576.0, (int)ht, (unsigned long)hr, (unsigned long)g_st.dev->GetDeviceRemovedReason());
    }
    return SUCCEEDED(hr);
}

static bool RdFile(const std::string& p, std::vector<unsigned char>& o) {
    FILE* f = nullptr;
    if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
    _fseeki64(f, 0, SEEK_END);
    long long s = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    o.resize((size_t)s);
    const bool ok = fread(o.data(), 1, (size_t)s, f) == (size_t)s;
    fclose(f);
    return ok;
}

static std::map<std::string, std::string> ReadManifest(const std::wstring& p) {
    std::map<std::string, std::string> kv;
    std::ifstream f(p);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        auto e = line.find('=');
        if (e == std::string::npos) continue;
        kv[line.substr(0, e)] = line.substr(e + 1);
    }
    return kv;
}

static bool EnsureInit(ID3D12Device* natDev, std::string& logOut) {
    if (!natDev) { AppendMsg(logOut, "null native D3D12 device"); return false; }
    if (g_st.initialized && g_st.dev.Get() == natDev) return true;
    if (g_st.initialized) g_st.ResetAll();

    g_st.dev = natDev;
    {
        ComPtr<IDXGIFactory4> fac;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) {
            LUID l = natDev->GetAdapterLuid();
            ComPtr<IDXGIAdapter1> ad;
            if (SUCCEEDED(fac->EnumAdapterByLuid(l, IID_PPV_ARGS(&ad)))) ad.As(&g_st.ad);
        }
    }

    D3D12_FEATURE_DATA_SHADER_MODEL sm{};
    sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6A;
    const HRESULT hs = natDev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    const HRESULT hl = natDev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof la);
    char fenv[8] = {};
    const bool forceHlsl = GetEnvironmentVariableA("OPENNR_FORCE_HLSL", fenv, sizeof fenv) > 0 && fenv[0] == '1';
    g_st.laTier = SUCCEEDED(hl) ? (unsigned)la.LinearAlgebraTier : 0u; g_st.laKnown = true;   // [linalg-notice]
    g_st.hasSm610 = SupportsDiffuser(forceHlsl, hs, sm, hl, la);
    { std::lock_guard<std::mutex> l(g_diffCapsMx); g_diffDeviceCaps[natDev] = g_st.hasSm610; }
    std::string shapeLog;
    g_st.shapeCaps = g_st.hasSm610 ? QueryLinAlgShapeCaps(g_st.dev.Get(), shapeLog) : LinAlgShapeCaps{};
    uint32_t dxgiVid = 0, kmtVid = 0;
    if (g_st.ad) { DXGI_ADAPTER_DESC1 ad{}; if (SUCCEEDED(g_st.ad->GetDesc1(&ad))) dxgiVid = ad.VendorId; }
    bool kmtOk = QueryPhysicalAdapterVendorByLuid(g_st.dev->GetAdapterLuid(), kmtVid);
    uint32_t realVid = ResolveRealGpuVendor(dxgiVid, kmtVid, kmtOk);
    AppendMsg(logOut, "GPU vendor: dxgi=0x%04X (%s) physical=0x%04X (kmt=%d) -> real=0x%04X (%s); %s",
        dxgiVid, VendorNameFromId(dxgiVid), kmtVid, (int)kmtOk, realVid, VendorNameFromId(realVid),
        shapeLog.empty() ? "shapes=none" : shapeLog.c_str());

    AppendMsg(logOut, "inproc linalg init: D3D12Core %s; SM hr 0x%08lx highest 0x%X; LinAlg hr 0x%08lx tier 0x%X; mode=%s",
        ModInfo(L"D3D12Core.dll").c_str(), (unsigned long)hs, (unsigned)sm.HighestShaderModel,
        (unsigned long)hl, (unsigned)la.LinearAlgebraTier,
        g_st.hasSm610 ? "SM 6.10 CoopVec" : (forceHlsl ? "HLSL cs_6_2 (forced)" : "HLSL cs_6_2 fallback"));

    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    if (FAILED(natDev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g_st.q))) ||
        FAILED(natDev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_st.f)))) {
        AppendMsg(logOut, "queue/fence creation failed");
        g_st.ResetAll();
        return false;
    }
    g_st.q->SetName(L"OpenNR InProc LinAlg Queue");
    g_st.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_st.q->GetTimestampFrequency(&g_st.tsFreq);
    if (!g_st.ev ||
        FAILED(natDev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g_st.ca))) ||
        FAILED(natDev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_st.ca.Get(), nullptr, IID_PPV_ARGS(&g_st.cl)))) {
        AppendMsg(logOut, "command allocator/list creation failed");
        g_st.ResetAll();
        return false;
    }

    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 1;
    rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 2; rg[1].OffsetInDescriptorsFromTableStart = 1;
    D3D12_ROOT_PARAMETER rp{};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = 2; rp.DescriptorTable.pDescriptorRanges = rg;
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 1; rsd.pParameters = &rp;
    ComPtr<ID3DBlob> sig, er;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er)) ||
        FAILED(natDev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_st.rs)))) {
        AppendMsg(logOut, "root signature failed");
        g_st.ResetAll();
        return false;
    }

    g_st.initialized = true;
    return true;
}

static bool LoadNetInternal(const std::wstring& path, std::unique_ptr<Net>& out, std::string& logOut,
                            const std::function<bool()>& isCancelled = {}, bool* cancelledOut = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    auto kv = ReadManifest(path);
    if (kv.find("plan") == kv.end()) {
        AppendMsg(logOut, "%s: no plan= line", U8(path).c_str());
        return false;
    }
    std::string dir = U8(path);
    dir = dir.substr(0, dir.find_last_of("\\/") + 1);
    std::string pd = kv["plan"];
    if (!(pd.size() > 1 && pd[1] == ':')) pd = dir + pd;
    if (!pd.empty() && pd.back() != '\\') pd += "\\";

    auto N = std::make_unique<Net>();
    N->path = path; N->planDir = pd; N->tag = kv.count("tag") ? kv["tag"] : "?";

    if (kv.count("type") && (kv["type"] == "flux2_diffuser" || kv["type"] == "flux2_diffuser_hist")) {
        N->isDiffuser = true;
        N->isDiffuserHist = (kv["type"] == "flux2_diffuser_hist");
        if (!g_st.hasSm610) {
            AppendMsg(logOut, "diffuser disabled: SM 6.10 LinAlg is not available");
            return false;
        }
        if (DiffuserShaderUnavailable(path)) {
            AppendMsg(logOut, "diffuser disabled: SM 6.10 shaders are unavailable");
            return false;
        }
        N->W = 1920; N->H = 1080; N->voxC = 9;
        N->outB = 3ull * 1920ull * 1080ull * 4ull;
        N->diff = std::make_unique<DiffuserEngine>();
        if (g_st.ad) {
            DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
            if (SUCCEEDED(g_st.ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi))) {
                const UINT64 need = 3700ull << 20;
                const UINT64 freeB = vi.Budget > vi.CurrentUsage ? vi.Budget - vi.CurrentUsage : 0;
                if (need > freeB) {
                    AppendMsg(logOut, "not enough GPU memory for diffuser %s: needs ~%.0f MB, %.0f MB left of budget %.0f MB",
                        U8(path).c_str(), need / 1048576.0, freeB / 1048576.0, vi.Budget / 1048576.0);
                    return false;
                }
            }
        }
        std::string derr;
        if (!N->diff->Load(g_st.dev.Get(), g_st.q.Get(), g_st.ca.Get(), g_st.cl.Get(), g_st.f.Get(), g_st.fv, g_st.ev, pd, g_st.hasSm610, derr, isCancelled, cancelledOut)) {
            if (derr == kDiffuserSm610Required) SetDiffuserUnsupported(path, true);
            AppendMsg(logOut, "diffuser load failed (%s): %s", pd.c_str(), derr.c_str());
            return false;
        }
        if (N->isDiffuserHist && !N->diff->useHist) {
            AppendMsg(logOut, "diffuser load failed (%s): descriptor type=flux2_diffuser_hist requires use_hist 1 in plan", pd.c_str());
            return false;
        }
        N->usedSm610 = N->diff->useSm610;
        if (!MkBuf(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->ts, logOut)) return false;
        D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 };
        g_st.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&N->qh));
        AppendMsg(logOut, "loaded diffuser %s: %s (sm610=%d w8a8=%d flashBQ=%u), VRAM %.0f MB, %.0f ms",
            U8(path).c_str(), N->tag.c_str(), (int)N->usedSm610, (int)N->diff->useW8A8, N->diff->flashBQ, N->diff->TotalVramBytes() / 1048576.0,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        AppendMsg(logOut, "diffuser shaders: lin=%s attn_i8=%s conv=%s vendor=%s",
            N->diff->selectedLinCso.c_str(),
            N->diff->selectedAttnI8Cso.empty() ? "(fp16)" : N->diff->selectedAttnI8Cso.c_str(),
            N->diff->selectedConvCso.empty() ? "cso_cs62/conv2d.cso" : N->diff->selectedConvCso.c_str(),
            N->diff->activeVendorName.c_str());
        out = std::move(N);
        return true;
    }

    auto parsePlan = [&](const std::string& planFile) -> bool {
        N->ops.clear(); N->arenaB = N->ioB = N->outOff = N->outB = 0;
        N->zeroGroups = 0; N->zeroCso.clear(); N->nL = 0;
        std::ifstream f(pd + planFile);
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line); std::string k; ss >> k;
            if (k == "arena") ss >> N->arenaB;
            else if (k == "io") ss >> N->ioB;
            else if (k == "zero") ss >> N->zeroCso >> N->zeroGroups;
            else if (k == "output") ss >> N->outOff >> N->outB;
            else if (k == "op") { Op o; ss >> o.name >> o.kind >> o.cso >> o.groups >> o.macs; N->ops.push_back(o); }
        }
        return !N->ops.empty() && N->arenaB && N->ioB && N->outB;
    };

    bool useHlslFallback = !g_st.hasSm610;
    bool triedM16 = false;
    std::string csoSub = useHlslFallback ? "cso_cs62\\" : "cso\\";
    if (!useHlslFallback) {
        // Shape-aware Enhancer plan selection: use portable M=16 Wave32 cso_m16 when F16 8x16x16 is unsupported (e.g. RTX 5090)
        if (!g_st.shapeCaps.f16_8x16x16 && g_st.shapeCaps.f16_16x16x16 && parsePlan("plan_linalg_m16.txt")) {
            csoSub = "cso_m16\\";
            triedM16 = true;
            AppendMsg(logOut, "Enhancer: F16 8x16x16 unsupported -> selecting portable SM 6.10 plan_linalg_m16.txt + cso_m16\\");
        } else if (!parsePlan("plan_linalg.txt")) {
            AppendMsg(logOut, "missing %splan_linalg.txt", pd.c_str()); return false;
        }
    } else {
        if (!parsePlan("plan_plain.txt")) { AppendMsg(logOut, "missing %splan_plain.txt", pd.c_str()); return false; }
    }

    {
        std::ifstream f(pd + "io_layout.txt");
        if (!f) { AppendMsg(logOut, "missing %sio_layout.txt", pd.c_str()); return false; }
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream s(line); std::string k; s >> k;
            if (k == "in") { InSlot x; s >> x.name >> x.off >> x.bytes; N->ins.push_back(x);
                if (x.name == "rgb") N->rgbOff = x.off;
                else if (x.name == "gdepth") N->depOff = x.off;
                else if (x.name == "vox") { N->voxOff = x.off; N->voxB = x.bytes; }
                else if (x.name == "strength") N->strOff = x.off; }
            else if (k == "size") s >> N->W >> N->H;
            else if (k == "voxc") s >> N->voxC;
        }
    }
    if (N->ops.empty() || !N->arenaB || !N->ioB || !N->outB || N->ins.empty() || !N->W) {
        AppendMsg(logOut, "plan in %s incomplete", pd.c_str());
        return false;
    }

    std::vector<unsigned char> wb;
    if (!RdFile(pd + "weights.bin", wb)) { AppendMsg(logOut, "missing %sweights.bin", pd.c_str()); return false; }
    const UINT64 wsz = (wb.size() + 255) / 256 * 256;
    ComPtr<ID3D12Resource> up;

    if (g_st.ad) {
        DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
        if (SUCCEEDED(g_st.ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi))) {
            const UINT64 need = N->arenaB + N->ioB + wsz + (64ull << 20);
            const UINT64 freeB = vi.Budget > vi.CurrentUsage ? vi.Budget - vi.CurrentUsage : 0;
            if (need > freeB) {
                AppendMsg(logOut, "not enough GPU memory for %s: needs %.0f MB, %.0f MB left of budget %.0f MB",
                    U8(path).c_str(), need / 1048576.0, freeB / 1048576.0, vi.Budget / 1048576.0);
                return false;
            }
        }
    }

    if (!MkBuf(N->arenaB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, N->arena, logOut) ||
        !MkBuf(N->ioB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, N->io, logOut) ||
        !MkBuf(wsz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, N->wbuf, logOut) ||
        !MkBuf(wsz + 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up, logOut) ||
        !MkBuf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, N->one, logOut) ||
        !MkBuf(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->ts, logOut)) {
        return false;
    }

    { char* p = nullptr; up->Map(0, nullptr, (void**)&p); memcpy(p, wb.data(), wb.size()); up->Unmap(0, nullptr); }
    { float* p = nullptr; N->one->Map(0, nullptr, (void**)&p); p[0] = 1.0f; N->one->Unmap(0, nullptr); }

    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    if (FAILED(g_st.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&N->heap)))) { AppendMsg(logOut, "descriptor heap failed"); return false; }
    {
        const UINT inc = g_st.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE c = N->heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = DXGI_FORMAT_R32_TYPELESS; v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW; v.Buffer.NumElements = (UINT)(wsz / 4);
        g_st.dev->CreateShaderResourceView(N->wbuf.Get(), &v, c); c.ptr += inc;
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW; u.Buffer.NumElements = (UINT)(N->arenaB / 4);
        g_st.dev->CreateUnorderedAccessView(N->arena.Get(), nullptr, &u, c); c.ptr += inc;
        u.Buffer.NumElements = (UINT)(N->ioB / 4);
        g_st.dev->CreateUnorderedAccessView(N->io.Get(), nullptr, &u, c);
    }
    D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 };
    g_st.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&N->qh));

    auto compilePsos = [&](const std::string& sub) -> bool {
        std::map<std::string, ComPtr<ID3D12PipelineState>> cache;
        auto getPso = [&](const std::string& cso, HRESULT& hr) -> ComPtr<ID3D12PipelineState> {
            auto it = cache.find(cso);
            if (it != cache.end()) { hr = S_OK; return it->second; }
            std::vector<unsigned char> bl;
            if (!RdFile(pd + sub + cso, bl)) { hr = HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND); return nullptr; }
            D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
            p.pRootSignature = g_st.rs.Get();
            p.CS.pShaderBytecode = bl.data(); p.CS.BytecodeLength = bl.size();
            ComPtr<ID3D12PipelineState> ps;
            hr = g_st.dev->CreateComputePipelineState(&p, IID_PPV_ARGS(&ps));
            if (SUCCEEDED(hr)) cache[cso] = ps;
            return ps;
        };
        HRESULT hr = S_OK;
        N->zpso = getPso(N->zeroCso, hr);
        if (!N->zpso) { AppendMsg(logOut, "PSO zero (%s%s) hr 0x%08lx", sub.c_str(), N->zeroCso.c_str(), (unsigned long)hr); return false; }
        int ok = 0, fail = 0; N->nL = 0;
        for (auto& o : N->ops) {
            o.pso = getPso(o.cso, hr);
            if (o.kind == "L") N->nL++;
            if (o.pso) ok++;
            else { fail++; AppendMsg(logOut, "PSO FAIL %s (%s%s) hr 0x%08lx", o.name.c_str(), sub.c_str(), o.cso.c_str(), (unsigned long)hr); }
        }
        AppendMsg(logOut, "PSO (%s): %d ok, %d failed (%d LinAlg ops)", sub.c_str(), ok, fail, N->nL);
        return fail == 0;
    };

    if (!compilePsos(csoSub)) {
        bool recovered = false;
        if (!useHlslFallback && !triedM16 && parsePlan("plan_linalg_m16.txt")) {
            AppendMsg(logOut, "SM 6.10 M=8 PSO failed -> retrying portable SM 6.10 (plan_linalg_m16.txt + cso_m16\\)");
            triedM16 = true; csoSub = "cso_m16\\";
            recovered = compilePsos(csoSub);
        }
        if (!recovered) {
            if (!useHlslFallback && parsePlan("plan_plain.txt")) {
                AppendMsg(logOut, "SM 6.10 PSO failed -> falling back to HLSL cs_6_2 (plan_plain.txt + cso_cs62\\)");
                useHlslFallback = true; csoSub = "cso_cs62\\";
                if (!compilePsos(csoSub)) return false;
            } else {
                return false;
            }
        }
    }
    N->usedSm610 = !useHlslFallback;


    ComPtr<ID3D12Resource> vrgUp, voxZeroUp;
    if (kv.count("vox_rgb_gate") && !kv["vox_rgb_gate"].empty()) {
        std::string vgPath = kv["vox_rgb_gate"];
        if (!(vgPath.size() > 1 && vgPath[1] == ':')) vgPath = pd + vgPath;
        std::vector<unsigned char> vgb;
        if (!RdFile(vgPath, vgb) || vgb.size() < 16 + 3937 * 4) {
            AppendMsg(logOut, "vox_rgb_gate load failed: %s", vgPath.c_str());
            return false;
        }
        uint32_t hdr[4]; memcpy(hdr, vgb.data(), 16);
        if (hdr[0] != 0x31475256u || hdr[1] != 1u || hdr[2] != 3937u) {
            AppendMsg(logOut, "vox_rgb_gate bad header in %s", vgPath.c_str());
            return false;
        }
        if (!g_st.vrgRs) {
            D3D12_DESCRIPTOR_RANGE r[2] = {};
            r[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; r[0].NumDescriptors = 2; r[0].BaseShaderRegister = 0; r[0].OffsetInDescriptorsFromTableStart = 0;
            r[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; r[1].NumDescriptors = 3; r[1].BaseShaderRegister = 0; r[1].OffsetInDescriptorsFromTableStart = 2;
            D3D12_ROOT_PARAMETER rp[2] = {};
            rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 11 };
            rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, r };
            D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
            ComPtr<ID3DBlob> sig, er;
            if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er)) ||
                FAILED(g_st.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_st.vrgRs)))) {
                AppendMsg(logOut, "vox_rgb_gate root signature failed"); return false;
            }
            auto mkVrgPso = [&](const unsigned char* bc, size_t sz, ComPtr<ID3D12PipelineState>& pso) -> bool {
                D3D12_COMPUTE_PIPELINE_STATE_DESC d{}; d.pRootSignature = g_st.vrgRs.Get(); d.CS = { bc, sz };
                return SUCCEEDED(g_st.dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)));
            };
            if (!mkVrgPso(g_CSVrgPre, sizeof(g_CSVrgPre), g_st.vrgPsoPre) ||
                !mkVrgPso(g_CSVrgConv1, sizeof(g_CSVrgConv1), g_st.vrgPsoConv1) ||
                !mkVrgPso(g_CSVrgConv2Out, sizeof(g_CSVrgConv2Out), g_st.vrgPsoConv2) ||
                !mkVrgPso(g_CSVrgApply, sizeof(g_CSVrgApply), g_st.vrgPsoApply) ||
                !mkVrgPso(g_CSVrgHpH, sizeof(g_CSVrgHpH), g_st.vrgPsoHpH) ||
                !mkVrgPso(g_CSVrgHpV, sizeof(g_CSVrgHpV), g_st.vrgPsoHpV)) {
                AppendMsg(logOut, "vox_rgb_gate PSO creation failed"); return false;
            }
        }
        const UINT64 vrgWBytes = ((3937ull * 4ull) + 255ull) & ~255ull;
        const UINT64 w8 = (UINT64)(N->W / 8), h8 = (UINT64)(N->H / 8);
        const UINT64 voxRgbB = 3ull * w8 * h8 * 4ull;
        const UINT64 vox8B   = 10ull * w8 * h8 * 4ull;
        const UINT64 w2 = (UINT64)(N->W / 2), h2 = (UINT64)(N->H / 2);
        const UINT64 featB   = std::max<UINT64>(w2 * h2 * 9ull * 4ull, (UINT64)N->W * (UINT64)N->H * 3ull * 4ull);
        if (!MkBuf(N->voxB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->voxOrig, logOut) ||
            !MkBuf(voxRgbB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->voxZero, logOut) ||
            !MkBuf(vox8B,   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, N->vrgVox8, logOut) ||
            !MkBuf(featB,   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, N->vrgFeat, logOut) ||
            !MkBuf(vrgWBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->vrgW, logOut) ||
            !MkBuf(vrgWBytes, D3D12_HEAP_TYPE_UPLOAD,  D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, vrgUp, logOut) ||
            !MkBuf(voxRgbB,   D3D12_HEAP_TYPE_UPLOAD,  D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, voxZeroUp, logOut))
            return false;
        void* pW = nullptr; vrgUp->Map(0, nullptr, &pW); memset(pW, 0, (size_t)vrgWBytes); memcpy(pW, vgb.data() + 16, 3937 * 4); vrgUp->Unmap(0, nullptr);
        void* pZ = nullptr; voxZeroUp->Map(0, nullptr, &pZ); memset(pZ, 0, (size_t)voxRgbB); voxZeroUp->Unmap(0, nullptr);
        g_st.cl->CopyBufferRegion(N->vrgW.Get(), 0, vrgUp.Get(), 0, vrgWBytes);
        g_st.cl->CopyBufferRegion(N->voxZero.Get(), 0, voxZeroUp.Get(), 0, voxRgbB);
        D3D12_RESOURCE_BARRIER vb[2] = {};
        vb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; vb[0].Transition = { N->vrgW.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        vb[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; vb[1].Transition = { N->voxZero.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE };
        g_st.cl->ResourceBarrier(2, vb);
        D3D12_DESCRIPTOR_HEAP_DESC hd{}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.NumDescriptors = 5; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(g_st.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&N->vrgHeap)))) { AppendMsg(logOut, "vrgHeap failed"); return false; }
        const UINT inc = g_st.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE ch = N->vrgHeap->GetCPUDescriptorHandleForHeapStart();
        auto mkSrv = [&](ID3D12Resource* res, UINT nElem) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Buffer.NumElements = nElem; d.Buffer.StructureByteStride = 4;
            g_st.dev->CreateShaderResourceView(res, &d, ch); ch.ptr += inc;
        };
        auto mkUav = [&](ID3D12Resource* res, UINT nElem) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{}; d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            d.Buffer.NumElements = nElem; d.Buffer.StructureByteStride = 4;
            g_st.dev->CreateUnorderedAccessView(res, nullptr, &d, ch); ch.ptr += inc;
        };
        mkSrv(N->vrgW.Get(), 3937);
        mkSrv(N->voxOrig.Get(), (UINT)(N->voxB / 4));
        mkUav(N->io.Get(), (UINT)(N->ioB / 4));
        mkUav(N->vrgFeat.Get(), (UINT)(featB / 4));
        mkUav(N->vrgVox8.Get(), (UINT)(vox8B / 4));
        N->hasVoxRgbGate = true;
    }

    g_st.cl->CopyBufferRegion(N->wbuf.Get(), 0, up.Get(), 0, wsz);
    ID3D12DescriptorHeap* hs[] = { N->heap.Get() };
    g_st.cl->SetDescriptorHeaps(1, hs);
    g_st.cl->SetComputeRootSignature(g_st.rs.Get());
    g_st.cl->SetComputeRootDescriptorTable(0, N->heap->GetGPUDescriptorHandleForHeapStart());
    g_st.cl->SetPipelineState(N->zpso.Get());
    g_st.cl->Dispatch(std::min<UINT>(N->zeroGroups, 65535u), (N->zeroGroups + 65534u) / 65535u, 1);
    if (!Submit()) { AppendMsg(logOut, "init submit failed"); return false; }
    const HRESULT rr = g_st.dev->GetDeviceRemovedReason();
    if (rr != S_OK) { AppendMsg(logOut, "device removed 0x%08lx", (unsigned long)rr); return false; }

    // Cache mode 0 (1080p native) in resModes[0]
    {
        auto& m0 = N->resModes[0];
        m0.loaded = true; m0.arenaB = N->arenaB; m0.outOff = N->outOff; m0.outB = N->outB;
        m0.zeroGroups = N->zeroGroups; m0.zeroCso = N->zeroCso; m0.ops = N->ops; m0.zpso = N->zpso;
        N->curResMode = 0;
    }
    N->baseW = N->W; N->baseH = N->H; N->baseIns = N->ins;
    N->baseRgbOff = N->rgbOff; N->baseDepOff = N->depOff; N->baseVoxOff = N->voxOff; N->baseVoxB = N->voxB; N->baseStrOff = N->strOff;
    {
        std::ifstream wf(pd + "weights.bin", std::ios::binary | std::ios::ate);
        N->matchCapable = wf && (uint64_t)wf.tellg() == 1406684ull && N->W == 1920 && N->H == 1080 && !N->isDiffuser;
    }

    AppendMsg(logOut, "loaded %s: %s (sm610=%d, vox_rgb_gate=%d), %zu ops, arena %.1f MB, io %.1f MB, %dx%d, %.0f ms",
        U8(path).c_str(), N->tag.c_str(), (int)N->usedSm610, (int)N->hasVoxRgbGate, N->ops.size(),
        N->arenaB / 1048576.0, N->ioB / 1048576.0, N->W, N->H,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    out = std::move(N);
    return true;
}

static bool SetEnhancerResolution(Net& N, int wantRes, std::string& logOut);
#include "enhancer_match_rt.h"

static void RestoreEnhancerBase(Net& N) {
    if (N.curResMode != 3 && N.W == N.baseW && N.H == N.baseH) return;
    N.W = N.baseW; N.H = N.baseH; N.ins = N.baseIns;
    N.rgbOff = N.baseRgbOff; N.depOff = N.baseDepOff; N.voxOff = N.baseVoxOff; N.voxB = N.baseVoxB; N.strOff = N.baseStrOff;
    if (N.curResMode == 3) N.curResMode = 0;
}

static void ApplyMatchCompiled(Net& N, const std::shared_ptr<MatchCompiled>& C) {
    N.resModes[3] = C->mode;
    N.W = C->W; N.H = C->H; N.ins = C->ins;
    N.rgbOff = C->rgbOff; N.depOff = C->depOff; N.voxOff = C->voxOff; N.voxB = C->voxB; N.strOff = C->strOff;
    N.curResMode = 3;
    std::lock_guard<std::mutex> lk(g_match.mx);
    g_match.activeW = C->W; g_match.activeH = C->H;
}

static void StartMatchBuild(Net& N, int W, int H) {
    std::lock_guard<std::mutex> lk(g_match.mx);
    if (g_match.building) return;
    auto it = g_match.cache.find(MatchKey(W, H));
    if (it != g_match.cache.end()) { g_match.ready = it->second; return; }
    g_match.building = true; g_match.buildW = W; g_match.buildH = H;
    Net* np = &N;
    if (g_match.worker.joinable()) g_match.worker.join();
    g_match.worker = std::thread([np, W, H] {
        std::string log;
        std::shared_ptr<MatchCompiled> C;
        bool ok = CompileMatch(*np, W, H, C, log);
        std::lock_guard<std::mutex> lk2(g_match.mx);
        if (ok && C) { g_match.cache[MatchKey(W, H)] = C; g_match.ready = C; }
        else { g_match.compilerMissing = true; g_match.failed[MatchKey(W, H)] = 1; }
        g_match.building = false;
        if (!log.empty()) OutputDebugStringA(log.c_str());
    });
}

// Called by the provider each frame with the capped apply-resolution target.
void SetEnhancerMatchTarget(int w, int h) {
    g_match.wantW.store(w); g_match.wantH.store(h);
}

void GetEnhancerActiveSize(int& w, int& h) {
    std::lock_guard<std::mutex> lk(g_match.mx);
    if (g_match.activeW > 0 && g_match.activeH > 0) { w = g_match.activeW; h = g_match.activeH; }
    else { w = 0; h = 0; }
}

static bool UpdateMatchInput(Net& N, std::string& logOut) {
    if (!N.matchCapable) {
        RestoreEnhancerBase(N);
        return SetEnhancerResolution(N, 0, logOut);
    }
    int dw = g_match.wantW.load(), dh = g_match.wantH.load();
    if (dw < 320 || dh < 180 || dw > 1920 || dh > 1080) {
        RestoreEnhancerBase(N);
        std::lock_guard<std::mutex> lk(g_match.mx);
        g_match.activeW = g_match.activeH = 0;
        return SetEnhancerResolution(N, 0, logOut);
    }
    {
        std::lock_guard<std::mutex> lk(g_match.mx);
        if (dw == g_match.stableW && dh == g_match.stableH) g_match.stableN++;
        else { g_match.stableW = dw; g_match.stableH = dh; g_match.stableN = 1; }
    }
    std::shared_ptr<MatchCompiled> ready;
    int stableN = 0;
    {
        std::lock_guard<std::mutex> lk(g_match.mx);
        stableN = g_match.stableN;
        auto it = g_match.cache.find(MatchKey(dw, dh));
        if (it != g_match.cache.end()) ready = it->second;
        else if (g_match.ready && g_match.ready->W == dw && g_match.ready->H == dh) ready = g_match.ready;
    }
    // Debounce dynamic resolution: switch only after the requested size is stable for 8 runs,
    // unless that size is already compiled and active size differs only by a settled request.
    if (ready && (stableN >= 8 || (N.curResMode == 3 && N.W == dw && N.H == dh) || stableN >= 2)) {
        if (!(N.curResMode == 3 && N.W == dw && N.H == dh)) {
            ApplyMatchCompiled(N, ready);
            AppendMsg(logOut, "enhancer resolution -> Match Input (1:1) %dx%d", dw, dh);
        }
        return true;
    }
    bool failed = false;
    {
        std::lock_guard<std::mutex> lk(g_match.mx);
        failed = g_match.failed.count(MatchKey(dw, dh)) != 0;
    }
    if (!ready && !failed && stableN >= 8) StartMatchBuild(N, dw, dh);
    // Keep current active plan until the requested one is ready. If nothing matched yet, use 1080p.
    if (N.curResMode == 3) return true;
    return SetEnhancerResolution(N, 0, logOut);
}


static bool SetEnhancerResolution(Net& N, int wantRes, std::string& logOut) {
    wantRes = std::clamp(wantRes, 0, 2);
    if (wantRes == N.curResMode) return true;
    static const char* kSuf[3] = { "", "_720p", "_540p" };
    static const char* kLbl[3] = { "1080p (1920x1080)", "720p (1280x720)", "540p (960x540)" };
    auto t0 = std::chrono::steady_clock::now();
    Net::ResMode& rm = N.resModes[wantRes];
    if (!rm.loaded) {
        std::string planFile = std::string(N.usedSm610 ? "plan_linalg" : "plan_plain") + kSuf[wantRes] + ".txt";
        std::string csoSub = std::string(N.usedSm610 ? "cso" : "cso_cs62") + kSuf[wantRes] + "\\";
        std::ifstream f(N.planDir + planFile);
        if (!f) {
            if (!N.resFallbackWarned[wantRes]) {
                N.resFallbackWarned[wantRes] = true;
                AppendMsg(logOut, "enhancer %s plan not present (%s) -> staying on 1080p", kLbl[wantRes], planFile.c_str());
            }
            return wantRes == 0 ? true : SetEnhancerResolution(N, 0, logOut);
        }
        Net::ResMode tmp;
        UINT64 ioChk = 0;
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line); std::string k; ss >> k;
            if (k == "arena") ss >> tmp.arenaB;
            else if (k == "io") ss >> ioChk;
            else if (k == "zero") ss >> tmp.zeroCso >> tmp.zeroGroups;
            else if (k == "output") ss >> tmp.outOff >> tmp.outB;
            else if (k == "op") { Op o; ss >> o.name >> o.kind >> o.cso >> o.groups >> o.macs; tmp.ops.push_back(o); }
        }
        if (tmp.ops.empty() || !tmp.arenaB || tmp.arenaB > N.arenaB || !tmp.outB || (ioChk && ioChk > N.ioB)) {
            AppendMsg(logOut, "enhancer %s plan incompatible (arena %.1f vs %.1f MB)", kLbl[wantRes], tmp.arenaB / 1048576.0, N.arenaB / 1048576.0);
            return false;
        }
        std::map<std::string, ComPtr<ID3D12PipelineState>> cache;
        auto getPso = [&](const std::string& cso, HRESULT& hr) -> ComPtr<ID3D12PipelineState> {
            auto it = cache.find(cso);
            if (it != cache.end()) { hr = S_OK; return it->second; }
            std::vector<unsigned char> bl;
            if (!RdFile(N.planDir + csoSub + cso, bl)) { hr = HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND); return nullptr; }
            D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
            p.pRootSignature = g_st.rs.Get();
            p.CS.pShaderBytecode = bl.data(); p.CS.BytecodeLength = bl.size();
            ComPtr<ID3D12PipelineState> ps;
            hr = g_st.dev->CreateComputePipelineState(&p, IID_PPV_ARGS(&ps));
            if (SUCCEEDED(hr)) cache[cso] = ps;
            return ps;
        };
        HRESULT hr = S_OK;
        tmp.zpso = getPso(tmp.zeroCso, hr);
        if (!tmp.zpso) { AppendMsg(logOut, "enhancer %s zero PSO failed hr 0x%08lx", kLbl[wantRes], (unsigned long)hr); return false; }
        for (auto& o : tmp.ops) {
            o.pso = getPso(o.cso, hr);
            if (!o.pso) { AppendMsg(logOut, "enhancer %s PSO %s failed hr 0x%08lx", kLbl[wantRes], o.cso.c_str(), (unsigned long)hr); return false; }
        }
        tmp.loaded = true;
        rm = std::move(tmp);
    }
    // Zero arena cleanly on resolution switch
    ID3D12DescriptorHeap* hs[] = { N.heap.Get() };
    g_st.cl->SetDescriptorHeaps(1, hs);
    g_st.cl->SetComputeRootSignature(g_st.rs.Get());
    g_st.cl->SetComputeRootDescriptorTable(0, N.heap->GetGPUDescriptorHandleForHeapStart());
    g_st.cl->SetPipelineState(rm.zpso.Get());
    g_st.cl->Dispatch(std::min<UINT>(rm.zeroGroups, 65535u), (rm.zeroGroups + 65534u) / 65535u, 1);
    if (!Submit() || g_st.dev->GetDeviceRemovedReason() != S_OK) {
        AppendMsg(logOut, "enhancer switch zero submit failed");
        return false;
    }
    N.curResMode = wantRes;
    AppendMsg(logOut, "enhancer resolution -> %s (mode=%d, %zu ops, arena %.1f MB, %.1f ms)",
        kLbl[wantRes], wantRes, rm.ops.size(), rm.arenaB / 1048576.0,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

static bool Load(ID3D12Device* natDev, const std::wstring& path, int reqW, int reqH,
                 int& outVoxC, std::vector<std::string>& outInNames, std::string& outName,
                 bool& outUsedSm610, std::string& logOut,
                 const std::function<bool()>& isCancelled = {}, bool* cancelledOut = nullptr) {
    if (!EnsureInit(natDev, logOut)) return false;
    if (g_st.dev->GetDeviceRemovedReason() != S_OK) {
        AppendMsg(logOut, "device removed 0x%08lx", (unsigned long)g_st.dev->GetDeviceRemovedReason());
        return false;
    }
    if (!g_st.net || g_st.net->path != path) {
        const std::wstring keep = g_st.net ? g_st.net->path : std::wstring();
        if (g_st.net) { WaitGpu(); g_st.net.reset(); }
        std::unique_ptr<Net> nn;
        bool ok = LoadNetInternal(path, nn, logOut, isCancelled, cancelledOut);
        if (ok && (reqW != nn->W || reqH != nn->H)) {
            AppendMsg(logOut, "plan is %dx%d, plugin asks %dx%d", nn->W, nn->H, reqW, reqH);
            nn.reset(); ok = false;
        }
        if (!ok) {
            if (!keep.empty() && !(cancelledOut && *cancelledOut) && g_st.dev->GetDeviceRemovedReason() == S_OK) {
                std::unique_ptr<Net> back;
                if (LoadNetInternal(keep, back, logOut)) {
                    g_st.net = std::move(back);
                    AppendMsg(logOut, "switch failed: reloaded previous net %s", U8(keep).c_str());
                }
            }
            return false;
        }
        g_st.net = std::move(nn);
    }
    if (reqW != g_st.net->W || reqH != g_st.net->H) {
        AppendMsg(logOut, "plan is %dx%d, plugin asks %dx%d", g_st.net->W, g_st.net->H, reqW, reqH);
        return false;
    }
    outInNames = { "rgb", "gdepth", "vox", "strength", "hist", "has" };
    outName = "delta";
    outVoxC = g_st.net->voxC;
    outUsedSm610 = g_st.net->usedSm610;
    return true;
}

static bool Run(const std::wstring& path, int W, int H,
                ID3D12Resource* rgb, ID3D12Resource* gdepth, ID3D12Resource* vox,
                ID3D12Resource* hist, ID3D12Resource* has, ID3D12Resource* outDelta,
                float& outGpuMs, std::string& logOut, bool& snappedOut, int diffuserRes = 0, int enhancerRes = 0, bool diffuserFullRgb = false, float voxRgbStrength = 1.0f, int diffuserStyle = 0, float diffuserStyleStrength = 1.0f, bool resetDiffuserHist = false, std::atomic<uint32_t>* onDiffuserSnappedSeq = nullptr) {   // [diffout] true: absolute Y instead of Y - X
    outGpuMs = 0.0f; snappedOut = false;
    if (!g_st.initialized || !g_st.net || g_st.net->path != path) {
        AppendMsg(logOut, "run: net not loaded");
        return false;
    }
    if (g_st.dev->GetDeviceRemovedReason() != S_OK) {
        AppendMsg(logOut, "run: device removed 0x%08lx", (unsigned long)g_st.dev->GetDeviceRemovedReason());
        return false;
    }
    Net& N = *g_st.net;
    if (N.isDiffuser) {
        if (!g_st.hasSm610 || !N.diff || !N.diff->useSm610 || DiffuserShaderUnavailable(path)) {
            AppendMsg(logOut, "diffuser disabled: SM 6.10 LinAlg is not available");
            return false;
        }
        if (W <= 0 || H <= 0 || W > 1920 || H > 1080 || !outDelta) {
            AppendMsg(logOut, "run: bad diffuser args %dx%d (max 1920x1080)", W, H);
            return false;
        }
        int wantRes = (diffuserRes == 4 || diffuserRes == 5) ? diffuserRes : std::clamp(diffuserRes, 0, 2);   // [reslow] 4=480p, 5=360p; 3 stays clamped to 2 as before
        if (wantRes != N.diff->curResMode) {
            if (!N.diff->SetResolution(wantRes, g_st.dev.Get(), g_st.q.Get(), g_st.ca.Get(), g_st.cl.Get(), g_st.f.Get(), g_st.fv, g_st.ev)) {
                AppendMsg(logOut, "diffuser SetResolution(%d) failed", wantRes);
                return false;
            }
            AppendMsg(logOut, "diffuser resolution -> %ux%u (mode=%d, S_TOT=%u, w8a8=%d, flashBQ=%u)",
                N.diff->W, N.diff->H, wantRes, N.diff->S_TOT, (int)N.diff->useW8A8, N.diff->flashBQ);
        }
        if (!N.diff->styleNames.empty()) {
            int wantStyle = std::clamp(diffuserStyle, 0, (int)N.diff->styleNames.size() - 1);
            const float wantStrength = std::clamp(diffuserStyleStrength, 0.0f, 2.0f);
            if (wantStyle != N.diff->curStyleIdx || wantStrength != N.diff->curStyleStrength) {   // [stylestr] recompute only when style or strength changes
                if (!N.diff->SetStyle(wantStyle, g_st.dev.Get(), g_st.q.Get(), g_st.ca.Get(), g_st.cl.Get(), g_st.f.Get(), g_st.fv, g_st.ev, wantStrength)) {
                    AppendMsg(logOut, "diffuser SetStyle(%d) failed", wantStyle);
                } else {
                    AppendMsg(logOut, "diffuser style -> %s (idx=%d, strength=%.2f)", N.diff->styleNames[wantStyle].c_str(), wantStyle, wantStrength);
                }
            }
        }
        double gpuMs = 0.0;
        bool ok = N.diff->SnapshotInputs(g_st.q.Get(), g_st.ca.Get(), g_st.cl.Get(), g_st.f.Get(), g_st.fv, g_st.ev, rgb, gdepth, (uint32_t)W, (uint32_t)H,
            N.isDiffuserHist ? hist : nullptr, N.isDiffuserHist ? has : nullptr, resetDiffuserHist);
        if (ok && onDiffuserSnappedSeq) (*onDiffuserSnappedSeq)++;
        if (ok) ok = N.diff->RunChunked(g_st.q.Get(), g_st.ca.Get(), g_st.cl.Get(), g_st.f.Get(), g_st.fv, g_st.ev,
            nullptr, nullptr, outDelta, nullptr, 0, nullptr, 0, /*outputAsDelta=*/!diffuserFullRgb, gpuMs, N.qh.Get(), N.ts.Get(), g_st.tsFreq, (uint32_t)W, (uint32_t)H);
        if (ok) snappedOut = true;
        if (!ok || g_st.dev->GetDeviceRemovedReason() != S_OK) {
            AppendMsg(logOut, "diffuser RunChunked failed");
            return false;
        }
        outGpuMs = (float)gpuMs;
        N.runs++;
        return true;
    }
    if (enhancerRes == 3) {
        if (!UpdateMatchInput(N, logOut)) return false;
    } else {
        if (N.curResMode == 3 || N.W != N.baseW || N.H != N.baseH) {
            RestoreEnhancerBase(N);
            std::lock_guard<std::mutex> lk(g_match.mx);
            g_match.activeW = g_match.activeH = 0;
        }
        if (!SetEnhancerResolution(N, enhancerRes, logOut)) return false;
    }
    if (W != N.W || H != N.H || !outDelta) {
        AppendMsg(logOut, "run: bad args %dx%d vs %dx%d", W, H, N.W, N.H);
        return false;
    }
    const Net::ResMode& M = N.resModes[N.curResMode];

    ID3D12GraphicsCommandList* l = g_st.cl.Get();
    for (auto& x : N.ins) {
        if (x.name == "strength") { l->CopyBufferRegion(N.io.Get(), x.off, N.one.Get(), 0, 4); continue; }
        ID3D12Resource* src = nullptr;
        if (x.name == "rgb") src = rgb;
        else if (x.name == "gdepth") src = gdepth;
        else if (x.name == "vox") src = vox;
        else if (x.name == "hist") src = hist;
        else if (x.name == "has") src = has;
        if (!src) continue;
        if (x.name == "vox" && N.hasVoxRgbGate) {
            const UINT64 rgbB = 3ull * (UINT64)(N.W / 8) * (UINT64)(N.H / 8) * 4ull;
            l->CopyBufferRegion(N.voxOrig.Get(), 0, src, 0, x.bytes);
            l->CopyBufferRegion(N.io.Get(), x.off, N.voxZero.Get(), 0, rgbB);
            if (x.bytes > rgbB) l->CopyBufferRegion(N.io.Get(), x.off + rgbB, src, rgbB, x.bytes - rgbB);
            continue;
        }
        l->CopyBufferRegion(N.io.Get(), x.off, src, 0, x.bytes);
    }

    D3D12_RESOURCE_BARRIER t{};
    t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    t.Transition.pResource = N.io.Get();
    t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    t.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    t.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    l->ResourceBarrier(1, &t);

    ID3D12DescriptorHeap* hs[] = { N.heap.Get() };
    l->SetDescriptorHeaps(1, hs);
    l->SetComputeRootSignature(g_st.rs.Get());
    l->SetComputeRootDescriptorTable(0, N.heap->GetGPUDescriptorHandleForHeapStart());

    D3D12_RESOURCE_BARRIER u{};
    u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    if (N.qh) l->EndQuery(N.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    for (auto& o : M.ops) {
        l->SetPipelineState(o.pso.Get());
        l->Dispatch(std::min<UINT>(o.groups, 65535u), (o.groups + 65534u) / 65535u, 1);
        l->ResourceBarrier(1, &u);
    }
    if (N.hasVoxRgbGate) {
        D3D12_RESOURCE_BARRIER vb{}; vb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        vb.Transition = { N.voxOrig.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        l->ResourceBarrier(1, &vb);
        ID3D12DescriptorHeap* vhs[] = { N.vrgHeap.Get() };
        l->SetDescriptorHeaps(1, vhs);
        l->SetComputeRootSignature(g_st.vrgRs.Get());
        const UINT w2 = (UINT)(N.W / 2), h2 = (UINT)(N.H / 2), w8 = (UINT)(N.W / 8), h8 = (UINT)(N.H / 8);
        UINT vrsBits = 0; memcpy(&vrsBits, &voxRgbStrength, 4);
        const UINT c[11] = { (UINT)N.W, (UINT)N.H, w2, h2, w8, h8, (UINT)(N.rgbOff / 4), (UINT)(N.depOff / 4), (UINT)(M.outOff / 4), (UINT)(N.strOff / 4), vrsBits };
        l->SetComputeRoot32BitConstants(0, 11, c, 0);
        l->SetComputeRootDescriptorTable(1, N.vrgHeap->GetGPUDescriptorHandleForHeapStart());
        l->SetPipelineState(g_st.vrgPsoPre.Get());
        l->Dispatch((w8 + 7) / 8, (h8 + 7) / 8, 1);
        l->ResourceBarrier(1, &u);
        l->SetPipelineState(g_st.vrgPsoConv1.Get());
        l->Dispatch((w2 + 15) / 16, (h2 + 15) / 16, 1);
        l->ResourceBarrier(1, &u);
        l->SetPipelineState(g_st.vrgPsoConv2.Get());
        l->Dispatch((w2 + 15) / 16, (h2 + 15) / 16, 1);
        l->ResourceBarrier(1, &u);
        l->SetPipelineState(g_st.vrgPsoApply.Get());
        l->Dispatch(((UINT)N.W + 15) / 16, ((UINT)N.H + 15) / 16, 1);
        l->ResourceBarrier(1, &u);
        l->SetPipelineState(g_st.vrgPsoHpH.Get());
        l->Dispatch(((UINT)N.W + 15) / 16, ((UINT)N.H + 15) / 16, 1);
        l->ResourceBarrier(1, &u);
        l->SetPipelineState(g_st.vrgPsoHpV.Get());
        l->Dispatch(((UINT)N.W + 15) / 16, ((UINT)N.H + 15) / 16, 1);
        l->ResourceBarrier(1, &u);
        vb.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        vb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        l->ResourceBarrier(1, &vb);
    }
    if (N.qh) {
        l->EndQuery(N.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        l->ResolveQueryData(N.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, N.ts.Get(), 0);
    }

    t.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    t.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    l->ResourceBarrier(1, &t);
    l->CopyBufferRegion(outDelta, 0, N.io.Get(), M.outOff, M.outB);

    if (!Submit() || g_st.dev->GetDeviceRemovedReason() != S_OK) {
        AppendMsg(logOut, "run submit failed (removed 0x%08lx)", (unsigned long)g_st.dev->GetDeviceRemovedReason());
        return false;
    }

    if (N.qh && g_st.tsFreq) {
        UINT64* p = nullptr; D3D12_RANGE rr{ 0, 16 };
        if (SUCCEEDED(N.ts->Map(0, &rr, (void**)&p))) {
            outGpuMs = float(double(p[1] - p[0]) * 1000.0 / double(g_st.tsFreq));
            D3D12_RANGE w{ 0, 0 }; N.ts->Unmap(0, &w);
        }
    }
    N.runs++;
    return true;
}

static bool HasLoadedNet() {
    return g_st.initialized && g_st.net != nullptr;
}

static bool Unload(std::string& logOut) {
    if (!g_st.initialized || !g_st.net) return false;
    const bool wasDiff = g_st.net->isDiffuser;
    const std::string tag = g_st.net->tag;
    const double mb = (wasDiff && g_st.net->diff)
        ? (g_st.net->diff->TotalVramBytes() / 1048576.0)
        : ((g_st.net->arenaB + g_st.net->ioB) / 1048576.0);
    if (g_match.worker.joinable()) g_match.worker.join();   // [matchres] compiler thread reads the loaded net
    if (!WaitGpu()) {   // [unload-drain] never free buffers the LinAlg queue may still use
        AppendMsg(logOut, "unload skipped: LinAlg queue not idle (removed 0x%08lx)", (unsigned long)g_st.dev->GetDeviceRemovedReason());
        return false;
    }
    g_st.net.reset();
    AppendMsg(logOut, "unloaded %s%s (freed ~%.0f MB VRAM)", wasDiff ? "diffuser " : "", tag.c_str(), mb);
    return true;
}

static bool IsLoadedPath(const std::wstring& path) {
    return g_st.initialized && g_st.net && g_st.net->path == path;
}

static std::wstring LoadedPath() {
    return (g_st.initialized && g_st.net) ? g_st.net->path : std::wstring();
}

static bool CurrentHasVoxRgbGate() {
    return g_st.initialized && g_st.net && g_st.net->hasVoxRgbGate;
}

static std::vector<std::string> CurrentDiffuserStyles() {
    if (g_st.initialized && g_st.net && g_st.net->isDiffuser && g_st.net->diff) return g_st.net->diff->styleNames;
    return {};
}

static std::vector<std::string> ScanDiffuserStylesForPath(const std::wstring& linalgPath) {
    if (linalgPath.empty()) return {};
    static std::map<std::wstring, std::vector<std::string>> s_cache;
    auto it = s_cache.find(linalgPath);
    if (it != s_cache.end()) return it->second;
    std::string pd;
    auto kv = ReadManifest(linalgPath);
    if (kv.count("plan")) {
        std::string dir = U8(linalgPath);
        size_t sl = dir.find_last_of("\\/");
        dir = (sl != std::string::npos) ? dir.substr(0, sl + 1) : std::string();
        pd = kv["plan"];
        if (!(pd.size() > 1 && pd[1] == ':')) pd = dir + pd;
    } else {
        pd = U8(linalgPath);
    }
    std::vector<std::string> names;
    DiffuserEngine::ScanStyleFiles(pd, names);
    s_cache[linalgPath] = names;
    return names;
}

// [linalg-notice] status for the UI notice. Uses the runtime state once initialized; before that it queries
// probeDev (a live context's native device) without creating any runtime objects. No device -> unknown.
static LinAlgUiStatus UiLinAlgStatus(ID3D12Device* probeDev) {
    LinAlgUiStatus s;
    if (g_st.initialized && g_st.laKnown) {
        s.known = true;
        s.deviceSm610 = g_st.hasSm610;
        s.tier = g_st.laTier;
        s.cs62Fallback = !g_st.hasSm610 || (g_st.net && !g_st.net->usedSm610);
        return s;
    }
    if (!probeDev) return s;
    D3D12_FEATURE_DATA_SHADER_MODEL sm{};
    sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6A;
    const HRESULT hs = probeDev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    const HRESULT hl = probeDev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof la);
    char fenv[8] = {};
    const bool forceHlsl = GetEnvironmentVariableA("OPENNR_FORCE_HLSL", fenv, sizeof fenv) > 0 && fenv[0] == '1';
    const bool has = !forceHlsl && SUCCEEDED(hs) && sm.HighestShaderModel >= (D3D_SHADER_MODEL)0x6A && SUCCEEDED(hl) && la.LinearAlgebraTier > 0;
    s.known = true;
    s.deviceSm610 = has;
    s.tier = SUCCEEDED(hl) ? (unsigned)la.LinearAlgebraTier : 0u;
    s.cs62Fallback = !has;
    return s;
}

static bool CurrentUsedSm610() {
    return (g_st.initialized && g_st.net) ? g_st.net->usedSm610 : g_st.hasSm610;
}

static void DetachOnProcessExit() {
    g_st.DetachAll();
}

} // namespace inproc_linalg
