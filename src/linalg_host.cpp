// [linalg 2026-12-03] OpenNR_LinAlgHost.exe: OpenNR Enhancer at 1920x1080 with D3D12 LinAlg wave fp16 GEMM, outside the game process.
// Same protocol as OpenNR_DmlHost.exe (src/dml_host_proto.h): shared input/output buffers + 2 shared fences, one request at a time.
// Why a separate process: LinAlg (SM 6.10) needs the Agility SDK 1.621 D3D12Core, which only loads when the process EXE exports
// D3D12SDKVersion/D3D12SDKPath. A game EXE does not export 621, so the game's own device (system D3D12Core) has no LinAlg.
// This EXE exports 621 and loads .\linalg_d3d12\D3D12Core.dll.
// Model file: <net>_1920x1080.linalg (text: plan=<dir with plan_linalg.txt, weights.bin, io_layout.txt, cso\>, relative to the .linalg file).
// Usage (started by OpenNR.dll): OpenNR_LinAlgHost.exe <parent pid> <adapter luid low> <adapter luid high>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <fstream>
#include <sstream>
#include <algorithm>
#include "dml_host_proto.h"
#include <memory>
#include <cstring>
#include "diffuser_engine.h"
using Microsoft::WRL::ComPtr;
using namespace dmlhost;
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = 621; __declspec(dllexport) extern const char* D3D12SDKPath = ".\\linalg_d3d12\\"; }

static Shm* S = nullptr;
static std::string g_msg;
static void Msg(const char* fmt, ...) { char b[1024]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap); if (!g_msg.empty()) g_msg += "\n"; g_msg += b; }
static std::string Ver(const wchar_t* path) {
    DWORD h = 0, n = GetFileVersionInfoSizeW(path, &h); if (!n) return "?";
    std::vector<char> b(n); VS_FIXEDFILEINFO* fi = nullptr; UINT l = 0;
    if (!GetFileVersionInfoW(path, 0, n, b.data()) || !VerQueryValueW(b.data(), L"\\", (void**)&fi, &l) || !fi) return "?";
    char s[64]; snprintf(s, sizeof s, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS)); return s;
}
static std::string U8(const std::wstring& w) { char a[1100]; WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, a, sizeof a, nullptr, nullptr); return a; }
static std::string ModInfo(const wchar_t* name) {
    HMODULE m = GetModuleHandleW(name); if (!m) return std::string("not loaded");
    wchar_t p[MAX_PATH]; GetModuleFileNameW(m, p, MAX_PATH); return U8(p) + " " + Ver(p);
}
struct Dev { ComPtr<ID3D12Device> d; ComPtr<ID3D12CommandQueue> q; ComPtr<ID3D12Fence> f; uint64_t fv = 0; HANDLE ev = nullptr;
    ComPtr<ID3D12RootSignature> rs; ComPtr<ID3D12CommandAllocator> ca; ComPtr<ID3D12GraphicsCommandList> cl; UINT64 tsFreq = 1; } D;
struct CtxB { std::vector<ComPtr<ID3D12Resource>> res; ComPtr<ID3D12Fence> fIn, fOut; HANDLE outH[3] = {}; };
static std::map<uint64_t, CtxB> g_ctx;

struct Op { std::string name, kind, cso; UINT groups = 0; double macs = 0; ComPtr<ID3D12PipelineState> pso; };
struct InSlot { std::string name; UINT64 off = 0, bytes = 0; };
struct Net {
    std::wstring path; std::string planDir, tag; UINT64 arenaB = 0, ioB = 0, outOff = 0, outB = 0; UINT zeroGroups = 0; std::string zeroCso;
    std::vector<Op> ops; std::vector<InSlot> ins; int W = 0, H = 0, voxC = 9;
    ComPtr<ID3D12Resource> arena, io, wbuf, one, ts; ComPtr<ID3D12DescriptorHeap> heap; ComPtr<ID3D12PipelineState> zpso; ComPtr<ID3D12QueryHeap> qh;
    int nL = 0; uint64_t runs = 0;
    bool isDiffuser = false;
    std::unique_ptr<DiffuserEngine> diff;
};
static std::unique_ptr<Net> g_net;
// [switchfix] device-lost tracking. A GPU timeout in this process (OpenNR.log 21:35:43) removed the device, but the runs kept
// returning OK: a removed device's fence reads UINT64_MAX so WaitGpu() passes, and the timestamp readback stays stale.
static bool g_hasSm610 = false;
static bool g_lost = false; static HRESULT g_lastHr = S_OK, g_lostWhy = S_OK; static ComPtr<IDXGIAdapter3> g_ad;   // [switchfix2] g_ad: VRAM budget
static bool DevLost(const char* where) {
    if (g_lost) { Msg("GPU device lost earlier (removed reason 0x%08lx) - %s refused, this helper process must be restarted", (unsigned long)g_lostWhy, where); return true; }   // [switchfix2]
    HRESULT r = D.d ? D.d->GetDeviceRemovedReason() : E_FAIL;
    if (r == S_OK && D.f && D.f->GetCompletedValue() == UINT64_MAX) r = DXGI_ERROR_DEVICE_REMOVED;
    if (r == S_OK) return false;
    g_lost = true; g_lostWhy = r; Msg("GPU device lost (%s): removed reason 0x%08lx - this helper process must be restarted", where, (unsigned long)r); return true;
}

static bool WaitGpu() { const uint64_t v = ++D.fv; if (FAILED(D.q->Signal(D.f.Get(), v))) return false; if (D.f->GetCompletedValue() >= v) return true; D.f->SetEventOnCompletion(v, D.ev); return WaitForSingleObject(D.ev, 10000) == WAIT_OBJECT_0; }
static bool Submit() { if (FAILED(D.cl->Close())) return false; ID3D12CommandList* l[] = { D.cl.Get() }; D.q->ExecuteCommandLists(1, l); const bool ok = WaitGpu(); D.ca->Reset(); D.cl->Reset(D.ca.Get(), nullptr); return ok; }
static bool MkBuf(UINT64 sz, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& o) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht; D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
    const HRESULT hr = D.d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &r, st, nullptr, IID_PPV_ARGS(&o));
    if (FAILED(hr)) { g_lastHr = hr; Msg("CreateCommittedResource %.1f MB (heap %d) failed hr 0x%08lx, device removed reason 0x%08lx", sz / 1048576.0, (int)ht, (unsigned long)hr, (unsigned long)D.d->GetDeviceRemovedReason()); }   // [switchfix]
    return SUCCEEDED(hr);
}
static bool RdFile(const std::string& p, std::vector<unsigned char>& o) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false; _fseeki64(f, 0, SEEK_END); long long s = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
    o.resize((size_t)s); const bool ok = fread(o.data(), 1, (size_t)s, f) == (size_t)s; fclose(f); return ok;
}

static bool Init(uint32_t lo, int32_t hi) {
    wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH);
    ComPtr<IDXGIFactory4> fac; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) { Msg("dxgi factory failed"); return false; }
    LUID l; l.LowPart = lo; l.HighPart = hi; ComPtr<IDXGIAdapter1> ad;
    if (FAILED(fac->EnumAdapterByLuid(l, IID_PPV_ARGS(&ad)))) { Msg("adapter LUID %08x:%08x not found", hi, lo); return false; }
    DXGI_ADAPTER_DESC1 ds{}; ad->GetDesc1(&ds); ad.As(&g_ad);   // [switchfix2]
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&D.d)))) { Msg("D3D12CreateDevice failed"); return false; }
    D3D12_FEATURE_DATA_SHADER_MODEL sm{}; sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6A;
    const HRESULT hs = D.d->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{}; const HRESULT hl = D.d->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof la);
    Msg("linalg host %s pid %lu on %s; D3D12Core %s; d3d12 %s; SM query hr 0x%08lx highest 0x%X; LinAlg tier hr 0x%08lx tier 0x%X", U8(exe).c_str(), GetCurrentProcessId(), U8(ds.Description).c_str(),
        ModInfo(L"D3D12Core.dll").c_str(), ModInfo(L"d3d12.dll").c_str(), (unsigned long)hs, (unsigned)sm.HighestShaderModel, (unsigned long)hl, (unsigned)la.LinearAlgebraTier);
    char fenv[8] = {}; const bool forceHlsl = GetEnvironmentVariableA("OPENNR_FORCE_HLSL", fenv, sizeof fenv) > 0 && fenv[0] == '1';
    g_hasSm610 = !forceHlsl && SUCCEEDED(hs) && sm.HighestShaderModel >= (D3D_SHADER_MODEL)0x6A && SUCCEEDED(hl) && la.LinearAlgebraTier > 0;
    if (!g_hasSm610) {
        Msg("SM 6.10 / LinAlg unavailable%s -> will use standard HLSL cs_6_2 fallback (plan_plain.txt + cso_cs62\\)", forceHlsl ? " (OPENNR_FORCE_HLSL=1)" : "");
    }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    if (FAILED(D.d->CreateCommandQueue(&qd, IID_PPV_ARGS(&D.q))) || FAILED(D.d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&D.f)))) { Msg("queue/fence failed"); return false; }
    D.q->SetName(L"OpenNR LinAlg host queue"); D.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); D.q->GetTimestampFrequency(&D.tsFreq);
    if (FAILED(D.d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&D.ca))) || FAILED(D.d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, D.ca.Get(), nullptr, IID_PPV_ARGS(&D.cl)))) { Msg("command list failed"); return false; }
    // root signature: table { SRV t0 weights, UAV u0 arena, UAV u1 io } (same as the standalone enhancer bench)
    D3D12_DESCRIPTOR_RANGE rg[2] = {}; rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 1; rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 2; rg[1].OffsetInDescriptorsFromTableStart = 1;
    D3D12_ROOT_PARAMETER rp{}; rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp.DescriptorTable.NumDescriptorRanges = 2; rp.DescriptorTable.pDescriptorRanges = rg;
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 1; rsd.pParameters = &rp; ComPtr<ID3DBlob> sig, er;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er)) || FAILED(D.d->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&D.rs)))) { Msg("root signature failed"); return false; }
    return true;
}
static void FreeCtx(uint64_t id) {
    auto it = g_ctx.find(id); if (it == g_ctx.end()) return;
    for (HANDLE x : it->second.outH) if (x) CloseHandle(x);
    g_ctx.erase(it);
}
static bool CmdOpen() {
    if (DevLost("open")) return false;   // [switchfix]
    FreeCtx(S->ctxId); CtxB& c = g_ctx[S->ctxId];
    c.res.resize(std::max<uint32_t>(S->nBuf, 11)); int n = 0;
    for (uint32_t i = 0; i < S->nBuf && i < (uint32_t)kMaxBuf; i++) {
        if (!S->bufName[i][0]) continue;
        HANDLE h = nullptr;
        if (FAILED(D.d->OpenSharedHandleByName(S->bufName[i], GENERIC_ALL, &h)) || !h) { Msg("open shared %s failed", U8(S->bufName[i]).c_str()); return false; }
        HRESULT hr = D.d->OpenSharedHandle(h, IID_PPV_ARGS(&c.res[i]));
        if (FAILED(hr)) {   // shared heap (OPENNR_SHARE_MODE=2): place a buffer over the whole heap
            ComPtr<ID3D12Heap> hp; hr = D.d->OpenSharedHandle(h, IID_PPV_ARGS(&hp));
            if (SUCCEEDED(hr)) { const D3D12_HEAP_DESC hd = hp->GetDesc();
                D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, hd.SizeInBytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
                hr = D.d->CreatePlacedResource(hp.Get(), 0, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&c.res[i])); }
        }
        CloseHandle(h);
        if (FAILED(hr)) { Msg("OpenSharedHandle buffer %u hr 0x%08lx", i, (unsigned long)hr); return false; }
        n++;
    }
    int nOut = 0;
    for (int j = 0; j < 3; j++) {   // outputs are created here (the writer) and opened by the plugin, as in OpenNR_DmlHost.exe
        if (!S->outCreate[j][0]) continue;
        const int idx = 8 + j; if (idx >= (int)c.res.size()) c.res.resize(idx + 1);
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, S->outCreateBytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
        HRESULT hr = D.d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&c.res[idx]));
        if (SUCCEEDED(hr)) hr = D.d->CreateSharedHandle(c.res[idx].Get(), nullptr, GENERIC_ALL, S->outCreate[j], &c.outH[j]);
        if (FAILED(hr)) { Msg("create shared output %d failed 0x%08lx", j, (unsigned long)hr); return false; }
        nOut++;
    }
    for (int k = 0; k < 2; k++) {
        const wchar_t* nm = k ? S->fenceOut : S->fenceIn; if (!nm[0]) continue;
        HANDLE h = nullptr; ComPtr<ID3D12Fence>& f = k ? c.fOut : c.fIn;
        if (FAILED(D.d->OpenSharedHandleByName(nm, GENERIC_ALL, &h)) || !h || FAILED(D.d->OpenSharedHandle(h, IID_PPV_ARGS(&f)))) { if (h) CloseHandle(h); Msg("open shared fence %d failed", k); return false; }
        CloseHandle(h);
    }
    Msg("opened %d shared buffers, created %d shared outputs%s for ctx %llx", n, nOut, c.fIn && c.fOut ? " + 2 shared fences" : "", (unsigned long long)S->ctxId);
    return true;
}
static std::map<std::string, std::string> ReadManifest(const std::wstring& p) {
    std::map<std::string, std::string> kv; std::ifstream f(p); std::string line;
    while (std::getline(f, line)) { if (!line.empty() && line.back() == '\r') line.pop_back(); if (line.empty() || line[0] == '#') continue; auto e = line.find('='); if (e == std::string::npos) continue;
        kv[line.substr(0, e)] = line.substr(e + 1); }
    return kv;
}
static bool LoadNet(const std::wstring& path, std::unique_ptr<Net>& out) {   // [switchfix] builds into 'out', never touches g_net
    g_lastHr = S_OK; auto t0 = std::chrono::steady_clock::now();
    auto kv = ReadManifest(path);
    if (kv.find("plan") == kv.end()) { Msg("%s: no plan= line (not a .linalg manifest)", U8(path).c_str()); return false; }
    std::string dir = U8(path); dir = dir.substr(0, dir.find_last_of("\\/") + 1);
    std::string pd = kv["plan"]; if (!(pd.size() > 1 && pd[1] == ':')) pd = dir + pd; if (pd.back() != '\\') pd += "\\";
    auto N = std::make_unique<Net>(); N->path = path; N->planDir = pd; N->tag = kv.count("tag") ? kv["tag"] : "?";
    if (kv.count("type") && kv["type"] == "flux2_diffuser") {
        N->isDiffuser = true; N->W = 1920; N->H = 1080; N->voxC = 9; N->outB = 3ull * 1920ull * 1080ull * 4ull;
        N->diff = std::make_unique<DiffuserEngine>();
        if (g_ad) {
            DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
            if (SUCCEEDED(g_ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi))) {
                const UINT64 need = 3700ull << 20, freeB = vi.Budget > vi.CurrentUsage ? vi.Budget - vi.CurrentUsage : 0;
                if (need > freeB) { g_lastHr = E_OUTOFMEMORY; Msg("not enough GPU memory for diffuser %s: needs ~%.0f MB, %.0f MB left of budget %.0f MB", U8(path).c_str(), need/1048576.0, freeB/1048576.0, vi.Budget/1048576.0); return false; }
            }
        }
        std::string derr;
        if (!N->diff->Load(D.d.Get(), D.q.Get(), D.ca.Get(), D.cl.Get(), D.f.Get(), D.fv, D.ev, pd, g_hasSm610, derr)) {
            Msg("diffuser load failed (%s): %s", pd.c_str(), derr.c_str()); return false;
        }
        if (!MkBuf(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->ts)) return false;
        D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 }; D.d->CreateQueryHeap(&qd, IID_PPV_ARGS(&N->qh));
        Msg("loaded diffuser %s: %s (sm610=%d), VRAM %.0f MB, %.0f ms", U8(path).c_str(), N->tag.c_str(), (int)N->diff->useSm610, N->diff->TotalVramBytes()/1048576.0,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        out = std::move(N); return true;
    }
    auto parsePlan = [&](const std::string& planFile) -> bool {
        N->ops.clear(); N->arenaB = N->ioB = N->outOff = N->outB = 0; N->zeroGroups = 0; N->zeroCso.clear(); N->nL = 0;
        std::ifstream f(pd + planFile); if (!f) return false;
        std::string line;
        while (std::getline(f, line)) { std::istringstream ss(line); std::string k; ss >> k;
            if (k == "arena") ss >> N->arenaB; else if (k == "io") ss >> N->ioB; else if (k == "zero") ss >> N->zeroCso >> N->zeroGroups;
            else if (k == "output") ss >> N->outOff >> N->outB;
            else if (k == "op") { Op o; ss >> o.name >> o.kind >> o.cso >> o.groups >> o.macs; N->ops.push_back(o); } }
        return !N->ops.empty() && N->arenaB && N->ioB && N->outB;
    };
    bool useHlslFallback = !g_hasSm610;
    std::string csoSub = useHlslFallback ? "cso_cs62\\" : "cso\\";
    if (!useHlslFallback) {
        if (!parsePlan("plan_linalg.txt")) { Msg("missing %splan_linalg.txt", pd.c_str()); return false; }
    } else {
        if (!parsePlan("plan_plain.txt")) { Msg("missing %splan_plain.txt (needed for HLSL cs_6_2 fallback)", pd.c_str()); return false; }
    }
    {   std::ifstream f(pd + "io_layout.txt"); if (!f) { Msg("missing %sio_layout.txt", pd.c_str()); return false; }
        std::string line;
        while (std::getline(f, line)) { std::istringstream s(line); std::string k; s >> k;
            if (k == "in") { InSlot x; s >> x.name >> x.off >> x.bytes; N->ins.push_back(x); } else if (k == "size") s >> N->W >> N->H; else if (k == "voxc") s >> N->voxC; } }
    if (N->ops.empty() || !N->arenaB || !N->ioB || !N->outB || N->ins.empty() || !N->W) { Msg("plan in %s incomplete", pd.c_str()); return false; }
    std::vector<unsigned char> wb; if (!RdFile(pd + "weights.bin", wb)) { Msg("missing %sweights.bin", pd.c_str()); return false; }
    const UINT64 wsz = (wb.size() + 255) / 256 * 256;
    ComPtr<ID3D12Resource> up;
    if (g_ad) {   // [switchfix2] an allocation that does not fit removes the device on this driver: refuse it up front
        DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
        if (SUCCEEDED(g_ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi))) {
            const UINT64 need = N->arenaB + N->ioB + wsz + (64ull << 20), freeB = vi.Budget > vi.CurrentUsage ? vi.Budget - vi.CurrentUsage : 0;
            if (need > freeB) { g_lastHr = E_OUTOFMEMORY; Msg("not enough GPU memory for %s: needs %.0f MB, %.0f MB left of this process's budget %.0f MB (in use %.0f MB)", U8(path).c_str(),
                need / 1048576.0, freeB / 1048576.0, vi.Budget / 1048576.0, vi.CurrentUsage / 1048576.0); return false; }
        }
    }
    if (!MkBuf(N->arenaB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, N->arena)
        || !MkBuf(N->ioB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, N->io)
        || !MkBuf(wsz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, N->wbuf)
        || !MkBuf(wsz + 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up)
        || !MkBuf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, N->one)
        || !MkBuf(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, N->ts)) { Msg("buffer allocation failed (arena %.0f MB, io %.0f MB)", N->arenaB / 1048576.0, N->ioB / 1048576.0); return false; }
    { char* p = nullptr; up->Map(0, nullptr, (void**)&p); memcpy(p, wb.data(), wb.size()); up->Unmap(0, nullptr); }
    { float* p = nullptr; N->one->Map(0, nullptr, (void**)&p); p[0] = 1.0f; N->one->Unmap(0, nullptr); }   // strength (the DML host feeds a CPU 1.0 too)
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    if (FAILED(D.d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&N->heap)))) { Msg("descriptor heap failed"); return false; }
    { const UINT inc = D.d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV); D3D12_CPU_DESCRIPTOR_HANDLE c = N->heap->GetCPUDescriptorHandleForHeapStart();
      D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.Format = DXGI_FORMAT_R32_TYPELESS; v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW; v.Buffer.NumElements = (UINT)(wsz / 4);
      D.d->CreateShaderResourceView(N->wbuf.Get(), &v, c); c.ptr += inc;
      D3D12_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER; u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW; u.Buffer.NumElements = (UINT)(N->arenaB / 4);
      D.d->CreateUnorderedAccessView(N->arena.Get(), nullptr, &u, c); c.ptr += inc; u.Buffer.NumElements = (UINT)(N->ioB / 4); D.d->CreateUnorderedAccessView(N->io.Get(), nullptr, &u, c); }
    D3D12_QUERY_HEAP_DESC qd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 }; D.d->CreateQueryHeap(&qd, IID_PPV_ARGS(&N->qh));
    auto compilePsos = [&](const std::string& sub) -> bool {
        std::map<std::string, ComPtr<ID3D12PipelineState>> cache;
        auto getPso = [&](const std::string& cso, HRESULT& hr) -> ComPtr<ID3D12PipelineState> {
            auto it = cache.find(cso); if (it != cache.end()) { hr = S_OK; return it->second; }
            std::vector<unsigned char> bl; if (!RdFile(pd + sub + cso, bl)) { hr = HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND); return nullptr; }
            D3D12_COMPUTE_PIPELINE_STATE_DESC p{}; p.pRootSignature = D.rs.Get(); p.CS.pShaderBytecode = bl.data(); p.CS.BytecodeLength = bl.size();
            ComPtr<ID3D12PipelineState> ps; hr = D.d->CreateComputePipelineState(&p, IID_PPV_ARGS(&ps)); if (SUCCEEDED(hr)) cache[cso] = ps; return ps; };
        HRESULT hr = S_OK; N->zpso = getPso(N->zeroCso, hr); if (!N->zpso) { Msg("PSO zero (%s%s) failed 0x%08lx", sub.c_str(), N->zeroCso.c_str(), (unsigned long)hr); return false; }
        int ok = 0, fail = 0; N->nL = 0;
        for (auto& o : N->ops) { o.pso = getPso(o.cso, hr); if (o.kind == "L") N->nL++; if (o.pso) ok++; else { fail++; Msg("PSO FAIL %s (%s%s) hr 0x%08lx", o.name.c_str(), sub.c_str(), o.cso.c_str(), (unsigned long)hr); } }
        Msg("PSO (%s): %d ok, %d failed (%d LinAlg ops)", sub.c_str(), ok, fail, N->nL);
        return fail == 0;
    };
    if (!compilePsos(csoSub)) {
        if (!useHlslFallback && parsePlan("plan_plain.txt")) {
            Msg("SM 6.10 PSO failed -> falling back to standard HLSL cs_6_2 (plan_plain.txt + cso_cs62\\)");
            useHlslFallback = true; csoSub = "cso_cs62\\";
            if (!compilePsos(csoSub)) return false;
        } else {
            return false;
        }
    }
    // weights upload + arena zero (borders of every activation stay zero: kernels rewrite only interiors)
    D.cl->CopyBufferRegion(N->wbuf.Get(), 0, up.Get(), 0, wsz);
    ID3D12DescriptorHeap* hs[] = { N->heap.Get() }; D.cl->SetDescriptorHeaps(1, hs); D.cl->SetComputeRootSignature(D.rs.Get()); D.cl->SetComputeRootDescriptorTable(0, N->heap->GetGPUDescriptorHandleForHeapStart());
    D.cl->SetPipelineState(N->zpso.Get()); D.cl->Dispatch(std::min<UINT>(N->zeroGroups, 65535u), (N->zeroGroups + 65534u) / 65535u, 1);
    if (!Submit()) { Msg("init submit failed"); return false; }
    const HRESULT rr = D.d->GetDeviceRemovedReason(); if (rr != S_OK) { Msg("device removed 0x%08lx", (unsigned long)rr); return false; }
    Msg("loaded %s: plan %s (tag %s), %zu ops, arena %.1f MB, io %.1f MB, weights %zu B, %dx%d, %.0f ms", U8(path).c_str(), pd.c_str(), N->tag.c_str(), N->ops.size(),
        N->arenaB / 1048576.0, N->ioB / 1048576.0, wb.size(), N->W, N->H, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    out = std::move(N);
    return true;
}
static bool CmdLoad() {
    S->stMaxD = -1; S->stBad = 0;
    if (DevLost("load")) return false;   // [switchfix]
    if (!g_net || g_net->path != S->model) {   // [switchfix3] free first (as the original helper), reload the previous net if the new one fails
        const std::wstring keep = g_net ? g_net->path : std::wstring();
        if (g_net) { WaitGpu(); g_net.reset(); }
        std::unique_ptr<Net> nn;
        bool ok = LoadNet(S->model, nn);
        if (ok && (S->W != nn->W || S->H != nn->H)) { Msg("plan is %dx%d, plugin asks %dx%d", nn->W, nn->H, S->W, S->H); nn.reset(); ok = false; }
        if (!ok) {
            if (!keep.empty() && !DevLost("load")) {
                std::unique_ptr<Net> back;
                if (LoadNet(keep, back)) { g_net = std::move(back); Msg("switch failed: previous net %s reloaded and keeps running", U8(keep).c_str()); }
                else Msg("switch failed and the previous net %s could not be reloaded", U8(keep).c_str());
            }
            return false;
        }
        g_net = std::move(nn);
    } else Msg("net cached");
    if (S->W != g_net->W || S->H != g_net->H) { Msg("plan is %dx%d, plugin asks %dx%d", g_net->W, g_net->H, S->W, S->H); return false; }
    static const char* names[] = { "rgb", "gdepth", "vox", "strength", "hist", "has" };
    S->nIn = 6; for (int i = 0; i < 6; i++) snprintf(S->inName[i], sizeof S->inName[i], "%s", names[i]);
    snprintf(S->outName, sizeof S->outName, "delta"); S->voxC = g_net->voxC;
    return true;
}
static void Recordrun(Net& N, CtxB& c) {
    ID3D12GraphicsCommandList* l = D.cl.Get();
    for (auto& x : N.ins) {
        if (x.name == "strength") { l->CopyBufferRegion(N.io.Get(), x.off, N.one.Get(), 0, 4); continue; }
        int b = -2; for (int i = 0; i < S->nIn; i++) if (x.name == S->inName[i]) b = S->inBuf[i];
        if (b < 0 || b >= (int)c.res.size() || !c.res[b]) continue;   // not bound: keeps the previous contents (never happens with the OpenNR plugin)
        l->CopyBufferRegion(N.io.Get(), x.off, c.res[b].Get(), 0, x.bytes);
    }
    D3D12_RESOURCE_BARRIER t{}; t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; t.Transition.pResource = N.io.Get(); t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    t.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; t.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; l->ResourceBarrier(1, &t);
    ID3D12DescriptorHeap* hs[] = { N.heap.Get() }; l->SetDescriptorHeaps(1, hs); l->SetComputeRootSignature(D.rs.Get()); l->SetComputeRootDescriptorTable(0, N.heap->GetGPUDescriptorHandleForHeapStart());
    D3D12_RESOURCE_BARRIER u{}; u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    if (N.qh) l->EndQuery(N.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    for (auto& o : N.ops) { l->SetPipelineState(o.pso.Get()); l->Dispatch(std::min<UINT>(o.groups, 65535u), (o.groups + 65534u) / 65535u, 1); l->ResourceBarrier(1, &u); }
    if (N.qh) { l->EndQuery(N.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1); l->ResolveQueryData(N.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, N.ts.Get(), 0); }
    t.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; t.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE; l->ResourceBarrier(1, &t);
    l->CopyBufferRegion(c.res[S->outBuf].Get(), 0, N.io.Get(), N.outOff, N.outB);
}
static bool CmdRun() {
    auto ic = g_ctx.find(S->ctxId);
    if (DevLost("run")) return false;   // [switchfix]
    if (ic == g_ctx.end() || !g_net || g_net->path != S->model) { Msg("run: ctx or net not open (loaded: %s)", g_net ? U8(g_net->path).c_str() : "none"); return false; }
    CtxB& c = ic->second; Net& N = *g_net;
    if (S->W != N.W || S->H != N.H) { Msg("run: %dx%d != plan %dx%d", S->W, S->H, N.W, N.H); return false; }
    if (S->outBuf < 0 || S->outBuf >= (int)c.res.size() || !c.res[S->outBuf]) { Msg("run: out buffer not open"); return false; }
    auto t0 = std::chrono::steady_clock::now();
    if (N.isDiffuser) {
        ID3D12Resource *rgbR = nullptr, *depR = nullptr;
        for (int i = 0; i < S->nIn; i++) {
            int b_ = S->inBuf[i]; if (b_ < 0 || b_ >= (int)c.res.size() || !c.res[b_]) continue;
            if (strcmp(S->inName[i], "rgb") == 0) rgbR = c.res[b_].Get();
            else if (strcmp(S->inName[i], "gdepth") == 0) depR = c.res[b_].Get();
        }
        double gpuMs = 0.0;
        bool ok = N.diff->RunChunked(D.q.Get(), D.ca.Get(), D.cl.Get(), D.f.Get(), D.fv, D.ev,
            rgbR, depR, c.res[S->outBuf].Get(), c.fIn.Get(), S->waitIn, c.fOut.Get(), S->sigOut,
            true, gpuMs, N.qh.Get(), N.ts.Get(), D.tsFreq);
        if (DevLost("run")) return false;
        if (!ok) { Msg("diffuser RunChunked failed"); return false; }
        S->runMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        S->gpuMs = (float)gpuMs; N.runs++;
        if (N.runs == 1 || N.runs % 10 == 0) Msg("diffuser run %llu: GPU %.1f ms, wall %.1f ms (sm610=%d)", (unsigned long long)N.runs, S->gpuMs, S->runMs, (int)N.diff->useSm610);
        if (S->check) {
            static ComPtr<ID3D12Resource> rb; if (rb && rb->GetDesc().Width < N.outB) rb.Reset();
            if (rb || MkBuf(N.outB, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rb)) {
                D.cl->CopyBufferRegion(rb.Get(), 0, c.res[S->outBuf].Get(), 0, N.outB);
                if (Submit()) { void* p = nullptr; D3D12_RANGE r{ 0, (SIZE_T)N.outB };
                    if (SUCCEEDED(rb->Map(0, &r, &p))) { const uint32_t* u = (const uint32_t*)p; uint32_t nf = 0, hg = 0, sum = 0;
                        for (UINT64 i = 0; i < N.outB / 4; i++) { float f; memcpy(&f, &u[i], 4); if (!std::isfinite(f)) nf++; else if (std::fabs(f) > 1e4f) hg++; sum += u[i]; }
                        S->chkNonFinite = nf; S->chkHuge = hg; S->chkSum = sum; D3D12_RANGE w{ 0, 0 }; rb->Unmap(0, &w); } }
            }
        }
        return true;
    }
    Recordrun(N, c);
    if (FAILED(D.cl->Close())) { Msg("run: Close failed"); D.ca->Reset(); D.cl->Reset(D.ca.Get(), nullptr); DevLost("run"); return false; }   // [switchfix] reset the list
    bool ok = true;
    if (c.fIn && FAILED(D.q->Wait(c.fIn.Get(), S->waitIn))) { Msg("queue Wait(fenceIn) failed"); ok = false; }
    if (ok) { ID3D12CommandList* l[] = { D.cl.Get() }; D.q->ExecuteCommandLists(1, l); }
    if (ok && c.fOut && FAILED(D.q->Signal(c.fOut.Get(), S->sigOut))) { Msg("queue Signal(fenceOut) failed"); ok = false; }
    if (ok) ok = WaitGpu();
    D.ca->Reset(); D.cl->Reset(D.ca.Get(), nullptr);
    if (DevLost("run")) return false;   // [switchfix] a removed device 'completes' every wait
    if (!ok) { const HRESULT rr = D.d->GetDeviceRemovedReason(); Msg("run: GPU wait failed (device removed reason 0x%08lx)", (unsigned long)rr); return false; }
    S->runMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    { UINT64* ts = nullptr; D3D12_RANGE r{ 0, 16 }; if (SUCCEEDED(N.ts->Map(0, &r, (void**)&ts))) { S->gpuMs = (float)((double)(ts[1] - ts[0]) * 1000.0 / (double)D.tsFreq); D3D12_RANGE w{ 0, 0 }; N.ts->Unmap(0, &w); } }
    N.runs++;
    if (N.runs == 1 || N.runs % 600 == 0) Msg("run %llu: net GPU %.3f ms, host call %.2f ms", (unsigned long long)N.runs, S->gpuMs, S->runMs);
    if (S->check) {   // host-side view of the output (own device), as in OpenNR_DmlHost.exe
        static ComPtr<ID3D12Resource> rb; if (rb && rb->GetDesc().Width < N.outB) rb.Reset();   // [switchfix] re-made if a bigger net is loaded
        if (rb || MkBuf(N.outB, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rb)) {
            D.cl->CopyBufferRegion(rb.Get(), 0, c.res[S->outBuf].Get(), 0, N.outB);
            if (Submit()) { void* p = nullptr; D3D12_RANGE r{ 0, (SIZE_T)N.outB };
                if (SUCCEEDED(rb->Map(0, &r, &p))) { const uint32_t* u = (const uint32_t*)p; uint32_t nf = 0, hg = 0, sum = 0;
                    for (UINT64 i = 0; i < N.outB / 4; i++) { float f; memcpy(&f, &u[i], 4); if (!std::isfinite(f)) nf++; else if (std::fabs(f) > 1e4f) hg++; sum += u[i]; }
                    S->chkNonFinite = nf; S->chkHuge = hg; S->chkSum = sum;
                    char dir[MAX_PATH] = {}; if (GetEnvironmentVariableA("OPENNR_DMLCHECK_DIR", dir, MAX_PATH)) {
                        char fn[MAX_PATH + 64]; snprintf(fn, sizeof fn, "%s\\linalg_host_delta_%llu.f32", dir, (unsigned long long)S->sigOut); FILE* f = fopen(fn, "wb"); if (f) { fwrite(p, 1, (size_t)N.outB, f); fclose(f); } }
                    D3D12_RANGE w{ 0, 0 }; rb->Unmap(0, &w); } }
        }
    }
    return true;
}
int wmain(int argc, wchar_t** argv) {
    if (argc < 4) return 2;
    const uint32_t ppid = (uint32_t)_wtoi(argv[1]); const uint32_t lo = (uint32_t)wcstoul(argv[2], nullptr, 10); const int32_t hi = (int32_t)wcstol(argv[3], nullptr, 10);
    wchar_t ns[128], nr[128], nd[128]; Names(ppid, ns, nr, nd, 128);
    HANDLE parent = OpenProcess(SYNCHRONIZE, FALSE, ppid);
    HANDLE map = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, ns); HANDLE req = OpenEventW(EVENT_ALL_ACCESS, FALSE, nr), done = OpenEventW(EVENT_ALL_ACCESS, FALSE, nd);
    if (!parent || !map || !req || !done) return 3;
    S = (Shm*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shm)); if (!S) return 4;
    const bool ok = Init(lo, hi);
    S->status = ok ? 0 : 1; snprintf(S->msg, sizeof S->msg, "%s", g_msg.c_str()); g_msg.clear(); SetEvent(done);
    if (!ok) return 5;
    HANDLE hs[2] = { req, parent };
    for (;;) {
        const DWORD w = WaitForMultipleObjects(2, hs, FALSE, INFINITE);
        if (w != WAIT_OBJECT_0) break;   // parent gone or error
        bool r = false; const uint32_t cmd = S->cmd;
        if (cmd == CMD_OPEN) r = CmdOpen(); else if (cmd == CMD_LOAD) r = CmdLoad(); else if (cmd == CMD_RUN) r = CmdRun();
        else if (cmd == CMD_CLOSE) { WaitGpu(); FreeCtx(S->ctxId); r = true; }
        else if (cmd == CMD_TEST_REMOVE) { char e[4] = {}; ComPtr<ID3D12Device5> d5;   // [switchfix] test aid, off unless the env var is set
            if (GetEnvironmentVariableA("OPENNR_LINALG_TESTCMDS", e, 4) && e[0] == '1' && SUCCEEDED(D.d.As(&d5))) { d5->RemoveDevice(); Msg("test: RemoveDevice called"); r = true; } else Msg("test commands off"); } else if (cmd == CMD_QUIT) { S->status = 0; SetEvent(done); break; }
        S->status = r ? ST_OK : g_lost ? ST_DEVICE_LOST : ST_FAIL; snprintf(S->msg, sizeof S->msg, "%s", g_msg.c_str()); g_msg.clear();
        SetEvent(done);
    }
    WaitGpu();
    std::vector<uint64_t> ids; for (auto& c : g_ctx) ids.push_back(c.first); for (auto id : ids) FreeCtx(id);
    return 0;
}
