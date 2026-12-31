// [dmlhost 2026-11-28] OpenNR_DmlHost.exe: ONNX Runtime + DirectML outside the game process (see dml_host_proto.h).
// Usage (started by OpenNR.dll): OpenNR_DmlHost.exe <parent pid> <adapter luid low> <adapter luid high>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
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
#include <algorithm>
#include "onnxruntime_c_api.h"
#include "dml_provider_factory.h"
#include <DirectML.h>
#include "dml_host_proto.h"
using Microsoft::WRL::ComPtr;
using namespace dmlhost;
#ifdef OPENNR_HOST_AGILITY   // test variant: Agility SDK runtime from .\D3D12\ (same runtime as a game that ships Agility)
extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = OPENNR_HOST_AGILITY; __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }
#endif
static const OrtApi* ORT = nullptr; static const OrtDmlApi* DML = nullptr; static OrtEnv* g_env = nullptr;
static Shm* S = nullptr;
static std::string g_msg;
static void Msg(const char* fmt, ...) { char b[1024]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap); if (!g_msg.empty()) g_msg += "\n"; g_msg += b; }
static bool Ok(OrtStatus* s, const char* w) { if (!s) return true; Msg("ORT error in %s: %s", w, ORT->GetErrorMessage(s)); ORT->ReleaseStatus(s); return false; }
static std::string Ver(const wchar_t* path) {
    DWORD h = 0, n = GetFileVersionInfoSizeW(path, &h); if (!n) return "?";
    std::vector<char> b(n); VS_FIXEDFILEINFO* fi = nullptr; UINT l = 0;
    if (!GetFileVersionInfoW(path, 0, n, b.data()) || !VerQueryValueW(b.data(), L"\\", (void**)&fi, &l) || !fi) return "?";
    char s[64]; snprintf(s, sizeof s, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS)); return s;
}
static std::string ModInfo(const wchar_t* name) {
    HMODULE m = GetModuleHandleW(name); if (!m) return std::string("not loaded");
    wchar_t p[MAX_PATH]; GetModuleFileNameW(m, p, MAX_PATH); char a[MAX_PATH * 2]; WideCharToMultiByte(CP_UTF8, 0, p, -1, a, sizeof a, nullptr, nullptr);
    return std::string(a) + " " + Ver(p);
}
struct Dev { ComPtr<ID3D12Device> d; ComPtr<ID3D12CommandQueue> q; ComPtr<ID3D12Fence> f; uint64_t fv = 0; HANDLE ev = nullptr; ComPtr<IDMLDevice> dml; } D;
struct CtxB { std::vector<ComPtr<ID3D12Resource>> res; std::vector<void*> alloc; ComPtr<ID3D12Fence> fIn, fOut;
    HANDLE outH[3] = {}; };
static std::map<uint64_t, CtxB> g_ctx;
struct Sess { OrtSession* s = nullptr; std::vector<std::string> in; std::string out; int voxC = 0; uint64_t use = 0; };
static std::map<std::wstring, Sess> g_sess; static uint64_t g_tick = 0;
static OrtMemoryInfo *g_gpuMi = nullptr, *g_cpuMi = nullptr; static OrtRunOptions* g_ro = nullptr;
static bool WaitGpu() { const uint64_t v = ++D.fv; if (FAILED(D.q->Signal(D.f.Get(), v))) return false; if (D.f->GetCompletedValue() >= v) return true; D.f->SetEventOnCompletion(v, D.ev); return WaitForSingleObject(D.ev, 5000) == WAIT_OBJECT_0; }

static bool Init(uint32_t lo, int32_t hi) {
    wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH); std::wstring dir(exe); dir = dir.substr(0, dir.find_last_of(L'\\') + 1);
    HMODULE dmlDll = LoadLibraryExW((dir + L"DirectML.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    HMODULE ortDll = LoadLibraryExW((dir + L"onnxruntime.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dmlDll || !ortDll) { Msg("DirectML.dll / onnxruntime.dll not loaded from host dir (err %lu)", GetLastError()); return false; }
    auto gb = (const OrtApiBase* (*)())GetProcAddress(ortDll, "OrtGetApiBase"); if (!gb) return false;
    ORT = gb()->GetApi(ORT_API_VERSION); if (!ORT) { Msg("ORT api %d unsupported", ORT_API_VERSION); return false; }
    if (ORT->GetExecutionProviderApi("DML", ORT_API_VERSION, (const void**)&DML) || !DML) { Msg("no DML EP"); return false; }
    if (ORT->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "OpenNR_DmlHost", &g_env)) return false;
    ComPtr<IDXGIFactory4> fac; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) { Msg("dxgi factory failed"); return false; }
    LUID l; l.LowPart = lo; l.HighPart = hi; ComPtr<IDXGIAdapter1> ad;
    if (FAILED(fac->EnumAdapterByLuid(l, IID_PPV_ARGS(&ad)))) { Msg("adapter LUID %08x:%08x not found", hi, lo); return false; }
    DXGI_ADAPTER_DESC1 ds{}; ad->GetDesc1(&ds); char an[256]; WideCharToMultiByte(CP_UTF8, 0, ds.Description, -1, an, sizeof an, nullptr, nullptr);
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&D.d)))) { Msg("D3D12CreateDevice failed"); return false; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    if (FAILED(D.d->CreateCommandQueue(&qd, IID_PPV_ARGS(&D.q))) || FAILED(D.d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&D.f)))) { Msg("queue/fence failed"); return false; }
    D.q->SetName(L"OpenNR DML host queue"); D.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto dc = (decltype(&DMLCreateDevice))GetProcAddress(dmlDll, "DMLCreateDevice");
    if (!dc || FAILED(dc(D.d.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&D.dml)))) { Msg("DMLCreateDevice failed"); return false; }
    ORT->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &g_gpuMi); ORT->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_cpuMi); ORT->CreateRunOptions(&g_ro);
    char en[MAX_PATH]; WideCharToMultiByte(CP_UTF8, 0, exe, -1, en, sizeof en, nullptr, nullptr);
    Msg("host %s pid %lu on %s; onnxruntime %s; DirectML %s; D3D12Core %s; d3d12 %s", en, GetCurrentProcessId(), an, gb()->GetVersionString(),
        ModInfo(L"DirectML.dll").c_str(), ModInfo(L"D3D12Core.dll").c_str(), ModInfo(L"d3d12.dll").c_str());
    return true;
}
static void FreeCtx(uint64_t id) {
    auto it = g_ctx.find(id); if (it == g_ctx.end()) return;
    for (auto a : it->second.alloc) if (a) DML->FreeGPUAllocation(a);
    for (HANDLE x : it->second.outH) if (x) CloseHandle(x);
    g_ctx.erase(it);
}
static bool CmdOpen() {
    FreeCtx(S->ctxId); CtxB& c = g_ctx[S->ctxId];
    c.res.resize(S->nBuf); c.alloc.assign(S->nBuf, nullptr);
    int n = 0;
    for (uint32_t i = 0; i < S->nBuf && i < (uint32_t)kMaxBuf; i++) {
        if (!S->bufName[i][0]) continue;
        HANDLE h = nullptr;
        if (FAILED(D.d->OpenSharedHandleByName(S->bufName[i], GENERIC_ALL, &h)) || !h) { char a[200]; WideCharToMultiByte(CP_UTF8, 0, S->bufName[i], -1, a, sizeof a, nullptr, nullptr); Msg("open shared %s failed", a); return false; }
        HRESULT hr = D.d->OpenSharedHandle(h, IID_PPV_ARGS(&c.res[i]));
        if (FAILED(hr)) {   // shared heap (OPENNR_SHARE_MODE=2): place a buffer over the whole heap
            ComPtr<ID3D12Heap> hp; hr = D.d->OpenSharedHandle(h, IID_PPV_ARGS(&hp));
            if (SUCCEEDED(hr)) { const D3D12_HEAP_DESC hd = hp->GetDesc();
                D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, hd.SizeInBytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
                hr = D.d->CreatePlacedResource(hp.Get(), 0, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&c.res[i])); if (i == 0) Msg("buffers are placed in shared heaps"); }
        }
        CloseHandle(h);
        if (FAILED(hr)) { Msg("OpenSharedHandle buffer %u hr 0x%08lx", i, (unsigned long)hr); return false; }
        if (!Ok(DML->CreateGPUAllocationFromD3DResource(c.res[i].Get(), &c.alloc[i]), "alloc")) return false;
        n++;
    }
    // output buffers: created HERE (by the writer) and opened by the plugin. With the plugin as creator, DirectML writes from this
    // process were not visible to the game process (it read a mix of stale lines from older runs plus garbage), while writes by
    // the creating process (the game's pack -> our inputs) were always visible.
    int nOut = 0;
    for (int j = 0; j < 3; j++) {
        if (!S->outCreate[j][0]) continue;
        const int idx = 8 + j; if (idx >= (int)c.res.size()) { c.res.resize(idx + 1); c.alloc.resize(idx + 1, nullptr); }
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, S->outCreateBytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
        HRESULT hr = D.d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&c.res[idx]));
        if (SUCCEEDED(hr)) hr = D.d->CreateSharedHandle(c.res[idx].Get(), nullptr, GENERIC_ALL, S->outCreate[j], &c.outH[j]);
        if (FAILED(hr)) { Msg("create shared output %d failed 0x%08lx", j, (unsigned long)hr); return false; }
        if (!Ok(DML->CreateGPUAllocationFromD3DResource(c.res[idx].Get(), &c.alloc[idx]), "alloc out")) return false;
        nOut++;
    }
    if (nOut) Msg("created %d shared output buffers (%llu bytes each)", nOut, (unsigned long long)S->outCreateBytes);
    for (int k = 0; k < 2; k++) {   // shared fences (cross-process ordering + cache visibility)
        const wchar_t* nm = k ? S->fenceOut : S->fenceIn; if (!nm[0]) continue;
        HANDLE h = nullptr; ComPtr<ID3D12Fence>& f = k ? c.fOut : c.fIn;
        if (FAILED(D.d->OpenSharedHandleByName(nm, GENERIC_ALL, &h)) || !h || FAILED(D.d->OpenSharedHandle(h, IID_PPV_ARGS(&f)))) { if (h) CloseHandle(h); Msg("open shared fence %d failed", k); return false; }
        CloseHandle(h);
    }
    Msg("opened %d shared buffers%s for ctx %llx", n, c.fIn && c.fOut ? " + 2 shared fences" : "", (unsigned long long)S->ctxId);
    return true;
}
static OrtSession* MakeSess(const wchar_t* path) {
    OrtSessionOptions* so = nullptr; OrtSession* s = nullptr;
    if (!Ok(ORT->CreateSessionOptions(&so), "opts")) return nullptr;
    ORT->DisableMemPattern(so); ORT->SetSessionExecutionMode(so, ORT_SEQUENTIAL); ORT->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL);
    bool ok = Ok(DML->SessionOptionsAppendExecutionProvider_DML1(so, D.dml.Get(), D.q.Get()), "dml ep") && Ok(ORT->CreateSession(g_env, path, so, &s), "create session");
    ORT->ReleaseSessionOptions(so);
    if (!ok && s) { ORT->ReleaseSession(s); s = nullptr; }
    return s;
}
// synthetic self-test vs ORT CPU EP (same pattern as the plugin's in-process self-test)
static bool RunCpuIn(OrtSession* se, const Sess& ss, std::vector<std::vector<float>>& buf, std::vector<std::vector<int64_t>>& dims, std::vector<float>& out) {
    std::vector<OrtValue*> v(ss.in.size(), nullptr); std::vector<const char*> nm; bool ok = true;
    for (size_t i = 0; i < ss.in.size() && ok; i++) { nm.push_back(ss.in[i].c_str()); ok = Ok(ORT->CreateTensorWithDataAsOrtValue(g_cpuMi, buf[i].data(), buf[i].size() * 4, dims[i].data(), dims[i].size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v[i]), "st t"); }
    const char* on = ss.out.c_str(); OrtValue* o = nullptr;
    if (ok) ok = Ok(ORT->Run(se, nullptr, nm.data(), v.data(), v.size(), &on, 1, &o), "st run");
    if (ok && o) { float* p = nullptr; OrtTensorTypeAndShapeInfo* ti = nullptr; size_t n = 0; ORT->GetTensorMutableData(o, (void**)&p); ORT->GetTensorTypeAndShape(o, &ti); ORT->GetTensorShapeElementCount(ti, &n); ORT->ReleaseTensorTypeAndShapeInfo(ti); out.assign(p, p + n); }
    if (o) ORT->ReleaseValue(o); for (auto x : v) if (x) ORT->ReleaseValue(x);
    return ok;
}
static void SelfTest(const wchar_t* path, Sess& ss, int W, int H) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> buf; std::vector<std::vector<int64_t>> dims;
    for (auto& nm : ss.in) {
        std::vector<int64_t> dm; int C = 1;
        if (nm == "rgb" || nm == "hist") { C = 3; dm = { 1, 3, H, W }; } else if (nm == "gdepth" || nm == "has") dm = { 1, 1, H, W };
        else if (nm == "vox") { C = ss.voxC; dm = { 1, ss.voxC, H / 8, W / 8 }; } else dm = { 1 };
        size_t n = 1; for (auto x : dm) n *= (size_t)x; std::vector<float> b(n, 1.0f);
        if (dm.size() == 4) { const int w = (int)dm[3], h = (int)dm[2];
            for (int c = 0; c < C; c++) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                const float u = (x + 0.5f) / w, v = (y + 0.5f) / h; float val = 0.5f;
                if (nm == "rgb" || nm == "hist") val = 0.35f + 0.25f * std::sin(9.f * u + c) * std::cos(7.f * v) + (nm == "hist" ? 0.01f : 0.f);
                else if (nm == "gdepth") val = (u > 0.4f && u < 0.6f && v > 0.35f) ? 0.05f : 0.3f + 0.6f * v;
                else if (nm == "vox") val = 0.5f + 0.4f * std::sin(5.f * u + 3.f * v + 1.7f * c);
                else if (nm == "has") val = 1.f;
                b[((size_t)c * h + y) * w + x] = val; } }
        buf.push_back(std::move(b)); dims.push_back(dm);
    }
    std::vector<float> ref, o;
    OrtSessionOptions* so = nullptr; OrtSession* cpu = nullptr; ORT->CreateSessionOptions(&so); ORT->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL); ORT->SetIntraOpNumThreads(so, 4);
    const bool okc = Ok(ORT->CreateSession(g_env, path, so, &cpu), "cpu create") && RunCpuIn(cpu, ss, buf, dims, ref);
    ORT->ReleaseSessionOptions(so); if (cpu) ORT->ReleaseSession(cpu);
    const bool okd = RunCpuIn(ss.s, ss, buf, dims, o);
    S->stBad = 0; S->stMaxD = -1;
    if (okc && okd && o.size() == ref.size()) { double mx = 0; uint32_t bad = 0; for (size_t i = 0; i < o.size(); i++) { if (!std::isfinite(o[i])) { bad++; continue; } mx = std::max(mx, std::fabs((double)o[i] - ref[i])); } S->stMaxD = (float)mx; S->stBad = bad; }
    S->stMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    Msg("host selftest: DML vs CPU max|d| %.4g non-finite %u (%.0f ms) -> %s", S->stMaxD, S->stBad, S->stMs, (S->stMaxD >= 0 && S->stMaxD <= 0.05f && !S->stBad) ? "OK" : "MISMATCH");
}
static bool CmdLoad() {
    auto it = g_sess.find(S->model);
    if (it == g_sess.end()) {
        while (g_sess.size() >= 2) { auto v = g_sess.begin(); for (auto j = g_sess.begin(); j != g_sess.end(); ++j) if (j->second.use < v->second.use) v = j; ORT->ReleaseSession(v->second.s); g_sess.erase(v); }
        Sess ss; ss.s = MakeSess(S->model); if (!ss.s) return false;
        OrtAllocator* al = nullptr; ORT->GetAllocatorWithDefaultOptions(&al); size_t n = 0; ORT->SessionGetInputCount(ss.s, &n);
        for (size_t i = 0; i < n; i++) {
            char* nm = nullptr; ORT->SessionGetInputName(ss.s, i, al, &nm); ss.in.push_back(nm); al->Free(al, nm);
            if (ss.in.back() == "vox") { OrtTypeInfo* ti = nullptr; const OrtTensorTypeAndShapeInfo* t = nullptr; size_t nd = 0; int64_t dm[8] = {};
                if (!ORT->SessionGetInputTypeInfo(ss.s, i, &ti) && !ORT->CastTypeInfoToTensorInfo(ti, &t) && !ORT->GetDimensionsCount(t, &nd) && nd == 4) { ORT->GetDimensions(t, dm, nd); ss.voxC = (int)dm[1]; }
                if (ti) ORT->ReleaseTypeInfo(ti); }
        }
        char* on = nullptr; ORT->SessionGetOutputName(ss.s, 0, al, &on); ss.out = on; al->Free(al, on);
        SelfTest(S->model, ss, S->W, S->H);
        it = g_sess.emplace(S->model, ss).first;
    } else { S->stMaxD = -2; Msg("session cached"); }
    it->second.use = ++g_tick;
    S->nIn = (int)std::min<size_t>(it->second.in.size(), kMaxIn);
    for (int i = 0; i < S->nIn; i++) snprintf(S->inName[i], sizeof S->inName[i], "%s", it->second.in[i].c_str());
    snprintf(S->outName, sizeof S->outName, "%s", it->second.out.c_str()); S->voxC = it->second.voxC;
    return true;
}
static bool CmdRun() {
    auto ic = g_ctx.find(S->ctxId); auto is = g_sess.find(S->model);
    if (ic == g_ctx.end() || is == g_sess.end()) { Msg("run: ctx or session not open"); return false; }
    CtxB& c = ic->second; Sess& ss = is->second; ss.use = ++g_tick;
    const int64_t W = S->W, H = S->H; float one = 1.0f;
    std::vector<OrtValue*> vals; std::vector<const char*> names; bool ok = true;
    for (int i = 0; i < S->nIn && ok; i++) {
        const std::string n = S->inName[i]; OrtValue* v = nullptr; const int b = S->inBuf[i];
        if (b < 0) { int64_t s1[1] = { 1 }; ok = Ok(ORT->CreateTensorWithDataAsOrtValue(g_cpuMi, &one, 4, s1, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v), "t scalar"); }
        else {
            if (b >= (int)c.alloc.size() || !c.alloc[b]) { Msg("run: buffer %d not open", b); ok = false; break; }
            std::vector<int64_t> dm = (n == "rgb" || n == "hist") ? std::vector<int64_t>{ 1, 3, H, W } : (n == "vox") ? std::vector<int64_t>{ 1, (int64_t)S->voxC, H / 8, W / 8 } : std::vector<int64_t>{ 1, 1, H, W };
            size_t cnt = 1; for (auto x : dm) cnt *= (size_t)x;
            ok = Ok(ORT->CreateTensorWithDataAsOrtValue(g_gpuMi, c.alloc[b], cnt * 4, dm.data(), dm.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v), "t in");
        }
        vals.push_back(v); names.push_back(S->inName[i]);
    }
    OrtValue* out = nullptr; int64_t s3[4] = { 1, 3, H, W };
    const UINT64 outBytes = (UINT64)W * H * 12;
    if (ok) { if (S->outBuf < 0 || S->outBuf >= (int)c.alloc.size() || !c.alloc[S->outBuf]) { Msg("run: out buffer not open"); ok = false; }
              else ok = Ok(ORT->CreateTensorWithDataAsOrtValue(g_gpuMi, c.alloc[S->outBuf], (size_t)outBytes, s3, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &out), "t out"); }
    auto t0 = std::chrono::steady_clock::now();
    if (ok && c.fIn && FAILED(D.q->Wait(c.fIn.Get(), S->waitIn))) { Msg("queue Wait(fenceIn) failed"); ok = false; }
    OrtIoBinding* bnd = nullptr;
    if (ok) ok = Ok(ORT->CreateIoBinding(ss.s, &bnd), "binding");
    for (size_t i = 0; ok && i < names.size(); i++) ok = Ok(ORT->BindInput(bnd, names[i], vals[i]), "bind in");
    if (ok) ok = Ok(ORT->BindOutput(bnd, S->outName, out), "bind out");
    if (ok) ok = Ok(ORT->RunWithBinding(ss.s, g_ro, bnd), "run");
    if (ok) ok = Ok(ORT->SynchronizeBoundOutputs(bnd), "sync");
    if (ok && c.fOut && FAILED(D.q->Signal(c.fOut.Get(), S->sigOut))) { Msg("queue Signal(fenceOut) failed"); ok = false; }
    if (ok) ok = WaitGpu();
    if (bnd) ORT->ReleaseIoBinding(bnd);
    if (ok && S->check) {   // host-side view of the output (own device), to tell a host compute error from a cross-process visibility error
        const UINT64 bytes = (UINT64)W * H * 12;
        D3D12_HEAP_PROPERTIES rh{ D3D12_HEAP_TYPE_READBACK };
        D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
        ComPtr<ID3D12Resource> rb; ComPtr<ID3D12CommandAllocator> ca; ComPtr<ID3D12GraphicsCommandList> cl;
        if (SUCCEEDED(D.d->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))
            && SUCCEEDED(D.d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca))) && SUCCEEDED(D.d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl)))) {
            cl->CopyBufferRegion(rb.Get(), 0, c.res[S->outBuf].Get(), 0, bytes); cl->Close();
            ID3D12CommandList* l[] = { cl.Get() }; D.q->ExecuteCommandLists(1, l);
            if (WaitGpu()) { void* p = nullptr; D3D12_RANGE r{ 0, (SIZE_T)bytes };
                if (SUCCEEDED(rb->Map(0, &r, &p))) { const uint32_t* u = (const uint32_t*)p; uint32_t nf = 0, hg = 0, sum = 0;
                    for (UINT64 i = 0; i < bytes / 4; i++) { float f; memcpy(&f, &u[i], 4); if (!std::isfinite(f)) nf++; else if (std::fabs(f) > 1e4f) hg++; sum += u[i]; }
                    S->chkNonFinite = nf; S->chkHuge = hg; S->chkSum = sum;
                    char dir[MAX_PATH] = {}; if (GetEnvironmentVariableA("OPENNR_DMLCHECK_DIR", dir, MAX_PATH)) {   // test aid: dump the host-side view
                        char fn[MAX_PATH + 64]; snprintf(fn, sizeof fn, "%s\\host_delta_%llu.f32", dir, (unsigned long long)S->sigOut); FILE* f = fopen(fn, "wb"); if (f) { fwrite(p, 1, (size_t)bytes, f); fclose(f); } }
                    D3D12_RANGE w{ 0, 0 }; rb->Unmap(0, &w); } }
        }
    }
    S->gpuMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (auto v : vals) if (v) ORT->ReleaseValue(v); if (out) ORT->ReleaseValue(out);
    return ok;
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
        else if (cmd == CMD_CLOSE) { WaitGpu(); FreeCtx(S->ctxId); r = true; } else if (cmd == CMD_QUIT) { S->status = 0; SetEvent(done); break; }
        S->status = r ? 0 : 1; snprintf(S->msg, sizeof S->msg, "%s", g_msg.c_str()); g_msg.clear();
        SetEvent(done);
    }
    WaitGpu();
    for (auto& s : g_sess) if (s.second.s) ORT->ReleaseSession(s.second.s);
    std::vector<uint64_t> ids; for (auto& c : g_ctx) ids.push_back(c.first); for (auto id : ids) FreeCtx(id);
    return 0;
}
