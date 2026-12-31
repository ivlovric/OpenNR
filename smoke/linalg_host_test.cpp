// [linalg 2026-12-03] Game-like test client for OpenNR_LinAlgHost.exe. NO D3D12SDKVersion export (system D3D12Core, like a game EXE).
// Does what OpenNR.dll does in the DML/LinAlg host path: shared input buffers (named NT handles), shared fences, Shm protocol,
// then reads the host-created output in THIS process and compares it with a reference delta (standalone enhancer bench output).
// Also probes in-process LinAlg (feature query + one LinAlg PSO) on the system runtime, i.e. what the plugin itself would get inside a game.
// usage: linalg_host_test.exe <host.exe> <model.linalg> <inputs.bin> <io_layout.txt> <ref_delta.f32> <out_delta.f32> [runs=50] [linalg_cso_for_inproc_probe]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>
#include "dml_host_proto.h"
using Microsoft::WRL::ComPtr;
using namespace dmlhost;
#define CK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)h_, __LINE__); return 3; } } while (0)
static std::vector<char> Rd(const wchar_t* p) { std::ifstream f(p, std::ios::binary); return std::vector<char>(std::istreambuf_iterator<char>(f), {}); }
static Shm* S; static HANDLE hReq, hDone, hProc;
static bool Call(uint32_t cmd, DWORD ms, const char* what) {
    ResetEvent(hDone); S->status = 0xFFFFFFFFu; S->msg[0] = 0; S->cmd = cmd; SetEvent(hReq);
    HANDLE hs[2] = { hDone, hProc }; DWORD w = WaitForMultipleObjects(2, hs, FALSE, ms);
    if (S->msg[0]) { S->msg[sizeof S->msg - 1] = 0; printf("host %s: %s\n", what, S->msg); }
    if (w != WAIT_OBJECT_0) { printf("host %s: no answer (wait %lu)\n", what, w); return false; }
    return S->status == 0;
}
int wmain(int argc, wchar_t** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 7) { printf("usage: linalg_host_test.exe host.exe model.linalg inputs.bin io_layout.txt ref_delta.f32 out_delta.f32 [runs] [linalg.cso]\n"); return 2; }
    const int runs = argc > 7 ? _wtoi(argv[7]) : 50;
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) { DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d); if (d.VendorId == 0x8086) break; ad.Reset(); }
    if (!ad) { printf("no Intel adapter\n"); return 2; }
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    { HMODULE h = GetModuleHandleW(L"D3D12Core.dll"); wchar_t p[MAX_PATH] = {}; if (h) GetModuleFileNameW(h, p, MAX_PATH); wprintf(L"test client (game-like, no Agility export): D3D12Core = %s\n", p); }
    D3D12_FEATURE_DATA_SHADER_MODEL sm{}; sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6A; HRESULT hs = dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{}; HRESULT hl = dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &la, sizeof la);
    if (FAILED(hs)) { sm.HighestShaderModel = (D3D_SHADER_MODEL)0x68; hs = dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm); }
    printf("in-process (system runtime): SM 6.10 query hr=0x%08lx highest=0x%X | LinAlg tier query hr=0x%08lx tier=0x%X\n", (unsigned long)hs, (unsigned)sm.HighestShaderModel, (unsigned long)hl, (unsigned)la.LinearAlgebraTier);
    if (argc > 8) {   // one LinAlg PSO with the host's root signature, in THIS process
        D3D12_DESCRIPTOR_RANGE rg[2] = {}; rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 1; rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 2; rg[1].OffsetInDescriptorsFromTableStart = 1;
        D3D12_ROOT_PARAMETER rp{}; rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp.DescriptorTable.NumDescriptorRanges = 2; rp.DescriptorTable.pDescriptorRanges = rg;
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 1; rsd.pParameters = &rp; ComPtr<ID3DBlob> sig, er; CK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &er));
        ComPtr<ID3D12RootSignature> rs; CK(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)));
        auto bl = Rd(argv[8]); D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS.pShaderBytecode = bl.data(); pd.CS.BytecodeLength = bl.size();
        ComPtr<ID3D12PipelineState> ps; HRESULT hp = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&ps));
        wprintf(L"in-process LinAlg PSO (%s, %zu bytes) on the system runtime: hr=0x%08lx -> %s\n", argv[8], bl.size(), (unsigned long)hp, SUCCEEDED(hp) ? L"CREATED" : L"FAILED");
    }
    // io layout (offsets inside inputs.bin == offsets inside the host IO buffer)
    struct In { std::string name; UINT64 off, bytes; }; std::vector<In> ins; int W = 0, H = 0;
    { std::ifstream f(argv[4]); std::string line; while (std::getline(f, line)) { std::istringstream s(line); std::string k; s >> k; if (k == "in") { In x; s >> x.name >> x.off >> x.bytes; ins.push_back(x); } else if (k == "size") s >> W >> H; } }
    auto inb = Rd(argv[3]); auto ref = Rd(argv[5]);
    printf("inputs %zu bytes, %zu tensors, %dx%d, ref delta %zu bytes\n", inb.size(), ins.size(), W, H, ref.size());
    const UINT64 MAXW = 1920, MAXH = 1088, outBytes = (UINT64)W * H * 12;
    ComPtr<ID3D12CommandQueue> q; D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12Fence> fe; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    ComPtr<ID3D12CommandAllocator> ca; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl)));
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 20000); ca->Reset(); cl->Reset(ca.Get(), nullptr); };
    auto mk = [&](UINT64 sz, D3D12_HEAP_TYPE t, D3D12_HEAP_FLAGS hf, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& o) {
        D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
        return dev->CreateCommittedResource(&hp, hf, &r, st, nullptr, IID_PPV_ARGS(&o)); };
    // shared inputs at the plugin's buffer indices: rgb 0, gdepth 4, vox 11, hist 16, has 20 (slot 0)
    const DWORD pid = GetCurrentProcessId();
    struct Sh { int idx; const char* name; UINT64 bytes; }; const Sh shs[] = { { 0, "rgb", MAXW * MAXH * 12 }, { 4, "gdepth", MAXW * MAXH * 4 }, { 11, "vox", 9 * (MAXW / 8) * (MAXH / 8) * 4 }, { 16, "hist", MAXW * MAXH * 12 }, { 20, "has", MAXW * MAXH * 4 } };
    std::vector<ComPtr<ID3D12Resource>> shr(24); std::vector<HANDLE> keep;
    ComPtr<ID3D12Resource> up; CK(mk(inb.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up));
    { void* p; up->Map(0, nullptr, &p); memcpy(p, inb.data(), inb.size()); up->Unmap(0, nullptr); }
    std::vector<std::wstring> names(24);
    for (auto& s : shs) {
        CK(mk(s.bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_SHARED, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, shr[s.idx]));
        wchar_t nm[96]; swprintf(nm, 96, L"Local\\OpenNR_LTEST_%lu_b%d", pid, s.idx); names[s.idx] = nm; HANDLE h = nullptr;
        CK(dev->CreateSharedHandle(shr[s.idx].Get(), nullptr, GENERIC_ALL, nm, &h)); keep.push_back(h);
        for (auto& x : ins) if (x.name == s.name) cl->CopyBufferRegion(shr[s.idx].Get(), 0, up.Get(), x.off, x.bytes);
    }
    flush();
    ComPtr<ID3D12Fence> fIn, fOut; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fIn))); CK(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fOut)));
    wchar_t fin[96], fout[96]; swprintf(fin, 96, L"Local\\OpenNR_LTEST_%lu_fin", pid); swprintf(fout, 96, L"Local\\OpenNR_LTEST_%lu_fout", pid);
    { HANDLE h; CK(dev->CreateSharedHandle(fIn.Get(), nullptr, GENERIC_ALL, fin, &h)); keep.push_back(h); CK(dev->CreateSharedHandle(fOut.Get(), nullptr, GENERIC_ALL, fout, &h)); keep.push_back(h); }
    // protocol objects + host process
    wchar_t ns[128], nr[128], nd[128]; Names(pid, ns, nr, nd, 128);
    HANDLE map = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Shm), ns); S = (Shm*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shm));
    hReq = CreateEventW(nullptr, FALSE, FALSE, nr); hDone = CreateEventW(nullptr, TRUE, FALSE, nd);
    memset(S, 0, sizeof(Shm)); S->magic = kMagic; S->ver = kVer;
    const LUID l = dev->GetAdapterLuid(); std::wstring exe = argv[1]; std::wstring rt = exe.substr(0, exe.find_last_of(L'\\'));
    wchar_t cmd[MAX_PATH + 96]; swprintf(cmd, MAX_PATH + 96, L"\"%s\" %lu %lu %ld", exe.c_str(), pid, (unsigned long)l.LowPart, (long)l.HighPart);
    STARTUPINFOW si{ sizeof si }; PROCESS_INFORMATION pi{}; auto t0 = std::chrono::steady_clock::now();
    if (!CreateProcessW(exe.c_str(), cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, rt.c_str(), &si, &pi)) { printf("CreateProcess failed %lu\n", GetLastError()); return 4; }
    hProc = pi.hProcess; CloseHandle(pi.hThread);
    { HANDLE w2[2] = { hDone, hProc }; DWORD w = WaitForMultipleObjects(2, w2, FALSE, 30000); if (S->msg[0]) printf("host start: %s\n", S->msg); if (w != WAIT_OBJECT_0 || S->status) { printf("host start failed\n"); return 5; } }
    printf("host pid %lu ready in %.0f ms\n", pi.dwProcessId, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    S->ctxId = 1; S->nBuf = 24; for (int i = 0; i < 24; i++) wcsncpy(S->bufName[i], names[i].c_str(), 95);
    wcsncpy(S->fenceIn, fin, 95); wcsncpy(S->fenceOut, fout, 95);
    wchar_t on[96]; swprintf(on, 96, L"Local\\OpenNR_LTEST_%lu_out0", pid); wcsncpy(S->outCreate[0], on, 95); S->outCreateBytes = MAXW * MAXH * 12;
    if (!Call(CMD_OPEN, 15000, "open")) return 6;
    ComPtr<ID3D12Resource> outS; { HANDLE h = nullptr; CK(dev->OpenSharedHandleByName(on, GENERIC_ALL, &h)); CK(dev->OpenSharedHandle(h, IID_PPV_ARGS(&outS))); CloseHandle(h); }
    wcsncpy(S->model, argv[2], 519); S->W = W; S->H = H;
    t0 = std::chrono::steady_clock::now();
    if (!Call(CMD_LOAD, 180000, "load")) return 7;
    printf("load %.0f ms, inputs:", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); for (int i = 0; i < S->nIn; i++) printf(" %s", S->inName[i]); printf(" -> %s, voxC %d\n", S->outName, S->voxC);
    for (int i = 0; i < S->nIn; i++) { std::string n = S->inName[i]; S->inBuf[i] = n == "rgb" ? 0 : n == "gdepth" ? 4 : n == "vox" ? 11 : n == "hist" ? 16 : n == "has" ? 20 : -1; }
    S->outBuf = 8;
    ComPtr<ID3D12Resource> rb; CK(mk(outBytes, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rb));
    std::vector<float> first; std::vector<double> gpu, call; uint64_t fiv = 0, fov = 0; bool det = true;
    for (int r = 0; r < runs; r++) {
        S->waitIn = ++fiv; S->sigOut = ++fov; S->check = r == 0 ? 1u : 0u;
        CK(q->Signal(fIn.Get(), S->waitIn));
        auto c0 = std::chrono::steady_clock::now();
        if (!Call(CMD_RUN, 120000, "run")) return 8;   // [diffuser] 1-step diffuser takes ~20 s per run
        call.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count()); gpu.push_back(S->gpuMs);
        if (r == 0) printf("host-side check of run 0: non-finite %u, |v|>1e4 %u, sum %08x\n", S->chkNonFinite, S->chkHuge, S->chkSum);
        if (r == 0 || r == runs - 1) {   // read the host-written output in THIS process (after waiting on the host's shared fence)
            CK(q->Wait(fOut.Get(), fov)); cl->CopyBufferRegion(rb.Get(), 0, outS.Get(), 0, outBytes); flush();
            float* p = nullptr; rb->Map(0, nullptr, (void**)&p); std::vector<float> o(p, p + outBytes / 4); D3D12_RANGE w{ 0, 0 }; rb->Unmap(0, &w);
            if (r == 0) { first = o; FILE* f = _wfopen(argv[6], L"wb"); fwrite(o.data(), 4, o.size(), f); fclose(f); }
            else det = memcmp(first.data(), o.data(), o.size() * 4) == 0;
        }
    }
    std::sort(gpu.begin(), gpu.end()); std::sort(call.begin(), call.end());
    printf("RESULT %d runs through the helper protocol: net GPU ms median %.3f min %.3f max %.3f | full host call (fence wait + copies + net + signal + CPU round trip) median %.3f ms\n", runs, gpu[gpu.size() / 2], gpu.front(), gpu.back(), call[call.size() / 2]);
    printf("run %d output bit-identical to run 0: %s\n", runs - 1, det ? "yes" : "NO");
    const float* rf = (const float*)ref.data(); size_t n = std::min(ref.size() / 4, first.size()), nf = 0; double mx = 0, me = 0;
    for (size_t i = 0; i < n; i++) { if (!std::isfinite(first[i])) { nf++; continue; } double d = std::fabs((double)first[i] - rf[i]); mx = std::max(mx, d); me += d; }
    printf("RESULT game-process readback vs reference delta: n %zu, max|d| %.6g, mean|d| %.3g, non-finite %zu, bit-identical %s\n", n, mx, me / std::max<size_t>(n, 1), nf,
        (ref.size() == first.size() * 4 && memcmp(ref.data(), first.data(), ref.size()) == 0) ? "yes" : "no");
    Call(CMD_CLOSE, 5000, "close"); Call(CMD_QUIT, 5000, "quit"); WaitForSingleObject(hProc, 5000);
    for (HANDLE h : keep) CloseHandle(h);
    return 0;
}
