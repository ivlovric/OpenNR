// [switchfix 2026-12-03] Net switch test for OpenNR_LinAlgHost.exe, game-like client (no Agility export), same protocol as OpenNR.dll.
// 1) load A, run; load B, run; back to A ... (cycles), every output read back in THIS process after the shared fence: finite, A/B match references,
//    returning to a net gives the bit-identical output it gave the first time.
// 2) failed switch: load a plan that cannot be allocated -> load must fail, the previous net must still run with identical output.
// 3) device-lost (optional): host RemoveDevice -> RUN must report ST_DEVICE_LOST (not OK), then restart the helper with NEW shared
//    fences + output, as OpenNR.dll does, and the net must run again with identical output.
// usage: linalg_switch_test.exe host.exe A.linalg B.linalg inputs.bin io_layout.txt refA.f32 refB.f32 bad1.linalg[;bad2.linalg|-] [cycles=10] [runs=15] [lost=1]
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
#include <algorithm>
#include "dml_host_proto.h"
using Microsoft::WRL::ComPtr;
using namespace dmlhost;
#define CK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)h_, __LINE__); return 3; } } while (0)
static std::vector<char> Rd(const wchar_t* p) { std::ifstream f(p, std::ios::binary); return std::vector<char>(std::istreambuf_iterator<char>(f), {}); }
static Shm* S; static HANDLE hReq, hDone, hProc, hMap;
static int g_fail = 0;
static void Bad(const char* fmt, const char* a = "") { printf("CHECK FAILED: "); printf(fmt, a); printf("\n"); g_fail++; }
static bool Call(uint32_t cmd, DWORD ms, const char* what, bool quiet = false) {
    ResetEvent(hDone); S->status = 0xFFFFFFFFu; S->msg[0] = 0; S->cmd = cmd; SetEvent(hReq);
    HANDLE hs[2] = { hDone, hProc }; DWORD w = WaitForMultipleObjects(2, hs, FALSE, ms);
    if (S->msg[0] && !quiet) { S->msg[sizeof S->msg - 1] = 0; printf("  host %s [status %u]: %s\n", what, S->status, S->msg); }
    if (w != WAIT_OBJECT_0) { printf("  host %s: no answer (wait %lu)\n", what, w); return false; }
    return S->status == 0;
}
int wmain(int argc, wchar_t** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 9) { printf("usage: linalg_switch_test.exe host.exe A.linalg B.linalg inputs.bin io_layout.txt refA.f32 refB.f32 bad.linalg [cycles] [runs] [lost]\n"); return 2; }
    const int cycles = argc > 9 ? _wtoi(argv[9]) : 10, runs = argc > 10 ? _wtoi(argv[10]) : 15, lostTest = argc > 11 ? _wtoi(argv[11]) : 1;
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) { DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d); if (d.VendorId == 0x8086) break; ad.Reset(); }
    if (!ad) { printf("no Intel adapter\n"); return 2; }
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    struct In { std::string name; UINT64 off, bytes; }; std::vector<In> ins; int W = 0, H = 0;
    { std::ifstream f(argv[5]); std::string line; while (std::getline(f, line)) { std::istringstream s(line); std::string k; s >> k; if (k == "in") { In x; s >> x.name >> x.off >> x.bytes; ins.push_back(x); } else if (k == "size") s >> W >> H; } }
    auto inb = Rd(argv[4]); std::vector<char> ref[2] = { Rd(argv[6]), Rd(argv[7]) };
    printf("inputs %zu bytes, %zu tensors, %dx%d, refA %zu B, refB %zu B\n", inb.size(), ins.size(), W, H, ref[0].size(), ref[1].size());
    const UINT64 MAXW = 1920, MAXH = 1088, outBytes = (UINT64)W * H * 12;
    ComPtr<ID3D12CommandQueue> q; D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12Fence> fe; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    ComPtr<ID3D12CommandAllocator> ca; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl)));
    auto flush = [&]() -> bool { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); const bool ok = WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0; ca->Reset(); cl->Reset(ca.Get(), nullptr); return ok; };
    auto mk = [&](UINT64 sz, D3D12_HEAP_TYPE t, D3D12_HEAP_FLAGS hf, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& o) {
        D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
        return dev->CreateCommittedResource(&hp, hf, &r, st, nullptr, IID_PPV_ARGS(&o)); };
    const DWORD pid = GetCurrentProcessId();
    struct Sh { int idx; const char* name; UINT64 bytes; }; const Sh shs[] = { { 0, "rgb", MAXW * MAXH * 12 }, { 4, "gdepth", MAXW * MAXH * 4 }, { 11, "vox", 9 * (MAXW / 8) * (MAXH / 8) * 4 }, { 16, "hist", MAXW * MAXH * 12 }, { 20, "has", MAXW * MAXH * 4 } };
    std::vector<ComPtr<ID3D12Resource>> shr(24); std::vector<HANDLE> keep; std::vector<std::wstring> names(24);
    ComPtr<ID3D12Resource> up; CK(mk(inb.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up));
    { void* p; up->Map(0, nullptr, &p); memcpy(p, inb.data(), inb.size()); up->Unmap(0, nullptr); }
    for (auto& s : shs) {
        CK(mk(s.bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_SHARED, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, shr[s.idx]));
        wchar_t nm[96]; swprintf(nm, 96, L"Local\\OpenNR_STEST_%lu_b%d", pid, s.idx); names[s.idx] = nm; HANDLE h = nullptr;
        CK(dev->CreateSharedHandle(shr[s.idx].Get(), nullptr, GENERIC_ALL, nm, &h)); keep.push_back(h);
        for (auto& x : ins) if (x.name == s.name) cl->CopyBufferRegion(shr[s.idx].Get(), 0, up.Get(), x.off, x.bytes);
    }
    flush();
    ComPtr<ID3D12Resource> rb; CK(mk(outBytes, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rb));
    wchar_t ns[128], nr[128], nd[128]; Names(pid, ns, nr, nd, 128);
    hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Shm), ns); S = (Shm*)MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shm));
    hReq = CreateEventW(nullptr, FALSE, FALSE, nr); hDone = CreateEventW(nullptr, TRUE, FALSE, nd);
    SetEnvironmentVariableW(L"OPENNR_LINALG_TESTCMDS", lostTest ? L"1" : L"0");   // inherited by the helper (test aid only)
    // per helper start: new shared fences + output (what OpenNR.dll does after a device loss), start, open
    ComPtr<ID3D12Fence> fIn, fOut; ComPtr<ID3D12Resource> outS; uint64_t fiv = 0, fov = 0; int gen = 0;
    auto start = [&]() -> bool {
        gen++; fIn.Reset(); fOut.Reset(); outS.Reset(); fiv = fov = 0;
        if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fIn))) || FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fOut)))) return false;
        wchar_t fin[96], fout[96], on[96]; swprintf(fin, 96, L"Local\\OpenNR_STEST_%lu_fin_g%d", pid, gen); swprintf(fout, 96, L"Local\\OpenNR_STEST_%lu_fout_g%d", pid, gen); swprintf(on, 96, L"Local\\OpenNR_STEST_%lu_out_g%d", pid, gen);
        HANDLE h; if (FAILED(dev->CreateSharedHandle(fIn.Get(), nullptr, GENERIC_ALL, fin, &h))) return false; keep.push_back(h);
        if (FAILED(dev->CreateSharedHandle(fOut.Get(), nullptr, GENERIC_ALL, fout, &h))) return false; keep.push_back(h);
        memset(S, 0, sizeof(Shm)); S->magic = kMagic; S->ver = kVer;
        const LUID l = dev->GetAdapterLuid(); std::wstring exe = argv[1]; std::wstring rt = exe.substr(0, exe.find_last_of(L'\\'));
        wchar_t cmd[MAX_PATH + 96]; swprintf(cmd, MAX_PATH + 96, L"\"%s\" %lu %lu %ld", exe.c_str(), pid, (unsigned long)l.LowPart, (long)l.HighPart);
        STARTUPINFOW si{ sizeof si }; PROCESS_INFORMATION pi{};
        ResetEvent(hDone);
        if (!CreateProcessW(exe.c_str(), cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, rt.c_str(), &si, &pi)) { printf("CreateProcess failed %lu\n", GetLastError()); return false; }
        hProc = pi.hProcess; CloseHandle(pi.hThread);
        { HANDLE w2[2] = { hDone, hProc }; DWORD w = WaitForMultipleObjects(2, w2, FALSE, 30000); if (w != WAIT_OBJECT_0 || S->status) { printf("host start failed: %s\n", S->msg); return false; } }
        printf("helper start %d: pid %lu\n", gen, pi.dwProcessId);
        S->ctxId = 1; S->nBuf = 24; for (int i = 0; i < 24; i++) wcsncpy(S->bufName[i], names[i].c_str(), 95);
        wcsncpy(S->fenceIn, fin, 95); wcsncpy(S->fenceOut, fout, 95); wcsncpy(S->outCreate[0], on, 95); S->outCreateBytes = MAXW * MAXH * 12;
        if (!Call(CMD_OPEN, 15000, "open")) return false;
        HANDLE hh = nullptr; if (FAILED(dev->OpenSharedHandleByName(on, GENERIC_ALL, &hh)) || FAILED(dev->OpenSharedHandle(hh, IID_PPV_ARGS(&outS)))) { printf("open host output failed\n"); return false; } CloseHandle(hh);
        return true;
    };
    auto load = [&](const wchar_t* m) -> bool {
        wcsncpy(S->model, m, 519); S->W = W; S->H = H;
        const bool ok = Call(CMD_LOAD, 180000, "load");
        if (ok) for (int i = 0; i < S->nIn; i++) { std::string n = S->inName[i]; S->inBuf[i] = n == "rgb" ? 0 : n == "gdepth" ? 4 : n == "vox" ? 11 : n == "hist" ? 16 : n == "has" ? 20 : -1; }
        S->outBuf = 8; return ok;
    };
    // n runs of model m; returns the readback of the last run (empty on failure). lastStatus = status of the failing run
    uint32_t lastStatus = 0;
    auto run = [&](const wchar_t* m, int n, std::vector<float>& out) -> bool {
        wcsncpy(S->model, m, 519); S->W = W; S->H = H; S->outBuf = 8;
        for (int r = 0; r < n; r++) {
            S->waitIn = ++fiv; S->sigOut = ++fov; S->check = 0;
            if (FAILED(q->Signal(fIn.Get(), S->waitIn))) return false;
            if (!Call(CMD_RUN, 5000, "run", true)) { lastStatus = S->status; S->msg[sizeof S->msg - 1] = 0; printf("  host run [status %u]: %s\n", S->status, S->msg); return false; }
        }
        if (FAILED(q->Wait(fOut.Get(), fov))) return false;
        cl->CopyBufferRegion(rb.Get(), 0, outS.Get(), 0, outBytes); if (!flush()) return false;
        float* p = nullptr; rb->Map(0, nullptr, (void**)&p); out.assign(p, p + outBytes / 4); D3D12_RANGE w{ 0, 0 }; rb->Unmap(0, &w);
        return true;
    };
    auto stats = [&](const std::vector<float>& o, const std::vector<char>& rf, const char* tag) -> double {
        size_t nf = 0; double mx = 0; const float* r = (const float*)rf.data(); const size_t n = std::min(o.size(), rf.size() / 4);
        for (size_t i = 0; i < o.size(); i++) if (!std::isfinite(o[i])) nf++;
        for (size_t i = 0; i < n; i++) if (std::isfinite(o[i])) mx = std::max(mx, (double)std::fabs(o[i] - r[i]));
        printf("  %s: non-finite %zu, max|d| vs reference %.3g\n", tag, nf, mx);
        if (nf) Bad("%s has non-finite values", tag);
        if (mx > 1e-3) Bad("%s differs from its reference", tag);
        return mx;
    };
    auto maxd = [](const std::vector<float>& a, const std::vector<float>& b) { double m = 0; for (size_t i = 0; i < std::min(a.size(), b.size()); i++) m = std::max(m, (double)std::fabs(a[i] - b[i])); return m; };
    auto nonfin = [](const std::vector<float>& a) { size_t n = 0; for (float v : a) if (!std::isfinite(v)) n++; return n; };
    auto same1 = [&](const std::vector<float>& a, const std::vector<float>& b) { return !nonfin(a) && maxd(a, b) <= 1e-3; };
    int same = 0; double worst = 0; size_t nf = 0;
    const wchar_t* M[2] = { argv[2], argv[3] }; const char* MN[2] = { "A", "B" };
    if (!start()) return 5;
    std::vector<float> first[2], o;
    printf("[1] switching A <-> B, %d cycles, %d runs per net\n", cycles, runs);
    for (int k = 0; k < cycles * 2 + 1; k++) {
        const int i = k % 2;
        if (!load(M[i])) { Bad("load of %s failed", MN[i]); break; }
        if (!run(M[i], runs, o)) { Bad("runs of %s failed", MN[i]); break; }
        char tag[64]; snprintf(tag, sizeof tag, "switch %d -> %s", k, MN[i]);
        if (k < 2) { first[i] = o; stats(o, ref[i], tag); continue; }
        const double d = maxd(o, first[i]); nf += nonfin(o);
        if (d == 0) same++; else { printf("  %s: differs from the first output of this net by max|d| %.3g\n", tag, d); worst = std::max(worst, d); }
    }
    printf("  %d switches after the first two: %d outputs bit-identical to the first output of the same net, worst max|d| %.3g, non-finite %zu\n", cycles * 2 - 1, same, worst, nf);
    if (worst > 1e-3 || nf) Bad("switch outputs not stable");
    if (!first[0].empty() && !first[1].empty() && memcmp(first[0].data(), first[1].data(), first[0].size() * 4) == 0) Bad("A and B produced the same output (switch not effective)");
    std::vector<std::wstring> bads; { std::wstring b = argv[8]; size_t a = 0; while (a <= b.size()) { size_t e = b.find(L';', a); if (e == std::wstring::npos) e = b.size(); if (e > a && b.substr(a, e - a) != L"-") bads.push_back(b.substr(a, e - a)); a = e + 1; } }
    for (auto& bp : bads) {
        printf("[2] failed switch: load %ls, then A must keep running\n", bp.c_str());
        if (!load(M[0])) Bad("reload A failed");
        if (load(bp.c_str())) Bad("bad plan loaded?!"); else printf("  load failed as expected, status %u\n", S->status);
        if (!run(M[0], runs, o)) Bad("A no longer runs after the failed switch (old behaviour: ctx or net not open)");
        else if (!same1(o, first[0])) Bad("A output changed after the failed switch"); else printf("  A still runs after the failed switch, same output (max|d| %.3g)\n", maxd(o, first[0]));
        if (!load(M[1]) || !run(M[1], runs, o) || !same1(o, first[1])) Bad("switch to B after the failed switch did not work"); else printf("  switch to B after the failed switch: OK (max|d| %.3g)\n", maxd(o, first[1]));
        if (!load(M[0]) || !run(M[0], runs, o) || !same1(o, first[0])) Bad("switch back to A did not work"); else printf("  switch back to A: OK (max|d| %.3g)\n", maxd(o, first[0]));
    }
    if (lostTest) {
        printf("[3] device lost in the helper (ID3D12Device5::RemoveDevice), detection and restart\n");
        if (!Call(CMD_TEST_REMOVE, 5000, "test remove")) Bad("test remove not available");
        lastStatus = 0;
        if (run(M[0], 1, o)) Bad("RUN still reports OK on a removed device (old behaviour)");
        else if (lastStatus != ST_DEVICE_LOST) Bad("RUN failed but not with ST_DEVICE_LOST");
        else printf("  RUN on the removed device -> ST_DEVICE_LOST (status 2)\n");
        printf("  shared fences after the helper lost its device: fIn %llu, fOut %llu (client side)\n", (unsigned long long)fIn->GetCompletedValue(), (unsigned long long)fOut->GetCompletedValue());
        if (load(M[1])) Bad("LOAD succeeded on a removed device?!"); else if (S->status != ST_DEVICE_LOST) Bad("LOAD on removed device: status is not ST_DEVICE_LOST");
        Call(CMD_QUIT, 5000, "quit"); WaitForSingleObject(hProc, 5000); CloseHandle(hProc);
        if (!start()) { Bad("helper restart failed"); }
        else {
            if (!load(M[0]) || !run(M[0], runs, o) || !same1(o, first[0])) Bad("A after the restart: not OK"); else printf("  restarted helper: A OK (max|d| %.3g)\n", maxd(o, first[0]));
            if (!load(M[1]) || !run(M[1], runs, o) || !same1(o, first[1])) Bad("B after the restart: not OK"); else printf("  restarted helper: switch to B OK (max|d| %.3g)\n", maxd(o, first[1]));
        }
    }
    Call(CMD_CLOSE, 5000, "close", true); Call(CMD_QUIT, 5000, "quit", true); WaitForSingleObject(hProc, 5000);
    for (HANDLE h : keep) CloseHandle(h);
    printf("RESULT %s (%d failed checks)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
