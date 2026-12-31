// [gauss] GPU timing + sanity of OffscreenMemory = Voxel vs Gauss (not shipped).
//   opennr_gaussbench <adapter N|warp> [frames=96] [res list e.g. 960x540,1920x1080] [configs e.g. vox,g20000,g50000,g100000,g200000]
// Synthetic walk (room 12x4x40 m with a grid of pillars, exact depth + MV through a plugin-style hist ring, full 360 deg
// turns so offscreen content accumulates). Persistent memory (VoxStab on, as the plugin). Per config and resolution:
// GPU ms per frame for update (pose + median + write + memory update) and trace (trace + temporal + 2 filters), from
// D3D12 timestamps, frames after a warm-up; live Gaussians, list nodes, insert overflow; probe channel means; memory MB.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include "vox_probe_host.h"
#include "vox_stab.h"
using Microsoft::WRL::ComPtr;
struct V3 { float x, y, z; };
static V3 add(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static V3 mul(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
struct Cam { V3 p, r, u, f; };
static Cam CamYaw(V3 p, float yawRad) { Cam c; c.p = p; c.f = { std::sin(yawRad), 0, std::cos(yawRad) }; c.r = { std::cos(yawRad), 0, -std::sin(yawRad) }; c.u = { 0, 1, 0 }; return c; }
static float Trace(V3 o, V3 d, V3& col) {   // room x [-6,6], y [0,4], z [-10,30] + pillars 0.6 m square every 3 m (x = -3, 3)
    float best = 1e9f; V3 n{};
    auto pl = [&](float t, V3 nn, V3 lo, V3 hi) { if (t > 1e-3f && t < best) { V3 h = add(o, mul(d, t)); if (h.x >= lo.x && h.x <= hi.x && h.y >= lo.y && h.y <= hi.y && h.z >= lo.z && h.z <= hi.z) { best = t; n = nn; } } };
    V3 RL{ -6.01f, -0.01f, -10.01f }, RH{ 6.01f, 4.01f, 30.01f };
    if (d.x != 0) { pl((-6 - o.x) / d.x, { 1, 0, 0 }, RL, RH); pl((6 - o.x) / d.x, { -1, 0, 0 }, RL, RH); }
    if (d.y != 0) { pl((0 - o.y) / d.y, { 0, 1, 0 }, RL, RH); pl((4 - o.y) / d.y, { 0, -1, 0 }, RL, RH); }
    if (d.z != 0) { pl((-10 - o.z) / d.z, { 0, 0, 1 }, RL, RH); pl((30 - o.z) / d.z, { 0, 0, -1 }, RL, RH); }
    for (int px = -1; px <= 1; px += 2) for (int k = -3; k <= 9; k++) {
        float cx = 3.f * px, cz = 3.f * k, s = 0.3f;
        V3 lo{ cx - s - 0.001f, 0, cz - s - 0.001f }, hi{ cx + s + 0.001f, 4, cz + s + 0.001f };
        if (d.x != 0) { pl((cx - s - o.x) / d.x, { -1, 0, 0 }, lo, hi); pl((cx + s - o.x) / d.x, { 1, 0, 0 }, lo, hi); }
        if (d.z != 0) { pl((cz - s - o.z) / d.z, { 0, 0, -1 }, lo, hi); pl((cz + s - o.z) / d.z, { 0, 0, 1 }, lo, hi); }
    }
    V3 h = add(o, mul(d, best));
    int ck = ((int)std::floor(h.x * 2) + (int)std::floor(h.y * 2) + (int)std::floor(h.z * 2)) & 1;
    bool lamp = h.y > 3.9f && std::fabs(std::fmod(std::fabs(h.z), 6.f) - 3.f) < 0.4f && std::fabs(h.x) < 0.6f;   // ceiling lamps
    col = lamp ? V3{ 1, 1, 0.9f } : V3{ 0.3f + 0.4f * std::fabs(n.x) + 0.2f * ck, 0.3f + 0.4f * std::fabs(n.y), 0.3f + 0.4f * std::fabs(n.z) + 0.1f * ck };
    return best;
}
static std::vector<std::string> Split(const std::string& s) { std::vector<std::string> o; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) o.push_back(t); return o; }
int main(int argc, char** argv) {
    const bool warp = argc > 1 && std::string(argv[1]) == "warp";
    const int NF = argc > 2 ? atoi(argv[2]) : 96;
    std::vector<std::string> resL = Split(argc > 3 ? argv[3] : "960x540,1920x1080"), cfgL = Split(argc > 4 ? argv[4] : "vox,g20000,g50000,g100000,g200000");
    const int WARM = std::min(24, NF / 3), NH = 8; const float th = std::tan(30.f * 3.14159265f / 180.f), far_ = 100.f, D2R = 3.14159265f / 180.f;
    std::vector<Cam> T; { V3 p{ 0, 1.6f, -8 }; float yaw = 0;
        for (int i = 0; i < NF; i++) { float sp = 0.05f, yr = (i % 48 < 24) ? 15.f : 1.f; yaw += yr * D2R; p.z += sp; T.push_back(CamYaw(p, yaw)); } }
    ComPtr<IDXGIFactory4> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac)); ComPtr<IDXGIAdapter1> ad;
    if (warp) fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)); else fac->EnumAdapters1(argc > 1 ? atoi(argv[1]) : 0, &ad);
    if (!ad) { printf("no adapter\n"); return 1; }
    DXGI_ADAPTER_DESC1 dd; ad->GetDesc1(&dd); printf("adapter: %ls\n", dd.Description);
    ComPtr<ID3D12Device> d; if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) { printf("device failed\n"); return 1; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    UINT64 tsf = 1; q->GetTimestampFrequency(&tsf);
    ComPtr<ID3D12CommandAllocator> ca; d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fe; d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)); HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); UINT64 fv = 0;
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); ca->Reset(); cl->Reset(ca.Get(), nullptr); };
    auto mkbuf = [&](UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES s) { ComPtr<ID3D12Resource> r; D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl }; d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, s, nullptr, IID_PPV_ARGS(&r)); return r; };
    D3D12_QUERY_HEAP_DESC qh{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4, 0 }; ComPtr<ID3D12QueryHeap> qheap; d->CreateQueryHeap(&qh, IID_PPV_ARGS(&qheap));
    auto rbTs = mkbuf(64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbCnt = mkbuf(4096 + 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    printf("{\"voxel_mem_mb\": %.1f, \"gauss_mem_mb\": %.1f, \"note\": \"gauss adds its buffers on top of the shared heads(VKey)+bricks; voxel accum/L stay allocated in the plugin\"}\n",
        VoxProbe::VoxelBytes() / 1048576.0, (VoxProbe::GaussBytes() + (uint64_t)VoxProbe::kNC * VoxProbe::kN3 * 4 + (uint64_t)VoxProbe::kNC * VoxProbe::kNB3 * 16) / 1048576.0);
    for (const std::string& rs : resL) {
        uint32_t W = 0, H = 0; if (sscanf(rs.c_str(), "%ux%u", &W, &H) != 2) continue;
        const size_t n = (size_t)W * H; const float asp = float(W) / H;
        auto bRgb = mkbuf(n * 12, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        auto bDep = mkbuf(n * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        auto bRing = mkbuf(n * 16 * NH, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        auto bOut = mkbuf((UINT64)VoxProbe::OutFloats(W, H) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        auto rbOut = mkbuf((UINT64)VoxProbe::OutFloats(W, H) * 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        // one upload buffer, the frame is rendered on the CPU before each Record (GPU timing is unaffected)
        auto up = mkbuf(n * 32, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto render = [&](int fi) {
            const Cam& c = T[fi]; const Cam& cp = fi ? T[fi - 1] : c;
            float* P = nullptr; up->Map(0, nullptr, (void**)&P);
            float* rgbp = P; float* depp = P + n * 3; float* ringp = P + n * 4;
            #pragma omp parallel for schedule(dynamic, 8)
            for (int y = 0; y < (int)H; y++) for (uint32_t x = 0; x < W; x++) {
                size_t i = (size_t)y * W + x;
                float ndx = (2.f * (x + 0.5f) / W - 1.f) * th * asp, ndy = (1.f - 2.f * (y + 0.5f) / H) * th;
                V3 dir = add(c.f, add(mul(c.r, ndx), mul(c.u, ndy)));
                V3 col; float t = Trace(c.p, dir, col); V3 X = add(c.p, mul(dir, t));
                float zl = std::min(t / far_, 1.f), g = std::log2(1.f + 1000.f * zl) / std::log2(1001.f);
                rgbp[i] = col.x; rgbp[n + i] = col.y; rgbp[2 * n + i] = col.z; depp[i] = g;
                V3 rel = add(X, mul(cp.p, -1)); float zc = dot(rel, cp.f);
                float px = (dot(rel, cp.r) / zc / (th * asp) + 1.f) * 0.5f * W - 0.5f, py = (1.f - dot(rel, cp.u) / zc / th) * 0.5f * H - 0.5f;
                float mx = (px - x) / W, my = (py - y) / H; if (zc <= 0.01f) { mx = 0; my = 0; }
                ringp[i * 4 + 0] = mx; ringp[i * 4 + 1] = my; ringp[i * 4 + 2] = g; ringp[i * 4 + 3] = 0;
            }
            up->Unmap(0, nullptr);
        };
        for (const std::string& cfgS : cfgL) {
            const bool gauss = cfgS[0] == 'g'; const uint32_t budget = gauss ? (uint32_t)atoi(cfgS.c_str() + 1) : 0;
            VoxProbe vp; if (!vp.Init(d.Get(), W, H)) { printf("init failed: %s\n", vp.err); return 1; }
            VoxStabCfg cfg;   // defaults = plugin defaults (stable tracking)
            uint32_t histCount = 0, voxPrevFrame = 0, voxPrevW = 0, voxPrevH = 0, ringLastF = 0, ringLastW = 0, ringLastH = 0, ringPrevF = 0, ringPrevW = 0, ringPrevH = 0; bool voxMemPrev = false;
            std::vector<double> upd, trc; uint32_t live = 0, nodes = 0, ovf = 0, maxLive = 0, resets = 0; double hitm = 0, irrm = 0, distm = 0, facm = 0;
            for (int fi = 0; fi < NF; fi++) {
                render(fi);
                const uint32_t f = (uint32_t)fi + 1, slot = f % NH;
                cl->CopyBufferRegion(bRing.Get(), (UINT64)slot * n * 16, up.Get(), n * 16, n * 16);
                histCount++; ringPrevF = ringLastF; ringPrevW = ringLastW; ringPrevH = ringLastH; ringLastF = f; ringLastW = W; ringLastH = H;
                cl->CopyBufferRegion(bRgb.Get(), 0, up.Get(), 0, n * 12); cl->CopyBufferRegion(bDep.Get(), 0, up.Get(), n * 12, n * 4);
                D3D12_RESOURCE_BARRIER b{}; b.Transition.pResource = bRing.Get(); b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; cl->ResourceBarrier(1, &b);
                VoxStabIn si; si.gameReset = false; si.memPrev = voxMemPrev; si.haveMv = true; si.histCount = histCount;
                si.f = f; si.prevF = voxPrevFrame; si.prevW = voxPrevW; si.prevH = voxPrevH; si.w = W; si.h = H;
                si.ringPrevOk = ringPrevF + 1 == f && ringPrevW == W && ringPrevH == H;
                const VoxStabOut so = VoxStabDecide(cfg, si);
                VoxProbe::Opts o; o.mem = true; o.ring = bRing->GetGPUVirtualAddress(); o.curSlot = slot; o.prevSlot = (f - 1) % NH; o.thGame = th;
                VoxStabApply(cfg, so, o);
                o.gauss = gauss; o.gBudget = budget; o.gCosMin = 0.5f; o.ts = qheap.Get(); o.tsBase = 0;
                vp.Record(cl.Get(), bRgb->GetGPUVirtualAddress(), bDep->GetGPUVirtualAddress(), bOut->GetGPUVirtualAddress(), W, H, o);
                cl->ResolveQueryData(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3, rbTs.Get(), 0);
                cl->CopyBufferRegion(rbCnt.Get(), 0, vp.pose.Get(), 0, VoxProbe::kPoseFloats * 4);
                if (gauss && vp.gmisc) cl->CopyBufferRegion(rbCnt.Get(), 1024, vp.gmisc.Get(), (UINT64)VoxProbe::kGCnt * 4, 64);
                if (fi == NF - 1) cl->CopyBufferRegion(rbOut.Get(), 0, bOut.Get(), 0, (UINT64)VoxProbe::OutFloats(W, H) * 4);
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON; cl->ResourceBarrier(1, &b);
                flush();
                if (d->GetDeviceRemovedReason() != S_OK) { printf("device removed 0x%08lx at frame %d (%s %s)\n", (unsigned long)d->GetDeviceRemovedReason(), fi, rs.c_str(), cfgS.c_str()); return 1; }
                voxPrevFrame = f; voxPrevW = W; voxPrevH = H; voxMemPrev = true;
                UINT64* ts = nullptr; rbTs->Map(0, nullptr, (void**)&ts);
                if (fi >= WARM) { upd.push_back((ts[1] - ts[0]) * 1000.0 / tsf); trc.push_back((ts[2] - ts[1]) * 1000.0 / tsf); }
                rbTs->Unmap(0, nullptr);
                char* R = nullptr; rbCnt->Map(0, nullptr, (void**)&R); const float* pz = (const float*)R; const uint32_t* gc = (const uint32_t*)(R + 1024);
                if (pz[12] < 0.5f) resets++;
                if (gauss) { live = gc[VoxProbe::GC_LIVELAST]; ovf = gc[VoxProbe::GC_OVF]; maxLive = std::max(maxLive, live); }
                rbCnt->Unmap(0, nullptr);
            }
            if (const char* dd = getenv("GB_DUMP")) {   // raw state of the last frame for offline checks: pose, pos4, nrm4, out, gauss keys/params
                auto dumpBuf = [&](ID3D12Resource* src, UINT64 bytes, const char* nm) {
                    auto rbx = mkbuf(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
                    cl->CopyBufferRegion(rbx.Get(), 0, src, 0, bytes); flush();
                    void* m = nullptr; rbx->Map(0, nullptr, &m);
                    std::string fn = std::string(dd) + "\\" + rs + "_" + cfgS + "_" + nm + ".bin";
                    FILE* fo = fopen(fn.c_str(), "wb"); if (fo) { fwrite(m, 1, (size_t)bytes, fo); fclose(fo); }
                    rbx->Unmap(0, nullptr);
                };
                dumpBuf(vp.pose.Get(), VoxProbe::kPoseFloats * 4, "pose");
                dumpBuf(vp.pos4.Get(), (UINT64)(W / 4) * (H / 4) * 16, "pos4");
                dumpBuf(vp.nrm4.Get(), (UINT64)(W / 4) * (H / 4) * 16, "nrm4");
                dumpBuf(vp.probe.Get(), (UINT64)(W / 8) * (H / 8) * 48, "probe");
                dumpBuf(bOut.Get(), (UINT64)VoxProbe::OutFloats(W, H) * 4, "out");
                dumpBuf(vp.hist.Get(), (UINT64)VoxProbe::kHistU * 4, "hist");
                if (gauss && vp.gmisc) { dumpBuf(vp.gmisc.Get(), (UINT64)VoxProbe::kGCap * 4, "gkeys"); dumpBuf(vp.gpar.Get(), (UINT64)VoxProbe::kGCap * 64, "gpar"); }
                else { dumpBuf(vp.vox.Get(), (UINT64)VoxProbe::kNC * VoxProbe::kN3 * 16, "vox"); }
            }
            {   // probe means of the last frame (NCHW 9 x H8 x W8)
                float* O = nullptr; rbOut->Map(0, nullptr, (void**)&O); const size_t pl = (size_t)(W / 8) * (H / 8);
                for (size_t i = 0; i < pl; i++) { irrm += O[i] + O[pl + i] + O[2 * pl + i]; hitm += O[6 * pl + i]; distm += O[7 * pl + i]; facm += O[8 * pl + i]; }
                irrm /= 3.0 * pl; hitm /= pl; distm /= pl; facm /= pl; rbOut->Unmap(0, nullptr);
            }
            auto med = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            auto mean = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / v.size(); };
            auto p95 = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)(v.size() * 0.95)]; };
            printf("{\"res\": \"%ux%u\", \"cfg\": \"%s\", \"frames_timed\": %zu, \"update_ms_med\": %.3f, \"update_ms_mean\": %.3f, \"update_ms_p95\": %.3f, \"trace_ms_med\": %.3f, \"trace_ms_mean\": %.3f, \"trace_ms_p95\": %.3f, \"total_ms_med\": %.3f, "
                   "\"resets\": %u, \"live_last\": %u, \"live_max\": %u, \"insert_overflow_total\": %u, \"probe_mean_irr_ch0_2\": %.4f, \"hit\": %.4f, \"dist\": %.4f, \"facing\": %.4f}\n",
                W, H, cfgS.c_str(), upd.size(), med(upd), mean(upd), p95(upd), med(trc), mean(trc), p95(trc), med(upd) + med(trc), resets, live, maxLive, ovf, irrm, hitm, distm, facm);
            fflush(stdout);
        }
    }
    return 0;
}
