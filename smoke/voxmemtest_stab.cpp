// [voxstab] stability / reset scenarios of the persistent voxel memory (not shipped). Copy of voxmemtest.cpp's scene.
//   opennr_voxmemtest_stab <adapter N|warp>
// One synthetic timeline (room, exact depth + MV through a plugin-style hist ring that is packed every frame, the probe
// itself may be skipped), run twice: VoxStab on (new) and VoxStab off (old strict behaviour). The CPU side uses the same
// VoxStabDecide() as the plugin. Per scenario: did the memory reset (Pose valid = 0) inside its window, expected or not.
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
#include <algorithm>
#include <random>
#include "vox_probe_host.h"
#include "vox_stab.h"
using Microsoft::WRL::ComPtr;
struct V3 { float x, y, z; };
static V3 add(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static V3 mul(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
struct Cam { V3 p, r, u, f; };
static Cam CamYaw(V3 p, float yawRad) { Cam c; c.p = p; c.f = { std::sin(yawRad), 0, std::cos(yawRad) }; c.r = { std::cos(yawRad), 0, -std::sin(yawRad) }; c.u = { 0, 1, 0 }; return c; }
static float Trace(V3 o, V3 d, V3& col) {   // room: x in [-6,6], y in [0,4], z in [-10,30] (voxmemtest.cpp)
    float best = 1e9f; V3 n{};
    auto pl = [&](float t, V3 nn) { if (t > 1e-3f && t < best) { V3 h = add(o, mul(d, t)); if (h.x >= -6.01f && h.x <= 6.01f && h.y >= -0.01f && h.y <= 4.01f && h.z >= -10.01f && h.z <= 30.01f) { best = t; n = nn; } } };
    if (d.x != 0) { pl((-6 - o.x) / d.x, { 1, 0, 0 }); pl((6 - o.x) / d.x, { -1, 0, 0 }); }
    if (d.y != 0) { pl((0 - o.y) / d.y, { 0, 1, 0 }); pl((4 - o.y) / d.y, { 0, -1, 0 }); }
    if (d.z != 0) { pl((-10 - o.z) / d.z, { 0, 0, 1 }); pl((30 - o.z) / d.z, { 0, 0, -1 }); }
    V3 h = add(o, mul(d, best));
    int ck = ((int)std::floor(h.x) + (int)std::floor(h.y) + (int)std::floor(h.z)) & 1;
    col = { 0.3f + 0.4f * std::fabs(n.x) + 0.2f * ck, 0.3f + 0.4f * std::fabs(n.y), 0.3f + 0.4f * std::fabs(n.z) + 0.1f * ck };
    return best;
}
struct Fr { Cam cam; uint32_t W = 640, H = 360; bool skip = false, gameCut = false, badMv = false, zeroMv = false; };
struct Sc { const char* name; int a, b; bool expectReset; const char* why; };
int main(int argc, char** argv) {
    const bool warp = argc > 1 && std::string(argv[1]) == "warp";
    const int MW = 640, MH = 360, NH = 8; const float th = std::tan(30.f * 3.14159265f / 180.f), far_ = 100.f, D2R = 3.14159265f / 180.f;
    // ---- timeline
    std::vector<Fr> T; V3 p{ 0, 1.6f, 0 }; float yaw = 0; uint32_t W = 640, H = 360;
    auto push = [&](int cnt, float yawDeg, float speed) { for (int i = 0; i < cnt; i++) { yaw += yawDeg * D2R; p.z += speed * std::cos(yaw); p.x += speed * std::sin(yaw); Fr f; f.cam = CamYaw(p, yaw); f.W = W; f.H = H; T.push_back(f); } };
    push(20, 0.5f, 0.03f);                         // 0..19 steady (0 = first frame)
    push(8, 25.f, 0.03f);                          // 20..27 fast turn 25 deg/frame (old limit 20)
    push(9, 0.5f, 0.03f);                          // 28..36
    push(8, 0.5f, 0.03f); T[37].skip = true;      // 37..44: 1 skipped frame at 37
    T[41].skip = T[42].skip = true;                // 2 skipped frames 41,42
    W = 576; H = 324; push(10, 0.5f, 0.03f);       // 45..54 dyn-res step 640x360 -> 576x324 at 45
    W = 640; H = 360; push(10, 0.5f, 0.03f);       // 55..64 step back at 55
    push(10, 0.5f, 0.03f); T[66].badMv = true;     // 65..74 single bad-fit frame (garbage MV) at 66
    push(10, 0.5f, 0.03f); T[76].badMv = T[77].badMv = T[78].badMv = true;   // 75..84 three bad fits in a row
    { p = { 3.5f, 1.2f, 26.5f }; yaw = 0; push(1, 0, 0); T.back().zeroMv = true; push(9, 0.5f, 0.02f); }   // 85: teleport (no game flag, MV = 0), 86..94
    push(10, 0.5f, 0.03f); T[97].gameCut = true;   // 95..104 game reset flag at 97 (camera continuous)
    push(10, 0.5f, 0.03f); for (int i = 107; i <= 110; i++) T[i].skip = true;   // 105..114 4 skipped frames (long gap)
    W = 640; H = 272; push(8, 0.5f, 0.03f);        // 115..122 aspect change 16:9 -> 2.35:1 at 115
    const std::vector<Sc> SC = {
        { "first frame",                         0,  0,  true,  "first" },
        { "steady slow motion",                  1,  19, false, "" },
        { "fast turn 25 deg/frame x8",           20, 30, false, "" },
        { "1-frame gap",                         37, 39, false, "" },
        { "2-frame gap",                         41, 44, false, "" },
        { "dyn-res step 640x360->576x324",       45, 50, false, "" },
        { "dyn-res step 576x324->640x360",       55, 60, false, "" },
        { "single bad-fit frame",                66, 69, false, "" },
        { "3 bad fits in a row",                 76, 80, true,  "fitfail_streak" },
        { "teleport, no game flag (MV=0)",       85, 87, true,  "cut_detect" },
        { "game cut flag",                       97, 98, true,  "cut_flag" },
        { "4-frame gap",                         107, 112, true, "gap" },
        { "aspect change 16:9->2.35:1",          115, 116, true, "res" },
    };
    // ---- device
    ComPtr<IDXGIFactory4> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac)); ComPtr<IDXGIAdapter1> ad;
    if (warp) fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)); else fac->EnumAdapters1(argc > 1 ? atoi(argv[1]) : 0, &ad);
    if (!ad) { printf("no adapter\n"); return 1; }
    DXGI_ADAPTER_DESC1 dd; ad->GetDesc1(&dd); printf("adapter: %ls\n", dd.Description);
    ComPtr<ID3D12Device> d; if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) { printf("device failed\n"); return 1; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12CommandAllocator> ca; d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fe; d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)); HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); UINT64 fv = 0;
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); ca->Reset(); cl->Reset(ca.Get(), nullptr); };
    auto mkbuf = [&](UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES s) { ComPtr<ID3D12Resource> r; D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl }; d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, s, nullptr, IID_PPV_ARGS(&r)); return r; };
    const size_t nMax = (size_t)MW * MH;
    auto bRgb = mkbuf(nMax * 12, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bDep = mkbuf(nMax * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bRing = mkbuf(nMax * 16 * NH, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bOut = mkbuf((UINT64)VoxProbe::OutFloats(MW, MH) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto up = mkbuf(nMax * 32, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto rb = mkbuf(VoxProbe::kPoseFloats * 4 + 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::mt19937 rng(1234); std::uniform_real_distribution<float> U(-0.15f, 0.15f);
    int allOk = 1;
    for (int pass = 0; pass < 2; pass++) {
        VoxStabCfg cfg; cfg.on = pass == 0;
        VoxProbe vp; if (!vp.Init(d.Get(), MW, MH)) { printf("init failed: %s\n", vp.err); return 1; }   // fresh state per pass
        printf("==== VoxStab %s ====\n", cfg.on ? "ON (new)" : "OFF (old strict behaviour)");
        // plugin-side state (opennr_provider.cpp Ctx)
        uint32_t histCount = 0, voxPrevFrame = 0, voxPrevW = 0, voxPrevH = 0, ringLastF = 0, ringLastW = 0, ringLastH = 0, ringPrevF = 0, ringPrevW = 0, ringPrevH = 0; bool voxMemPrev = false;
        std::vector<int> valid(T.size(), -1), reason(T.size(), -1), coast(T.size(), 0), cpuHard(T.size(), 0);
        Cam cf{}; float scale = 1; float maxAng = 0, maxPos = 0;
        for (size_t fi = 0; fi < T.size(); fi++) {
            const uint32_t f = (uint32_t)fi + 1;   // plugin frame ids start at 1
            const Fr& F = T[fi]; const Cam& c = F.cam; const Cam& cp = fi ? T[fi - 1].cam : F.cam;
            const uint32_t w = F.W, h = F.H; const size_t n = (size_t)w * h; const float asp = float(w) / h;
            float* P = nullptr; up->Map(0, nullptr, (void**)&P);
            float* rgbp = P; float* depp = P + n * 3; float* ringp = P + n * 4;
            for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                float ndx = (2.f * (x + 0.5f) / w - 1.f) * th * asp, ndy = (1.f - 2.f * (y + 0.5f) / h) * th;
                V3 dir = add(c.f, add(mul(c.r, ndx), mul(c.u, ndy)));
                V3 col; float t = Trace(c.p, dir, col); V3 X = add(c.p, mul(dir, t));
                float zl = std::min(t / far_, 1.f), g = std::log2(1.f + 1000.f * zl) / std::log2(1001.f);
                rgbp[i] = col.x; rgbp[n + i] = col.y; rgbp[2 * n + i] = col.z; depp[i] = g;
                V3 rel = add(X, mul(cp.p, -1)); float zc = dot(rel, cp.f);
                float px = (dot(rel, cp.r) / zc / (th * asp) + 1.f) * 0.5f * w - 0.5f, py = (1.f - dot(rel, cp.u) / zc / th) * 0.5f * h - 0.5f;
                float mx = (px - x) / w, my = (py - y) / h;
                if (zc <= 0.01f) { mx = 0; my = 0; }
                if (F.zeroMv) { mx = 0; my = 0; }
                if (F.badMv) { mx = U(rng); my = U(rng); }
                ringp[i * 4 + 0] = mx; ringp[i * 4 + 1] = my; ringp[i * 4 + 2] = g; ringp[i * 4 + 3] = 0;
            }
            up->Unmap(0, nullptr);
            // plugin: reset flag, pack (ring slot f % NHIST, every frame), then the probe unless skipped
            const bool gameReset = F.gameCut; if (gameReset) histCount = 0;
            const uint32_t slot = f % NH;
            cl->CopyBufferRegion(bRing.Get(), (UINT64)slot * n * 16, up.Get(), n * 16, n * 16);
            histCount++;
            ringPrevF = ringLastF; ringPrevW = ringLastW; ringPrevH = ringLastH; ringLastF = f; ringLastW = w; ringLastH = h;
            if (F.skip) { flush(); continue; }
            cl->CopyBufferRegion(bRgb.Get(), 0, up.Get(), 0, n * 12); cl->CopyBufferRegion(bDep.Get(), 0, up.Get(), n * 12, n * 4);
            D3D12_RESOURCE_BARRIER b{}; b.Transition.pResource = bRing.Get(); b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; cl->ResourceBarrier(1, &b);
            VoxStabIn si; si.gameReset = gameReset; si.memPrev = voxMemPrev; si.haveMv = true; si.histCount = histCount;
            si.f = f; si.prevF = voxPrevFrame; si.prevW = voxPrevW; si.prevH = voxPrevH; si.w = w; si.h = h;
            si.ringPrevOk = ringPrevF + 1 == f && ringPrevW == w && ringPrevH == h;
            const VoxStabOut so = VoxStabDecide(cfg, si);
            VoxProbe::Opts o; o.mem = true; o.ring = bRing->GetGPUVirtualAddress(); o.curSlot = slot; o.prevSlot = (f - 1) % NH; o.thGame = th;
            VoxStabApply(cfg, so, o);
            vp.Record(cl.Get(), bRgb->GetGPUVirtualAddress(), bDep->GetGPUVirtualAddress(), bOut->GetGPUVirtualAddress(), w, h, o);
            cl->CopyBufferRegion(rb.Get(), 0, vp.pose.Get(), 0, VoxProbe::kPoseFloats * 4);
            cl->CopyBufferRegion(rb.Get(), VoxProbe::kPoseFloats * 4, vp.hist.Get(), (UINT64)196608 * 4, 32);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON; cl->ResourceBarrier(1, &b);
            flush();
            if (d->GetDeviceRemovedReason() != S_OK) { printf("device removed 0x%08lx at frame %zu\n", (unsigned long)d->GetDeviceRemovedReason(), fi); return 1; }
            voxPrevFrame = f; voxPrevW = w; voxPrevH = h; voxMemPrev = true;
            char* R = nullptr; rb->Map(0, nullptr, (void**)&R); const float* pz = (const float*)R; const uint32_t* hr = (const uint32_t*)(R + VoxProbe::kPoseFloats * 4);
            float med; memcpy(&med, &hr[5], 4);
            valid[fi] = pz[12] > 0.5f; reason[fi] = (int)pz[29]; coast[fi] = pz[28] > 0.5f; cpuHard[fi] = so.hard;
            // pose error vs truth relative to the last fresh frame (estimate: camera(fresh) coords, median-normalised metres)
            if (!valid[fi]) { cf = c; scale = 3.f / (med * far_); }
            V3 fw{ pz[9], pz[10], pz[11] }, tf{ dot(c.f, cf.r), dot(c.f, cf.u), dot(c.f, cf.f) };
            float ang = std::acos(std::min(1.f, std::max(-1.f, dot(fw, tf) / std::sqrt(dot(fw, fw) * dot(tf, tf) + 1e-20f)))) * 57.2958f;
            V3 dp = add(c.p, mul(cf.p, -1)); V3 tp{ dot(dp, cf.r) * scale, dot(dp, cf.u) * scale, dot(dp, cf.f) * scale };
            V3 e = add(V3{ pz[0], pz[1], pz[2] }, mul(tp, -1)); float pe = std::sqrt(dot(e, e)) / std::max(scale, 1e-6f);
            if (valid[fi] && fi < 85) { maxAng = std::max(maxAng, ang); maxPos = std::max(maxPos, pe); }
            if (!valid[fi] || coast[fi] || so.hard || so.nofit || so.gapExtra || fi % 20 == 0)
                printf("  frame %3zu %ux%u %-8s gpu %-14s cpu %-8s gap+%u nofit %d rel %.4f n %5.0f ratio %.2f dlog %.2f dbg %.2f streak %.0f fwd_err %.2f deg pos_err %.3f m\n",
                    fi, w, h, valid[fi] ? (coast[fi] ? "COAST" : "tracked") : "RESET", VoxGpuReasonStr(reason[fi]), so.hard ? VoxReasonStr(so.hard) : "-", so.gapExtra, (int)so.nofit,
                    pz[13], pz[14], pz[34], pz[35], pz[36], pz[23], ang, pe);
            rb->Unmap(0, nullptr);
        }
        printf("  %-34s | %-12s | %-8s | %-20s | %s\n", "scenario (frames)", "expected", "reset", "reason", "result");
        for (const Sc& s : SC) {
            bool rs = false; std::string why;
            for (int i = s.a; i <= s.b; i++) if (valid[i] == 0) { rs = true; if (why.empty()) why = cpuHard[i] ? VoxReasonStr(cpuHard[i]) : VoxGpuReasonStr(reason[i]); }
            const bool pass_ = rs == s.expectReset && (!rs || why == s.why);
            if (cfg.on && !pass_) allOk = 0;
            char nm[64]; snprintf(nm, sizeof nm, "%s (%d-%d)", s.name, s.a, s.b);
            printf("  %-34s | %-12s | %-8s | %-20s | %s\n", nm, s.expectReset ? (std::string("yes ") + s.why).c_str() : "no", rs ? "YES" : "no", rs ? why.c_str() : "-", cfg.on ? (pass_ ? "PASS" : "FAIL") : "(old)");
        }
        printf("  max pose error while tracked/coasting before the teleport: fwd %.2f deg, pos %.3f m\n", maxAng, maxPos);
    }
    printf("{\"voxstab_all_pass\": %d}\n", allOk);
    return allOk ? 0 : 2;
}
