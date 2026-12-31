// [voxmem] standalone check of the persistent voxel memory (not shipped).
//   opennr_voxmemtest <adapter N|warp> [frames] [yawDegPerFrame] [outDir]
// Synthetic room (box) seen by a camera that yaws + moves; exact depth / MV are computed on the CPU and fed through a
// plugin-style hist ring. Prints the estimated pose vs. truth per frame, cut handling, GPU ms with/without memory, and
// writes the two debug views as PPM.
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
#include "vox_probe_host.h"
using Microsoft::WRL::ComPtr;
struct V3 { float x, y, z; };
static V3 add(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static V3 mul(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
struct Cam { V3 p, r, u, f; };
static Cam CamAt(int fr, float yawDeg, float speed) {
    float a = fr * yawDeg * 3.14159265f / 180.f;
    Cam c; c.p = { 0.3f * std::sin(fr * 0.05f), 1.6f, speed * fr }; c.f = { std::sin(a), 0, std::cos(a) }; c.r = { std::cos(a), 0, -std::sin(a) }; c.u = { 0, 1, 0 };
    return c;
}
// room: x in [-6,6], y in [0,4], z in [-10,30]; returns t along ray, colour
static float Trace(V3 o, V3 d, V3& col) {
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
int main(int argc, char** argv) {
    const bool warp = argc > 1 && std::string(argv[1]) == "warp";
    const int frames = argc > 2 ? atoi(argv[2]) : 120; const float yaw = argc > 3 ? (float)atof(argv[3]) : 0.5f; std::string od = argc > 4 ? argv[4] : ".";
    const int W = 640, H = 360, NH = 8; const float th = std::tan(30.f * 3.14159265f / 180.f), asp = float(W) / H, far_ = 100.f, speed = 0.03f;
    ComPtr<IDXGIFactory4> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac)); ComPtr<IDXGIAdapter1> ad;
    if (warp) fac->EnumWarpAdapter(IID_PPV_ARGS(&ad)); else fac->EnumAdapters1(argc > 1 ? atoi(argv[1]) : 0, &ad);
    if (!ad) { printf("no adapter\n"); return 1; }
    DXGI_ADAPTER_DESC1 dd; ad->GetDesc1(&dd); printf("adapter: %ls\n", dd.Description);
    if (GetEnvironmentVariableA("OPENNR_D3DDEBUG", nullptr, 0)) { ComPtr<ID3D12Debug> dbg; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); printf("debug layer on\n"); } }
    ComPtr<ID3D12Device> d; if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) { printf("device failed\n"); return 1; }
    VoxProbe vp; if (!vp.Init(d.Get(), W, H)) { printf("init failed: %s\n", vp.err); return 1; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12CommandAllocator> ca; d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    ComPtr<ID3D12Fence> fe; d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)); HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); UINT64 fv = 0;
    auto flush = [&]() { cl->Close(); ID3D12CommandList* l[] = { cl.Get() }; q->ExecuteCommandLists(1, l); q->Signal(fe.Get(), ++fv); fe->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, INFINITE); ca->Reset(); cl->Reset(ca.Get(), nullptr); };
    auto mkbuf = [&](UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES s) { ComPtr<ID3D12Resource> r; D3D12_HEAP_PROPERTIES hp{ t }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl }; d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, s, nullptr, IID_PPV_ARGS(&r)); return r; };
    const size_t n = (size_t)W * H; const UINT64 outB = (UINT64)VoxProbe::OutFloats(W, H) * 4;
    auto bRgb = mkbuf(n * 12, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bDep = mkbuf(n * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bRing = mkbuf(n * 16 * NH, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto bOut = mkbuf(outB, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto up = mkbuf(n * 32, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto rb = mkbuf(128 + n * 4 + 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_QUERY_HEAP_DESC qh{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 }; ComPtr<ID3D12QueryHeap> heap; d->CreateQueryHeap(&qh, IID_PPV_ARGS(&heap));
    auto tb = mkbuf(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    UINT64 freq = 1; q->GetTimestampFrequency(&freq);
    std::vector<float> zbuf[2];
    const int cutAt = frames / 2;
    double msMem = 0, msOff = 0; int nMem = 0, nOff = 0; int tracked = 0, fails = 0;
    float poseErrMaxDeg = 0, posErrMax = 0; V3 p0{}; float s0 = 0;
    for (int pass = 0; pass < 2; pass++) {   // pass 0: memory on (+ cut at the middle); pass 1: memory off (timing reference)
        const bool mem = pass == 0;
        for (int fr = 0; fr < (mem ? frames : 30); fr++) {
            Cam c = CamAt(fr, yaw, speed), cp = CamAt(fr - 1, yaw, speed);
            float* P = nullptr; up->Map(0, nullptr, (void**)&P);
            float* rgbp = P; float* depp = P + n * 3; float* ringp = P + n * 4;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                size_t i = (size_t)y * W + x;
                float ndx = (2.f * (x + 0.5f) / W - 1.f) * th * asp, ndy = (1.f - 2.f * (y + 0.5f) / H) * th;
                V3 dir = add(c.f, add(mul(c.r, ndx), mul(c.u, ndy)));   // z-forward = 1 -> t is view depth
                V3 col; float t = Trace(c.p, dir, col);
                V3 X = add(c.p, mul(dir, t));
                float zl = std::min(t / far_, 1.f), g = std::log2(1.f + 1000.f * zl) / std::log2(1001.f);
                rgbp[i] = col.x; rgbp[n + i] = col.y; rgbp[2 * n + i] = col.z; depp[i] = g;
                V3 rel = add(X, mul(cp.p, -1)); float zc = dot(rel, cp.f);
                float px = (dot(rel, cp.r) / zc / (th * asp) + 1.f) * 0.5f * W - 0.5f, py = (1.f - dot(rel, cp.u) / zc / th) * 0.5f * H - 0.5f;
                ringp[i * 4 + 0] = (px - x) / W; ringp[i * 4 + 1] = (py - y) / H; ringp[i * 4 + 2] = g; ringp[i * 4 + 3] = 0;
            }
            up->Unmap(0, nullptr);
            const uint32_t slot = fr % NH;
            cl->CopyBufferRegion(bRgb.Get(), 0, up.Get(), 0, n * 12); cl->CopyBufferRegion(bDep.Get(), 0, up.Get(), n * 12, n * 4);
            cl->CopyBufferRegion(bRing.Get(), (UINT64)slot * n * 16, up.Get(), n * 16, n * 16);
            D3D12_RESOURCE_BARRIER b{}; b.Transition.pResource = bRing.Get(); b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; cl->ResourceBarrier(1, &b);
            VoxProbe::Opts o; o.mem = mem; o.ring = bRing->GetGPUVirtualAddress(); o.curSlot = slot; o.prevSlot = (fr + NH - 1) % NH; o.thGame = th;
            o.cut = fr == 0 || (mem && fr == cutAt); o.dbg = (mem && (fr == cutAt - 1 || fr == frames - 1)) ? 2 : (mem && (fr == cutAt - 2 || fr == frames - 2)) ? 1 : 0;
            cl->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            vp.Record(cl.Get(), bRgb->GetGPUVirtualAddress(), bDep->GetGPUVirtualAddress(), bOut->GetGPUVirtualAddress(), W, H, o);
            cl->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            cl->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tb.Get(), 0);
            cl->CopyBufferRegion(rb.Get(), 0, vp.pose.Get(), 0, 128);
            cl->CopyBufferRegion(rb.Get(), 128, vp.dbg.Get(), 0, n * 4);
            cl->CopyBufferRegion(rb.Get(), 128 + n * 4, vp.hist.Get(), (UINT64)196608 * 4, 32);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON; cl->ResourceBarrier(1, &b);
            flush();
            if (d->GetDeviceRemovedReason() != S_OK) { printf("device removed 0x%08lx at frame %d\n", (unsigned long)d->GetDeviceRemovedReason(), fr); return 1; }
            UINT64* t = nullptr; tb->Map(0, nullptr, (void**)&t); double ms = double(t[1] - t[0]) * 1000.0 / double(freq); tb->Unmap(0, nullptr);
            if (fr >= 5) { if (mem) { msMem += ms; nMem++; } else { msOff += ms; nOff++; } }
            char* R = nullptr; rb->Map(0, nullptr, (void**)&R); const float* pz = (const float*)R;
            const uint32_t* hr = (const uint32_t*)(R + 128 + n * 4); float med; memcpy(&med, &hr[5], 4);
            if (mem) {
                // truth relative to the last fresh frame (estimated pose is camera(fresh) coordinates, depth unit = median-normalised)
                static Cam cf; static float scale = 1; static float medF = 0;
                if (pz[12] < 0.5f) { cf = c; medF = med; scale = 3.f / (medF * far_); }   // metres_est = metres_true * scale
                V3 fw{ pz[9], pz[10], pz[11] };
                V3 tf{ dot(c.f, cf.r), dot(c.f, cf.u), dot(c.f, cf.f) };
                float ang = std::acos(std::min(1.f, std::max(-1.f, dot(fw, tf) / std::sqrt(dot(fw, fw) * dot(tf, tf) + 1e-20f)))) * 57.2958f;
                V3 dp = add(c.p, mul(cf.p, -1)); V3 tp{ dot(dp, cf.r) * scale, dot(dp, cf.u) * scale, dot(dp, cf.f) * scale };
                V3 ep{ pz[0], pz[1], pz[2] }; V3 e = add(ep, mul(tp, -1)); float pe = std::sqrt(dot(e, e)) / std::max(scale, 1e-6f);   // error in true metres
                if (pz[12] > 0.5f) { tracked++; poseErrMaxDeg = std::max(poseErrMaxDeg, ang); posErrMax = std::max(posErrMax, pe); } else if (fr != 0 && fr != cutAt) fails++;
                if (fr < 4 || fr % 10 == 0 || fr == cutAt || fr == cutAt + 1 || fr == frames - 1)
                    printf("{\"frame\": %d, \"valid\": %.0f, \"rel_rms\": %.4f, \"n\": %.0f, \"age\": %.0f, \"resets\": %.0f, \"fails\": %.0f, \"fwd_err_deg\": %.3f, \"pos_err_m\": %.3f, \"median\": %.5f, \"ms\": %.3f}\n",
                        fr, pz[12], pz[13], pz[14], pz[15], pz[16], pz[17], ang, pe, med, ms);
                if (o.dbg) {   // debug view -> PPM (rgb444)
                    const uint32_t* D = (const uint32_t*)(R + 128); size_t nonEmpty = 0;
                    std::string fn = od + "\\voxdbg_" + (o.dbg == 1 ? "memory_" : "3rdperson_") + std::to_string(fr) + ".ppm";
                    FILE* f = fopen(fn.c_str(), "wb"); fprintf(f, "P6 %d %d 255\n", W, H);
                    for (size_t i = 0; i < n; i++) { uint32_t v = D[i]; unsigned char px[3] = { 5, 5, 8 }; if (v != 0xffffffffu) { nonEmpty++; px[0] = (unsigned char)(((v >> 8) & 15) * 17); px[1] = (unsigned char)(((v >> 4) & 15) * 17); px[2] = (unsigned char)((v & 15) * 17); } fwrite(px, 1, 3, f); }
                    fclose(f); printf("{\"debug_view\": %d, \"frame\": %d, \"non_empty_px\": %zu, \"file\": \"%s\"}\n", o.dbg, fr, nonEmpty, fn.c_str());
                }
            }
            rb->Unmap(0, nullptr);
        }
    }
    printf("{\"tracked\": %d, \"fit_fails\": %d, \"max_fwd_err_deg\": %.3f, \"max_pos_err_m\": %.3f, \"gpu_ms_mem\": %.3f, \"gpu_ms_off\": %.3f}\n", tracked, fails, poseErrMaxDeg, posErrMax, nMem ? msMem / nMem : 0, nOff ? msOff / nOff : 0);
    return 0;
}
