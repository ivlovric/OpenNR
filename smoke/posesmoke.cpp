// [posecap 2026-12-02] Offline smoke for pose capture + pose-matched raster selection (no game, no OptiScaler).
// A synthetic 3D scene (ground, walls, pillars; world-anchored HDR texture, real parallax) is rendered on the CPU along a deterministic
// camera path ("benchmark") with Halton jitter. Every frame: slSetConstants (IAT -> fake sl.interposer.dll) then slEvaluateFeature, whose
// callback runs OpenNR ffxDispatch, exactly like Cyberpunk -> Streamline -> NGX -> OptiScaler -> OpenNR. Modes (one process each):
//   pt  <T>        reference run: 24 virtual fps, ~40 ms wall per frame, interval capture (pt_on), 169 ms
//   rt  <T> <off>  raster run: 85 virtual fps, time offset <off> s, tag rt_off, pose selection against OPENNR_CAP_POSEREF; constants of
//                  frame i+1 are set BEFORE frame i is evaluated (pipelined game) to prove frame-token matching
//   tp  <T> <ms>   throughput: static frame, max fps, interval <ms>, no selection (CapturePoseRef off), reports drops
//   lat <T>        dispatch OUTSIDE slEvaluateFeature (pose_source must be sl_latest)
// usage: opennr_posesmoke.exe <OpenNR.dll> <outdir> <mode> <W> <H> <T> [arg]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <thread>
#include <chrono>
#include <cstring>
#include <string>
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
#include "sl.h"
using Microsoft::WRL::ComPtr;
extern "C" __declspec(dllimport) void fake_sl_set_eval_callback(void (*cb)(void*), void* ud);
#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)
static uint16_t H16(float f) { uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00); uint32_t h = s | (e << 10) | (m >> 13); uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return (uint16_t)h; }

struct V3 { float x, y, z; };
static V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; } static V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static V3 operator*(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; } static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 nrm(V3 a) { float l = std::sqrt(dot(a, a)); return a * (1.f / l); }
struct Cam { V3 pos, R, U, F; };
static Cam CamAt(double t) {   // deterministic "benchmark" path (LH: x right, y up, z forward)
    Cam c; c.pos = { float(1.5 * std::sin(0.35 * t)), float(1.6 + 0.2 * std::sin(0.5 * t)), float(0.8 * t) };
    const float yaw = float(0.25 * std::sin(0.3 * t)), pitch = float(-0.05 + 0.03 * std::sin(0.7 * t));
    c.F = nrm({ std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch) });
    c.R = nrm({ c.F.z, 0.f, -c.F.x }); c.U = { c.F.y * c.R.z - c.F.z * c.R.y, c.F.z * c.R.x - c.F.x * c.R.z, c.F.x * c.R.y - c.F.y * c.R.x };
    return c;
}
static float Hash(int x, int y) { uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return float(h ^ (h >> 16)) / 4294967295.f; }
static float Noise(float x, float y) { int ix = (int)std::floor(x), iy = (int)std::floor(y); float fx = x - ix, fy = y - iy; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    float a = Hash(ix, iy), b = Hash(ix + 1, iy), c = Hash(ix, iy + 1), d = Hash(ix + 1, iy + 1); return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy; }
static float Tex(float u, float v) { return 0.05f + 2.5f * (0.55f * Noise(u * 1.7f, v * 1.7f) + 0.3f * Noise(u * 6.1f, v * 6.1f) + 0.15f * Noise(u * 23.f, v * 23.f)) * (((int(std::floor(u)) + int(std::floor(v))) & 1) ? 1.f : 0.55f); }
// ray -> nearest hit: returns t along dir (dir not normalised: t*dir), colour, 0 = sky
static float Trace(V3 o, V3 d, float& col) {
    float tb = 1e30f; col = 0.f; int what = 0; V3 hp{};
    auto take = [&](float t, int w) { if (t > 1e-4f && t < tb) { tb = t; what = w; } };
    if (d.y < 0) take(-o.y / d.y, 1);
    if (d.x != 0) { take((-8.f - o.x) / d.x, 2); take((8.f - o.x) / d.x, 2); }
    if (d.z != 0) take((60.f - o.z) / d.z, 3);
    for (int iz = 0; iz < 9; iz++) for (int ix = 0; ix < 4; ix++) {   // pillars r 0.35, h 3.5
        const float cx = (ix == 0 ? -5.f : ix == 1 ? -2.5f : ix == 2 ? 2.5f : 5.f) + (iz & 1) * 0.7f, cz = 4.f + iz * 6.f, r = 0.35f;
        const float ox = o.x - cx, oz = o.z - cz, a = d.x * d.x + d.z * d.z, b = 2 * (ox * d.x + oz * d.z), c = ox * ox + oz * oz - r * r, D = b * b - 4 * a * c;
        if (D < 0 || a < 1e-12f) continue; const float t = (-b - std::sqrt(D)) / (2 * a); if (t <= 1e-4f || t >= tb) continue;
        const float y = o.y + t * d.y; if (y >= 0 && y <= 3.5f) { tb = t; what = 4 + iz * 4 + ix; }
    }
    if (!what) { col = 0.6f; return 0.f; }
    hp = o + d * tb;
    if (what == 1) col = Tex(hp.x, hp.z); else if (what == 2) col = 0.8f * Tex(hp.z, hp.y + 11.f); else if (what == 3) col = 1.2f * Tex(hp.x + 31.f, hp.y);
    else { const int k = what - 4; const float cx = ((k & 3) == 0 ? -5.f : (k & 3) == 1 ? -2.5f : (k & 3) == 2 ? 2.5f : 5.f) + ((k >> 2) & 1) * 0.7f, cz = 4.f + (k >> 2) * 6.f;
           col = 1.5f * Tex(std::atan2(hp.z - cz, hp.x - cx) * 2.f, hp.y * 2.f); }
    return tb;
}
static float Halton(int i, int b) { float f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i /= b; } return r; }

struct Tok : sl::FrameToken { uint32_t v = 0; operator uint32_t() const override { return v; } };
struct Ctx { PfnFfxDispatch dispatch = nullptr; ffxContext* ctx = nullptr; ffxDispatchDescUpscale* dd = nullptr; uint32_t rc = 0; };
static void EvalCb(void* p) { Ctx* c = (Ctx*)p; c->rc = c->dispatch(c->ctx, &c->dd->header); }

int main(int argc, char** argv) {
    if (argc < 7) { printf("usage: %s OpenNR.dll outdir mode W H T [arg]\n", argv[0]); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string mode = argv[3]; const int W = atoi(argv[4]), H = atoi(argv[5]); const double T = atof(argv[6]); const double arg = argc > 7 ? atof(argv[7]) : 0.0;
    const bool isPt = mode == "pt" || mode == "lat", isRt = mode == "rt", isTp = mode == "tp";
    const double vfps = isPt ? 24.0 : 85.0, toff = isRt ? arg : 0.0;
    SetEnvironmentVariableA("OPENNR_CAP_OUT", argv[2]); SetEnvironmentVariableA("OPENNR_ENABLED", "0"); SetEnvironmentVariableA("OPENNR_CHAIN", "2");
    ComPtr<IDXGIFactory6> fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    ComPtr<IDXGIAdapter1> ad; CK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    ComPtr<ID3D12Device> dev; CK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT }; ComPtr<ID3D12CommandQueue> q; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alc; CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alc)));
    ComPtr<ID3D12GraphicsCommandList> cl; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alc.Get(), nullptr, IID_PPV_ARGS(&cl))); cl->Close();
    ComPtr<ID3D12Fence> fence; CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); UINT64 fv = 0; HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto flush = [&]() { q->Signal(fence.Get(), ++fv); fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 5000); HRESULT rr = dev->GetDeviceRemovedReason(); if (FAILED(rr)) { printf("{\"device_removed\": \"0x%08lx\"}\n", (unsigned long)rr); exit(3); } };
    auto tex = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& r) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT }; D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, (UINT64)W, (UINT)H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl };
        return dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)); };
    ComPtr<ID3D12Resource> tCol, tDep, tMv, tOut;
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tCol));
    CK(tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tDep));
    CK(tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tMv));
    CK(tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tOut));
    const UINT64 rowC = ((UINT64)W * 8 + 255) & ~255ull, rowD = ((UINT64)W * 4 + 255) & ~255ull, up = rowC * H + rowD * H * 2;
    D3D12_HEAP_PROPERTIES uh{ D3D12_HEAP_TYPE_UPLOAD }; D3D12_RESOURCE_DESC bd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, up, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
    ComPtr<ID3D12Resource> ub[2]; for (auto& b : ub) CK(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&b)));
    HMODULE m = LoadLibraryA(argv[1]); if (!m) { printf("cannot load %s (%lu)\n", argv[1], GetLastError()); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext"); auto dispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
    auto capCmd = (int (*)(int, int))GetProcAddress(m, "OpenNR_CaptureCmd"); auto capDir = (int (*)(char*, int))GetProcAddress(m, "OpenNR_CaptureLastDir");
    if (!capCmd || !capDir) { printf("{\"error\": \"no OpenNR_CaptureCmd export\"}\n"); return 1; }
    ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = dev.Get();
    ffxCreateContextDescUpscale cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; cd.header.pNext = &be.header;
    cd.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DEPTH_INVERTED; cd.maxRenderSize = { (uint32_t)W, (uint32_t)H }; cd.maxUpscaleSize = { (uint32_t)W, (uint32_t)H };
    ffxContext ctx = nullptr; auto r = create(&ctx, &cd.header, nullptr); if (r) { printf("{\"create\": %u}\n", r); return 1; }
    printf("{\"pose_hook\": %d}\n", capCmd(15, 0));
    capCmd(8, 0); capCmd(9, 0); capCmd(7, 1); capCmd(11, 24); capCmd(16, 1);
    if (isPt) { capCmd(6, 169); SetEnvironmentVariableA("OPENNR_CAP_POSEREF", "off"); capCmd(10, 0); }
    else if (isTp) { capCmd(6, (int)(arg > 0 ? arg : 118)); SetEnvironmentVariableA("OPENNR_CAP_POSEREF", "off"); capCmd(10, 0); }
    else { capCmd(6, 169); capCmd(10, 0); capCmd(13, 400); char mr[8] = {}; if (GetEnvironmentVariableA("OPENNR_CAP_MULTIRUN", mr, sizeof mr)) capCmd(18, atoi(mr)); }   // OPENNR_CAP_POSEREF set by the caller
    const float f = H * 0.5f / std::tan(0.5f * 1.0471976f), nearZ = 0.1f;
    sl::ViewportHandle vp(0u);
    auto consts = [&](uint32_t i, double t, float jx, float jy) {
        const Cam c = CamAt(t); sl::Constants k{};
        k.cameraPos = { c.pos.x, c.pos.y, c.pos.z }; k.cameraRight = { c.R.x, c.R.y, c.R.z }; k.cameraUp = { c.U.x, c.U.y, c.U.z }; k.cameraFwd = { c.F.x, c.F.y, c.F.z };
        float M[16] = { 2 * f / W, 0, 0, 0,  0, 2 * f / H, 0, 0,  0, 0, 0, 1,  0, 0, nearZ, 0 }; memcpy(&k.cameraViewToClip, M, 64);
        k.jitterOffset = { jx, jy }; k.mvecScale = { 1.f, 1.f }; k.cameraNear = nearZ; k.cameraFar = 100000.f; k.cameraFOV = 1.0471976f; k.cameraAspectRatio = float(W) / H;
        k.depthInverted = sl::Boolean::eTrue; k.cameraMotionIncluded = sl::Boolean::eTrue; k.motionVectors3D = sl::Boolean::eFalse; k.reset = sl::Boolean::eFalse;
        Tok tk; tk.v = i; slSetConstants(k, tk, vp);
    };
    const unsigned nth = std::max(2u, std::thread::hardware_concurrency());
    auto render = [&](uint8_t* p, double t, double tPrev, float jx, float jy) {
        const Cam c = CamAt(t), cp = CamAt(tPrev);
        auto band = [&](int y0, int y1) {
            for (int y = y0; y < y1; y++) {
                auto* rc = (uint16_t*)(p + rowC * y); auto* rd = (float*)(p + rowC * H + rowD * y); auto* rm = (uint16_t*)(p + rowC * H + rowD * H + rowD * y);
                for (int x = 0; x < W; x++) {
                    const float sx = x + 0.5f - jx, sy = y + 0.5f - jy;   // content displaced by +jitter
                    const float vx = (sx - W * 0.5f) / f, vy = -(sy - H * 0.5f) / f;
                    const V3 d = c.R * vx + c.U * vy + c.F; float col; const float tt = Trace(c.pos, d, col);
                    rc[x * 4] = H16(col); rc[x * 4 + 1] = H16(col * 0.85f); rc[x * 4 + 2] = H16(col * 0.7f); rc[x * 4 + 3] = H16(1);
                    float mx = 0, my = 0;
                    if (tt > 0) {
                        rd[x] = nearZ / tt;   // view z = tt (d has unit forward component)
                        const V3 X = c.pos + d * tt, qv = X - cp.pos; const float zp = dot(qv, cp.F);
                        if (zp > 1e-4f) { const float up2 = W * 0.5f + f * dot(qv, cp.R) / zp, vp2 = H * 0.5f - f * dot(qv, cp.U) / zp;
                            const float ux = W * 0.5f + f * vx, vy2 = H * 0.5f - f * vy; mx = up2 - ux; my = vp2 - vy2; }   // backward, jitter-free
                    } else rd[x] = 0.f;
                    rm[x * 2] = H16(mx); rm[x * 2 + 1] = H16(my);
                }
            }
        };
        std::vector<std::thread> th; const int step = (H + (int)nth - 1) / (int)nth;
        for (unsigned i = 0; i < nth; i++) { const int a = (int)i * step, b = std::min(H, a + step); if (a < b) th.emplace_back(band, a, b); }
        for (auto& x : th) x.join();
    };
    ffxDispatchDescUpscale dd{}; Ctx cb{ dispatch, &ctx, &dd, 0 }; fake_sl_set_eval_callback(&EvalCb, &cb);
    const int frames = isTp ? 1000000 : (int)std::ceil(T * vfps) + 1;
    const auto wall0 = std::chrono::steady_clock::now();
    int i = 0; bool started = false;
    for (; i < frames; i++) {
        const double t = toff + i / vfps, tPrev = toff + (i > 0 ? i - 1 : 0) / vfps;
        const float jx = Halton(i % 8 + 1, 2) - 0.5f, jy = Halton(i % 8 + 1, 3) - 0.5f;
        const auto ft0 = std::chrono::steady_clock::now();
        uint8_t* p = nullptr; ID3D12Resource* u = ub[i & 1].Get(); u->Map(0, nullptr, (void**)&p);
        if (!isTp || i < 2) render(p, t, tPrev, jx, jy);
        u->Unmap(0, nullptr);
        alc->Reset(); cl->Reset(alc.Get(), nullptr);
        ID3D12Resource* rs[3] = { tCol.Get(), tDep.Get(), tMv.Get() };
        if (i > 0) { D3D12_RESOURCE_BARRIER b[3] = {}; for (int k = 0; k < 3; k++) { b[k].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[k].Transition = { rs[k], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST }; } cl->ResourceBarrier(3, b); }
        auto copy = [&](ID3D12Resource* tx, DXGI_FORMAT fm, UINT64 off, UINT64 row) {
            D3D12_TEXTURE_COPY_LOCATION d{ tx, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; d.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION s{ u, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; s.PlacedFootprint = { off, { fm, (UINT)W, (UINT)H, 1, (UINT)row } };
            cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr); };
        copy(tCol.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, rowC); copy(tDep.Get(), DXGI_FORMAT_R32_FLOAT, rowC * H, rowD); copy(tMv.Get(), DXGI_FORMAT_R16G16_FLOAT, rowC * H + rowD * H, rowD);
        { D3D12_RESOURCE_BARRIER b[3] = {}; for (int k = 0; k < 3; k++) { b[k].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b[k].Transition = { rs[k], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE }; } cl->ResourceBarrier(3, b); }
        dd = ffxDispatchDescUpscale{}; dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE; dd.commandList = cl.Get();
        dd.color.resource = tCol.Get(); dd.depth.resource = tDep.Get(); dd.motionVectors.resource = tMv.Get(); dd.output.resource = tOut.Get();
        dd.motionVectorScale = { 1, 1 }; dd.renderSize = { (uint32_t)W, (uint32_t)H }; dd.upscaleSize = { (uint32_t)W, (uint32_t)H }; dd.preExposure = 1; dd.frameTimeDelta = float(1000.0 / vfps); dd.reset = (i == 0);
        dd.jitterOffset = { jx, jy }; dd.cameraNear = nearZ; dd.cameraFar = 100000.f; dd.cameraFovAngleVertical = 1.0471976f;
        Tok tk; tk.v = (uint32_t)i;
        if (isRt) { if (i == 0) consts(0, t, jx, jy); const double tn = toff + (i + 1) / vfps; consts(i + 1, tn, Halton((i + 1) % 8 + 1, 2) - 0.5f, Halton((i + 1) % 8 + 1, 3) - 0.5f); }   // pipelined: next frame already set
        else consts((uint32_t)i, t, jx, jy);
        if (mode == "lat") { cb.rc = dispatch(&ctx, &dd.header); } else slEvaluateFeature(sl::kFeatureDLSS, tk, nullptr, 0, cl.Get());
        if (cb.rc) { printf("{\"dispatch_error\": %u, \"frame\": %d}\n", cb.rc, i); return 1; }
        CK(cl->Close()); ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1); flush();
        if (!started && i == 1) { capCmd(17, 4); capCmd(1, isPt ? 2 : 0); started = true; printf("{\"burst_start\": %d}\n", i); }
        if (isPt) { const auto el = std::chrono::steady_clock::now() - ft0; if (el < std::chrono::milliseconds(40)) std::this_thread::sleep_for(std::chrono::milliseconds(40) - el); }
        if (isTp && std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count() > T) break;
    }
    capCmd(2, 0);
    // keep dispatching (static) until all writes are done so the readback markers advance
    for (int k = 0; k < 20000 && capCmd(5, 0); k++) {
        alc->Reset(); cl->Reset(alc.Get(), nullptr); dd.commandList = cl.Get(); dd.reset = false; dispatch(&ctx, &dd.header);
        cl->Close(); ID3D12CommandList* l1[] = { cl.Get() }; q->ExecuteCommandLists(1, l1); flush(); Sleep(5);
    }
    char b[512] = {}; capDir(b, sizeof b);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    printf("{\"mode\": \"%s\", \"frames\": %d, \"wall_s\": %.1f, \"burst_dir\": \"", mode.c_str(), i, wall); for (char* c = b; *c; c++) { if (*c == '\\') putchar('\\'); putchar(*c); } printf("\"}\n");
    destroy(&ctx, nullptr);
    TerminateProcess(GetCurrentProcess(), 0); return 0;
}
