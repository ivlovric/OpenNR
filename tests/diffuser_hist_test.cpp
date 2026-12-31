// Klein history-input temporal diffuser regression test harness (GPU)
// Subcommands:
//   seq         <pkgDir> <resMode> <srcW> <srcH> <nFrames> <inDir> <outDir> [delta=0]
//   reset_check <pkgDir>
//   game_path   <pkgDir>
//   loader_check <histDescPath> <badHistDescPath> <oldDescPath>
//   bench       <pkgDir> <resMode>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <charconv>
#include <tuple>
#include "linalg_inproc.h"
#include <cmath>
#include <cstring>
#include <chrono>
#include <numeric>

extern "C" {
    __declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
    __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using Microsoft::WRL::ComPtr;

static bool ReadRaw(const std::string& p, std::vector<float>& out, size_t count) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
    out.resize(count); bool ok = fread(out.data(), 4, count, f) == count; fclose(f); return ok;
}
static bool WriteRaw(const std::string& p, const std::vector<float>& data) {
    FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "wb") || !f) return false;
    bool ok = fwrite(data.data(), 4, data.size(), f) == data.size(); fclose(f); return ok;
}

struct GpuCtx {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> ca;
    ComPtr<ID3D12GraphicsCommandList> cl;
    ComPtr<ID3D12QueryHeap> qh;
    ComPtr<ID3D12Resource> ts;
    uint64_t tsFreq = 1;
    HANDLE ev = nullptr;
    uint64_t fv = 0;

    bool Init() {
        ComPtr<IDXGIFactory6> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
        ComPtr<IDXGIAdapter1> ad; fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
        if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return false;
        D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
        dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
        q->GetTimestampFrequency(&tsFreq);
        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
        dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
        D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 };
        dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
        DiffuserEngine::MkBuf(dev.Get(), 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, ts);
        return true;
    }
    void Wait() {
        cl->Close(); ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; q->Signal(fence.Get(), v);
        if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 30000); }
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
    }
    void Upload(ID3D12Resource* dst, const std::vector<float>& src) {
        size_t bytes = src.size() * 4;
        ComPtr<ID3D12Resource> up;
        DiffuserEngine::MkBuf(dev.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up);
        void* p = nullptr; up->Map(0, nullptr, &p); memcpy(p, src.data(), bytes); up->Unmap(0, nullptr);
        D3D12_RESOURCE_BARRIER b0{}; b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = { dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST };
        cl->ResourceBarrier(1, &b0);
        cl->CopyBufferRegion(dst, 0, up.Get(), 0, bytes);
        b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b0.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        cl->ResourceBarrier(1, &b0);
        Wait();
    }
    void Readback(ID3D12Resource* src, std::vector<float>& dst, size_t count) {
        size_t bytes = count * 4;
        ComPtr<ID3D12Resource> rb;
        DiffuserEngine::MkBuf(dev.Get(), bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rb);
        D3D12_RESOURCE_BARRIER b0{}; b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE };
        cl->ResourceBarrier(1, &b0);
        cl->CopyBufferRegion(rb.Get(), 0, src, 0, bytes);
        b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; b0.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        cl->ResourceBarrier(1, &b0);
        Wait();
        dst.resize(count);
        void* p = nullptr; rb->Map(0, nullptr, &p); memcpy(dst.data(), p, bytes); rb->Unmap(0, nullptr);
    }
};

static std::vector<float> MakePatternRgb(uint32_t W, uint32_t H, float shift) {
    std::vector<float> x(3ull * W * H);
    for (uint32_t y = 0; y < H; y++) for (uint32_t i = 0; i < W; i++) {
        float u = (float)i / (float)W + shift, v = (float)y / (float)H;
        x[0ull * W * H + y * W + i] = 0.25f + 0.5f * (0.5f + 0.5f * sinf(u * 12.0f + v * 4.0f));
        x[1ull * W * H + y * W + i] = 0.25f + 0.5f * (0.5f + 0.5f * cosf(u * 8.0f - v * 10.0f));
        x[2ull * W * H + y * W + i] = 0.25f + 0.5f * (0.5f + 0.5f * sinf((u + v) * 9.0f));
    }
    return x;
}

static float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); i++) mx = std::max(mx, fabsf(a[i] - b[i]));
    return mx;
}

static std::wstring ToWide(const std::string& s) {
    return std::wstring(s.begin(), s.end());
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: diffuser_hist_test <seq|reset_check|game_path|loader_check|bench> ...\n"); return 1; }
    std::string cmd = argv[1];
    GpuCtx G;
    if (!G.Init()) { printf("FAIL: D3D12 init\n"); return 1; }

    if (cmd == "loader_check") {
        if (argc < 5) return 1;
        std::string logOut; int voxC = 9; std::vector<std::string> ins; std::string outName; bool sm610 = false;
        bool okHist = inproc_linalg::Load(G.dev.Get(), ToWide(argv[2]), 1920, 1080, voxC, ins, outName, sm610, logOut);
        printf("LOADER hist_valid=%d (%s)\n", (int)okHist, logOut.c_str());
        logOut.clear();
        bool okBad = inproc_linalg::Load(G.dev.Get(), ToWide(argv[3]), 1920, 1080, voxC, ins, outName, sm610, logOut);
        printf("LOADER hist_without_use_hist=%d (%s)\n", (int)okBad, logOut.c_str());
        logOut.clear();
        bool okOld = inproc_linalg::Load(G.dev.Get(), ToWide(argv[4]), 1920, 1080, voxC, ins, outName, sm610, logOut);
        printf("LOADER old_diffuser=%d (%s)\n", (int)okOld, logOut.c_str());
        if (okHist && !okBad && okOld) { printf("LOADER_CHECK PASS\n"); return 0; }
        printf("LOADER_CHECK FAIL\n"); return 1;
    }

    if (argc < 3) return 1;
    std::string pkgDir = argv[2];
    if (!pkgDir.empty() && pkgDir.back() != '\\' && pkgDir.back() != '/') pkgDir += "\\";

    DiffuserEngine E; std::string err;
    const bool wantSm610 = getenv("OPENNR_TEST_CS62") == nullptr;
    if (!E.Load(G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, pkgDir, wantSm610, err)) {
        printf("FAIL: Load %s: %s\n", pkgDir.c_str(), err.c_str()); return 1;
    }
    printf("LOADED %s sm610=%d w8a8=%d useHist=%d\n", pkgDir.c_str(), (int)E.useSm610, (int)E.useW8A8, (int)E.useHist);
    printf("PSOLOG %s\n", E.psoLog.c_str());
    printf("SHADERS lin=%s attn_i8=%s conv=%s vendor=%s tileM=%u tileN=%u attnBQ=%u\n", E.selectedLinCso.c_str(), E.selectedAttnI8Cso.c_str(), E.selectedConvCso.c_str(), E.activeVendorName.c_str(), E.linTileM, E.linTileN, E.attnI8BQ);

    if (cmd == "seq") {
        int resMode = atoi(argv[3]);
        uint32_t sW = (uint32_t)atoi(argv[4]), sH = (uint32_t)atoi(argv[5]);
        int nFrames = atoi(argv[6]);
        std::string inDir = argv[7], outDir = argv[8];
        bool asDelta = (argc > 9) ? (atoi(argv[9]) != 0) : false;
        if (!E.SetResolution(resMode, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev)) {
            printf("FAIL: SetResolution(%d)\n", resMode); return 1;
        }
        if (const char* st = getenv("OPENNR_TEST_STYLE")) {
            auto it = std::find(E.styleNames.begin(), E.styleNames.end(), std::string(st));
            if (it == E.styleNames.end() || !E.SetStyle((int)(it - E.styleNames.begin()), G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev)) {
                printf("FAIL: style %s\n", st); return 1;
            }
        }
        ComPtr<ID3D12Resource> rgbBuf, depBuf, mvBuf, hasBuf, outBuf;
        DiffuserEngine::MkBuf(G.dev.Get(), 3ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, rgbBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 1ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, depBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 2ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, mvBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 1ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, hasBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 3ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, outBuf);
        std::vector<float> zeroDep(1ull * sW * sH, 0.5f);
        G.Upload(depBuf.Get(), zeroDep);
        for (int fi = 0; fi < nFrames; fi++) {
            std::vector<float> rgb, mv, has, out;
            if (!ReadRaw(inDir + "\\rgb_" + std::to_string(fi) + ".f32", rgb, 3ull * sW * sH)) {
                printf("FAIL: missing rgb_%d.f32\n", fi); return 1;
            }
            G.Upload(rgbBuf.Get(), rgb);
            bool hasMvFile = ReadRaw(inDir + "\\mv_" + std::to_string(fi) + ".f32", mv, 2ull * sW * sH) &&
                             ReadRaw(inDir + "\\has_" + std::to_string(fi) + ".f32", has, 1ull * sW * sH);
            if (hasMvFile) { G.Upload(mvBuf.Get(), mv); G.Upload(hasBuf.Get(), has); }
            double gpuMs = 0.0;
            bool ok = E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev,
                rgbBuf.Get(), depBuf.Get(), sW, sH, hasMvFile ? mvBuf.Get() : nullptr, hasMvFile ? hasBuf.Get() : nullptr, false);
            if (ok) ok = E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev,
                nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, asDelta, gpuMs, G.qh.Get(), G.ts.Get(), G.tsFreq, sW, sH);
            if (!ok) { printf("FAIL: frame %d RunChunked\n", fi); return 1; }
            G.Readback(outBuf.Get(), out, 3ull * sW * sH);
            WriteRaw(outDir + "\\out_" + std::to_string(fi) + ".f32", out);
            printf("SEQ frame=%d hasMv=%d gpuMs=%.2f\n", fi, (int)hasMvFile, gpuMs);
        }
        printf("SEQ_DONE\n");
        return 0;
    }

    if (cmd == "reset_check") {
        uint32_t sW = 960, sH = 540;
        E.SetResolution(2, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev);
        ComPtr<ID3D12Resource> rgbBuf, depBuf, mvBuf, hasBuf, outBuf;
        DiffuserEngine::MkBuf(G.dev.Get(), 3ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, rgbBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 1ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, depBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 2ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, mvBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 1ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, hasBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 3ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, outBuf);
        auto rgb0 = MakePatternRgb(sW, sH, 0.0f);
        auto rgb1 = MakePatternRgb(sW, sH, 0.02f);
        std::vector<float> dep(1ull * sW * sH, 0.5f);
        std::vector<float> mv(2ull * sW * sH, 0.0f);
        for (size_t i = 0; i < (size_t)sW * sH; i++) mv[i] = -0.02f; // dx_uv
        std::vector<float> hasAll(1ull * sW * sH, 1.0f);
        std::vector<float> hasCut(1ull * sW * sH, 0.0f);
        for (size_t i = 0; i < (size_t)(sW * sH) / 50; i++) hasCut[i] = 1.0f; // 2% < 5% threshold
        G.Upload(depBuf.Get(), dep); G.Upload(mvBuf.Get(), mv);

        auto runOne = [&](const std::vector<float>& rgb, ID3D12Resource* mvp, ID3D12Resource* hasp, bool rst) {
            G.Upload(rgbBuf.Get(), rgb);
            double ms = 0.0;
            E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, rgbBuf.Get(), depBuf.Get(), sW, sH, mvp, hasp, rst);
            E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, false, ms, G.qh.Get(), G.ts.Get(), G.tsFreq, sW, sH);
            std::vector<float> out; G.Readback(outBuf.Get(), out, 3ull * sW * sH);
            return out;
        };

        auto y0_init = runOne(rgb0, nullptr, nullptr, false);
        G.Upload(hasBuf.Get(), hasAll);
        auto y1_hist = runOne(rgb1, mvBuf.Get(), hasBuf.Get(), false);
        auto y1_nohist = runOne(rgb1, nullptr, nullptr, true);
        float diffHistEffect = MaxAbsDiff(y1_hist, y1_nohist);

        // Resolution switch reset: 540p -> 480p -> 540p
        E.SetResolution(4, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev);
        bool clearedAfterRes = !E.hasPrevLat;
        E.SetResolution(2, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev);
        auto y0_after_res = runOne(rgb0, mvBuf.Get(), hasBuf.Get(), false); // even with has=1, hasPrevLat is false!
        float diffAfterRes = MaxAbsDiff(y0_init, y0_after_res);

        // Camera cut (<5% valid): hasPrevLat is now true from y0_after_res, feed 2% valid
        G.Upload(hasBuf.Get(), hasCut);
        auto y0_camcut = runOne(rgb0, mvBuf.Get(), hasBuf.Get(), false);
        float diffCamCut = MaxAbsDiff(y0_init, y0_camcut);

        // Explicit ResetHistory()
        E.ResetHistory();
        G.Upload(hasBuf.Get(), hasAll);
        auto y0_explicit_rst = runOne(rgb0, mvBuf.Get(), hasBuf.Get(), false);
        float diffExplicitRst = MaxAbsDiff(y0_init, y0_explicit_rst);

        printf("RESET_CHECK hist_effect=%.6f clearedAfterRes=%d diffAfterRes=%.8f diffCamCut=%.8f diffExplicitRst=%.8f\n",
            diffHistEffect, (int)clearedAfterRes, diffAfterRes, diffCamCut, diffExplicitRst);
        bool pass = (diffHistEffect > 1e-4f) && clearedAfterRes && (diffAfterRes == 0.0f) && (diffCamCut == 0.0f) && (diffExplicitRst == 0.0f);
        printf("RESET_CHECK %s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }

    if (cmd == "game_path") {
        struct Case { uint32_t sW, sH; int mode; const char* tag; };
        Case cases[] = {
            { 854, 480, 2, "854x480_m2(540p)" },
            { 1366, 768, 1, "1366x768_m1(720p)" },
            { 960, 540, 2, "960x540_m2(540p)" },
            { 854, 480, 4, "854x480_m4(480p)" },
        };
        bool allOk = true;
        for (auto& cs : cases) {
            if (!E.SetResolution(cs.mode, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev)) {
                printf("FAIL SetResolution %s\n", cs.tag); return 1;
            }
            ComPtr<ID3D12Resource> rgbBuf, depBuf, mvBuf, hasBuf, outBuf;
            DiffuserEngine::MkBuf(G.dev.Get(), 3ull * cs.sW * cs.sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, rgbBuf);
            DiffuserEngine::MkBuf(G.dev.Get(), 1ull * cs.sW * cs.sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, depBuf);
            DiffuserEngine::MkBuf(G.dev.Get(), 2ull * cs.sW * cs.sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, mvBuf);
            DiffuserEngine::MkBuf(G.dev.Get(), 1ull * cs.sW * cs.sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, hasBuf);
            DiffuserEngine::MkBuf(G.dev.Get(), 3ull * cs.sW * cs.sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, outBuf);
            auto rgb = MakePatternRgb(cs.sW, cs.sH, 0.0f);
            std::vector<float> dep(1ull * cs.sW * cs.sH, 0.5f), mv(2ull * cs.sW * cs.sH, 0.0f), has(1ull * cs.sW * cs.sH, 1.0f);
            G.Upload(rgbBuf.Get(), rgb); G.Upload(depBuf.Get(), dep); G.Upload(mvBuf.Get(), mv); G.Upload(hasBuf.Get(), has);

            // Warmup frame 0 so frame 1 exercises history warp too!
            double ms0 = 0.0, msF = 0.0, msD = 0.0;
            E.ResetHistory();
            E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, rgbBuf.Get(), depBuf.Get(), cs.sW, cs.sH, nullptr, nullptr, true);
            E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, false, ms0, G.qh.Get(), G.ts.Get(), G.tsFreq, cs.sW, cs.sH);
            // Full RGB (with history)
            E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, rgbBuf.Get(), depBuf.Get(), cs.sW, cs.sH, mvBuf.Get(), hasBuf.Get(), false);
            E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, false, msF, G.qh.Get(), G.ts.Get(), G.tsFreq, cs.sW, cs.sH);
            std::vector<float> outF; G.Readback(outBuf.Get(), outF, 3ull * cs.sW * cs.sH);
            // Reset & repeat warmup so prevLat is identical for Delta check!
            E.ResetHistory();
            E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, rgbBuf.Get(), depBuf.Get(), cs.sW, cs.sH, nullptr, nullptr, true);
            E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, false, ms0, G.qh.Get(), G.ts.Get(), G.tsFreq, cs.sW, cs.sH);
            // Delta (with identical history)
            E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, rgbBuf.Get(), depBuf.Get(), cs.sW, cs.sH, mvBuf.Get(), hasBuf.Get(), false);
            E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev, nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, true, msD, G.qh.Get(), G.ts.Get(), G.tsFreq, cs.sW, cs.sH);
            std::vector<float> outD; G.Readback(outBuf.Get(), outD, 3ull * cs.sW * cs.sH);

            float maxDiff = 0.0f; bool badVal = false;
            for (size_t i = 0; i < outF.size(); i++) {
                if (!std::isfinite(outF[i]) || !std::isfinite(outD[i])) badVal = true;
                maxDiff = std::max(maxDiff, fabsf((rgb[i] + outD[i]) - outF[i]));
            }
            // Bottom-row green-bar sanity check: compare last row mean to row H-4 mean
            float botG = 0, refG = 0;
            for (uint32_t x = 0; x < cs.sW; x++) {
                botG += outF[1ull * cs.sW * cs.sH + (cs.sH - 1) * cs.sW + x];
                refG += outF[1ull * cs.sW * cs.sH + (cs.sH - 4) * cs.sW + x];
            }
            float botDiff = fabsf(botG - refG) / (float)cs.sW;
            bool ok = !badVal && (maxDiff < 1e-4f) && (botDiff < 0.15f);
            allOk &= ok;
            printf("GAME_PATH %s: max|X+d-F|=%.7f botRowDiff=%.4f bad=%d gpuMs=%.1f -> %s\n",
                cs.tag, maxDiff, botDiff, (int)badVal, msF, ok ? "PASS" : "FAIL");
        }
        printf("GAME_PATH_ALL %s\n", allOk ? "PASS" : "FAIL");
        return allOk ? 0 : 1;
    }

    if (cmd == "bench") {
        int resMode = atoi(argv[3]);
        E.SetResolution(resMode, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev);
        uint32_t sW = E.contentW, sH = E.H;
        ComPtr<ID3D12Resource> rgbBuf, depBuf, mvBuf, hasBuf, outBuf;
        DiffuserEngine::MkBuf(G.dev.Get(), 3ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, rgbBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 1ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, depBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 2ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, mvBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 1ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, hasBuf);
        DiffuserEngine::MkBuf(G.dev.Get(), 3ull * sW * sH * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, outBuf);
        G.Upload(rgbBuf.Get(), MakePatternRgb(sW, sH, 0.0f));
        G.Upload(depBuf.Get(), std::vector<float>(1ull * sW * sH, 0.5f));
        G.Upload(mvBuf.Get(), std::vector<float>(2ull * sW * sH, 0.0f));
        G.Upload(hasBuf.Get(), std::vector<float>(1ull * sW * sH, 1.0f));
        std::vector<double> times;
        for (int i = 0; i < 4; i++) {
            double ms = 0.0;
            E.SnapshotInputs(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev,
                rgbBuf.Get(), depBuf.Get(), sW, sH, E.useHist ? mvBuf.Get() : nullptr, E.useHist ? hasBuf.Get() : nullptr, false);
            E.RunChunked(G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev,
                nullptr, nullptr, outBuf.Get(), nullptr, 0, nullptr, 0, false, ms, G.qh.Get(), G.ts.Get(), G.tsFreq, sW, sH);
            if (i > 0) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        printf("BENCH %s mode=%d (%ux%u) useHist=%d runs=[%.2f, %.2f, %.2f] median=%.2f ms\n",
            pkgDir.c_str(), resMode, sW, sH, (int)E.useHist, times[0], times[1], times[2], times[1]);
        return 0;
    }

    // [taef-skip] skip_unit <pkgDir> <resMode> <inDir> <outDir>: run only SaveTaefSkip + ApplyTaefSkip on FP16 inputs.
    if (cmd == "skip_unit") {
        int resMode = atoi(argv[3]);
        std::string inDir = argv[4], outDir = argv[5];
        if (E.taefSkips.empty()) { printf("FAIL: package has no taef_skip\n"); return 1; }
        if (!E.SetResolution(resMode, G.dev.Get(), G.q.Get(), G.ca.Get(), G.cl.Get(), G.fence.Get(), G.fv, G.ev)) { printf("FAIL: SetResolution\n"); return 1; }
        uint64_t prevEnd = 0;
        for (const auto& sk : E.taefSkips) {
            const uint32_t h = E.Hp / sk.div, w = E.W / sk.div;
            const uint64_t bytes = (uint64_t)sk.ch * h * w * 2ull;
            const bool fits = sk.storeOff >= bytes && sk.storeOff >= (uint64_t)E.OFF_ASCALE + (4ull << 20) && sk.storeOff >= prevEnd && sk.storeOff + bytes <= E.bSzAlloc[3];
            prevEnd = sk.storeOff + bytes;
            printf("SKIP_LAYOUT %s %ux%u off=%llu bytes=%llu b3=%llu -> %s\n", sk.name.c_str(), w, h, (unsigned long long)sk.storeOff, (unsigned long long)bytes, (unsigned long long)E.bSzAlloc[3], fits ? "PASS" : "FAIL");
            if (!fits) return 1;
            std::vector<float> dec, enc, out;
            if (!ReadRaw(inDir + "\\" + sk.name + "_dec.f16", dec, bytes / 4) || !ReadRaw(inDir + "\\" + sk.name + "_enc.f16", enc, bytes / 4)) { printf("FAIL: inputs\n"); return 1; }
            G.Upload(E.b[0].Get(), enc);
            G.Upload(E.b[1].Get(), dec);
            ID3D12DescriptorHeap* hs[] = { E.heap.Get() };
            G.cl->SetDescriptorHeaps(1, hs);
            G.cl->SetComputeRootSignature(E.rs.Get());
            G.cl->SetComputeRootDescriptorTable(1, E.heap->GetGPUDescriptorHandleForHeapStart());
            E.SaveTaefSkip(G.cl.Get(), sk.encIdx, h, w, 0u);
            E.ApplyTaefSkip(G.cl.Get(), sk.decIdx, h, w, 1u);
            G.Wait();
            G.Readback(E.b[1].Get(), out, bytes / 4);
            WriteRaw(outDir + "\\" + sk.name + "_out.f16", out);
        }
        printf("SKIP_UNIT_DONE\n");
        return 0;
    }

    printf("unknown cmd %s\n", cmd.c_str());
    return 1;
}
