// per-dispatch profiler for the OpenNR pure DX12 HLSL Klein 1-step diffuser (SM 6.10 LinAlg Matrix path)
// + INT8 W8A8 GEMM microbenchmark using the engine's own linear kernel.
// Built on tests/diffuser_timing_parity.cpp (same device/queue setup, same stage chunking, same 960x540 inputs).
// Usage: diffuser_profile.exe <pkgDir> <label> [runs=10] [warmup=3] [csvPrefix=diffuser_profile\prof]
#include "diffuser_engine_profile.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <dxgi1_4.h>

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

int main(int argc, char** argv) {
    std::string pkgDir = argc > 1 ? argv[1] : (getenv("OPENNR_DIFF_PKG") ? getenv("OPENNR_DIFF_PKG") : "");
    std::string label = argc > 2 ? argv[2] : "pkg";
    int runs = argc > 3 ? atoi(argv[3]) : 10;
    int warmup = argc > 4 ? atoi(argv[4]) : 3;
    std::string csvPfx = argc > 5 ? argv[5] : "diffuser_profile\\prof";
    if (pkgDir.empty()) { printf("usage: diffuser_profile.exe <pkgDir> <label> [runs] [warmup] [csvPrefix]\n"); return 1; }
    printf("pkg %s label %s runs %d warmup %d\n", pkgDir.c_str(), label.c_str(), runs, warmup);

    ComPtr<IDXGIFactory6> fac; CreateDXGIFactory1(IID_PPV_ARGS(&fac));
    ComPtr<IDXGIAdapter1> ad;
    fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
    printf("Adapter: %ls\n", desc.Description);

    ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { printf("D3D12CreateDevice failed\n"); return 2; }
    D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ComPtr<ID3D12CommandQueue> q; dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ComPtr<ID3D12Fence> fence; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr); uint64_t fv = 0;
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    UINT64 tsFreq = 1; q->GetTimestampFrequency(&tsFreq);
    printf("TimestampFrequency %llu Hz\n", (unsigned long long)tsFreq);
    const UINT kQ = 8192;
    ComPtr<ID3D12QueryHeap> qh; D3D12_QUERY_HEAP_DESC qhd{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kQ, 0 }; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh));
    ComPtr<ID3D12Resource> tsBuf; DiffuserEngine::MkBuf(dev.Get(), (uint64_t)kQ * 8u, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, tsBuf);

    DiffuserEngine eng;
    std::string err;
    if (!eng.Load(dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev, pkgDir, true, err)) {
        printf("LOAD FAILED: %s\n", err.c_str()); return 3;
    }
    printf("Loaded (sm610=%d w8a8=%d w4a8=%d fullVae=%d convSm610=%d attnI8=%d arch=%dD+%dS VRAM=%.1f MB)\n",
        (int)eng.useSm610, (int)eng.useW8A8, (int)eng.useW4A8, (int)eng.useFullVaeEnc, eng.psoConvSm610 ? 1 : 0,
        eng.psoAttn128I8 ? 1 : 0, eng.nDouble, eng.nSingle, eng.TotalVramBytes() / 1048576.0);

    const uint32_t W = 960, H = 540;
    if (!eng.SetResolution(2, dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev)) { printf("SetResolution failed\n"); return 4; }
    printf("Resolution %ux%u S_IMG=%u S_TXT=%u S_TOT=%u DIM=%u HEADS=%u\n", eng.W, eng.H, eng.S_IMG, eng.S_TXT, eng.S_TOT, eng.DIM, eng.HEADS);
    for (int i = 0; i < 5; i++) printf("  scratch b[%d] = %.1f MB\n", i, eng.bSzAlloc[i] / 1048576.0);

    const size_t nRgb = 3ull * H * W, nDep = (size_t)H * W;
    std::vector<float> rgb, dep;
    if (!ReadRaw("ref_540p_X.f32", rgb, nRgb) || !ReadRaw("ref_540p_D.f32", dep, nDep)) { printf("ReadRaw input failed\n"); return 5; }
    ComPtr<ID3D12Resource> upRgb, upDep, rbOut;
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upRgb);
    DiffuserEngine::MkBuf(dev.Get(), nDep * 4ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upDep);
    DiffuserEngine::MkBuf(dev.Get(), nRgb * 4ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, rbOut);
    { void* p = nullptr; upRgb->Map(0, nullptr, &p); memcpy(p, rgb.data(), nRgb * 4ull); upRgb->Unmap(0, nullptr);
      upDep->Map(0, nullptr, &p); memcpy(p, dep.data(), nDep * 4ull); upDep->Unmap(0, nullptr); }

    auto bind = [&]() {
        ID3D12DescriptorHeap* hs[] = { eng.heap.Get() };
        cl->SetDescriptorHeaps(1, hs);
        cl->SetComputeRootSignature(eng.rs.Get());
        cl->SetComputeRootDescriptorTable(1, eng.heap->GetGPUDescriptorHandleForHeapStart());
    };
    auto submitWait = [&]() -> bool {
        if (FAILED(cl->Close())) return false;
        ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; q->Signal(fence.Get(), v);
        if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); if (WaitForSingleObject(ev, 60000) != WAIT_OBJECT_0) return false; }
        ca->Reset(); cl->Reset(ca.Get(), nullptr);
        return true;
    };
    auto readTs = [&](UINT count, std::vector<UINT64>& out) {
        out.resize(count); UINT64* ts = nullptr; D3D12_RANGE r{ 0, (SIZE_T)count * 8u };
        tsBuf->Map(0, &r, (void**)&ts); memcpy(out.data(), ts, (size_t)count * 8u);
        D3D12_RANGE w{ 0, 0 }; tsBuf->Unmap(0, &w);
    };
    auto msOf = [&](UINT64 a, UINT64 b) { return (double)(b - a) * 1000.0 / (double)tsFreq; };

    // ---- baseline: identical to the timing harness (stage timestamps, stage chunking) ----
    auto execBase = [&](double st[5], bool save) -> bool {
        uint32_t mImg = eng.aux.at("mod_img"), mTxt = eng.aux.at("mod_txt"), mSng = eng.aux.at("mod_sng");
        auto waitStage = [&](double& stageMs) -> bool {
            cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsBuf.Get(), 0);
            if (FAILED(cl->Close())) return false;
            ID3D12CommandList* ls[] = { cl.Get() }; q->ExecuteCommandLists(1, ls);
            uint64_t v = ++fv; q->Signal(fence.Get(), v);
            if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); if (WaitForSingleObject(ev, 60000) != WAIT_OBJECT_0) return false; }
            std::vector<UINT64> ts; readTs(2, ts); stageMs = msOf(ts[0], ts[1]);
            ca->Reset(); cl->Reset(ca.Get(), nullptr);
            return true;
        };
        auto b0 = [&]() { bind(); cl->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0); };
        b0(); eng.RecordEncoderAndInput(cl.Get(), upRgb.Get(), upDep.Get(), W, H); if (!waitStage(st[0])) return false;
        b0(); for (int i = 0; i < eng.nDouble; i++) eng.RecordDoubleBlock(cl.Get(), i, mImg, mTxt); if (!waitStage(st[1])) return false;
        b0(); for (int i = 0; i < eng.nSingle / 2; i++) eng.RecordSingleBlock(cl.Get(), i, mSng); if (!waitStage(st[2])) return false;
        b0(); for (int i = eng.nSingle / 2; i < eng.nSingle; i++) eng.RecordSingleBlock(cl.Get(), i, mSng); if (!waitStage(st[3])) return false;
        b0(); eng.RecordDecoderAndOutput(cl.Get(), nullptr, false, W, H);
        if (save) {
            eng.TransBuf(cl.Get(), eng.b[4].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cl->CopyBufferRegion(rbOut.Get(), 0, eng.b[4].Get(), eng.OFF_OUT_IO, nRgb * 4ull);
            eng.TransBuf(cl.Get(), eng.b[4].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        if (!waitStage(st[4])) return false;
        return true;
    };

    double st[5];
    for (int i = 0; i < warmup; i++) if (!execBase(st, false)) { printf("warmup failed\n"); return 6; }
    double baseSum[5] = { 0, 0, 0, 0, 0 };
    for (int r = 0; r < runs; r++) {
        if (!execBase(st, r == runs - 1)) { printf("baseline run failed\n"); return 7; }
        for (int k = 0; k < 5; k++) baseSum[k] += st[k];
        printf("BASE run %d: Enc=%.2f D=%.2f S1=%.2f S2=%.2f Dec=%.2f TOTAL=%.2f ms\n", r, st[0], st[1], st[2], st[3], st[4], st[0] + st[1] + st[2] + st[3] + st[4]);
    }
    for (int k = 0; k < 5; k++) baseSum[k] /= runs;
    double baseTot = baseSum[0] + baseSum[1] + baseSum[2] + baseSum[3] + baseSum[4];
    printf("BASE_AVG %s (%ux%u, %d runs): Enc=%.2f | DiT_D=%.2f | DiT_S1=%.2f | DiT_S2=%.2f | DiT=%.2f | Dec=%.2f | TOTAL=%.2f ms\n",
        label.c_str(), W, H, runs, baseSum[0], baseSum[1], baseSum[2], baseSum[3], baseSum[1] + baseSum[2] + baseSum[3], baseSum[4], baseTot);
    { std::vector<float> out(nRgb); void* p = nullptr; D3D12_RANGE r{ 0, nRgb * 4ull };
      rbOut->Map(0, &r, &p); memcpy(out.data(), p, nRgb * 4ull); D3D12_RANGE w{ 0, 0 }; rbOut->Unmap(0, &w);
      WriteRaw(csvPfx + "_" + label + "_base_rgb.f32", out); }

    // ---- profiled: per-dispatch timestamps, same chunking ----
    struct Row { DiffProfRec rec; std::vector<double> ms; double gapBefore = 0; };
    std::vector<Row> rows;
    std::vector<double> profStage[5];
    FILE* csv = nullptr; fopen_s(&csv, (csvPfx + "_" + label + "_dispatches.csv").c_str(), "w");
    if (csv) fprintf(csv, "run,idx,stage,block,kernel,name,a,b,c,d,e,f,g,gx,gy,gz,ms,gap_before_ms\n");

    auto execProf = [&](int runIdx, bool save) -> bool {
        uint32_t mImg = eng.aux.at("mod_img"), mTxt = eng.aux.at("mod_txt"), mSng = eng.aux.at("mod_sng");
        size_t rowCursor = 0;
        auto chunk = [&](int stageIdx, auto&& record, bool saveOut) -> bool {
            g_diffProf.recs.clear(); g_diffProf.marks.clear(); g_diffProf.next = 0; g_diffProf.cap = kQ; g_diffProf.heap = qh.Get();
            g_diffProf.on = true;
            bind();
            DiffProfMark(cl.Get(), "begin");
            record();
            if (saveOut) {
                eng.TransBuf(cl.Get(), eng.b[4].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cl->CopyBufferRegion(rbOut.Get(), 0, eng.b[4].Get(), eng.OFF_OUT_IO, nRgb * 4ull);
                eng.TransBuf(cl.Get(), eng.b[4].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            DiffProfMark(cl.Get(), "end");
            g_diffProf.on = false;
            UINT nq = g_diffProf.next;
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nq, tsBuf.Get(), 0);
            if (!submitWait()) return false;
            std::vector<UINT64> ts; readTs(nq, ts);
            // marks: begin is first, end is last
            UINT64 tBegin = ts[g_diffProf.marks.front().second], tEnd = ts[g_diffProf.marks.back().second];
            profStage[stageIdx].push_back(msOf(tBegin, tEnd));
            UINT64 prevEnd = tBegin;
            for (size_t i = 0; i < g_diffProf.recs.size(); i++) {
                const auto& rc = g_diffProf.recs[i];
                double ms = msOf(ts[rc.q0], ts[rc.q0 + 1]);
                double gap = msOf(prevEnd, ts[rc.q0]);
                prevEnd = ts[rc.q0 + 1];
                if (runIdx <= 0 && rows.size() == rowCursor) { Row row; row.rec = rc; rows.push_back(row); }
                if (rowCursor >= rows.size()) { printf("dispatch sequence changed\n"); return false; }
                if (runIdx >= 0) { rows[rowCursor].ms.push_back(ms); rows[rowCursor].gapBefore += gap; }
                if (csv && runIdx >= 0) fprintf(csv, "%d,%zu,%s,%s,%s,%s,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.5f,%.5f\n", runIdx, rowCursor,
                    rc.stage.c_str(), rc.block.c_str(), rc.kernel.c_str(), rc.name.c_str(), rc.a, rc.b, rc.c, rc.d, rc.e, rc.f, rc.g,
                    rc.gx, rc.gy, rc.gz, ms, gap);
                rowCursor++;
            }
            return true;
        };
        if (!chunk(0, [&]() { eng.RecordEncoderAndInput(cl.Get(), upRgb.Get(), upDep.Get(), W, H); }, false)) return false;
        if (!chunk(1, [&]() { for (int i = 0; i < eng.nDouble; i++) eng.RecordDoubleBlock(cl.Get(), i, mImg, mTxt); }, false)) return false;
        if (!chunk(2, [&]() { for (int i = 0; i < eng.nSingle / 2; i++) eng.RecordSingleBlock(cl.Get(), i, mSng); }, false)) return false;
        if (!chunk(3, [&]() { for (int i = eng.nSingle / 2; i < eng.nSingle; i++) eng.RecordSingleBlock(cl.Get(), i, mSng); }, false)) return false;
        if (!chunk(4, [&]() { eng.RecordDecoderAndOutput(cl.Get(), nullptr, false, W, H); }, save)) return false;
        return rowCursor == rows.size();
    };
    if (!execProf(-1, false)) { printf("profile warmup failed\n"); return 8; }
    rows.clear(); for (int k = 0; k < 5; k++) profStage[k].clear();
    for (int r = 0; r < runs; r++) if (!execProf(r, r == runs - 1)) { printf("profile run %d failed\n", r); return 9; }
    if (csv) fclose(csv);
    { std::vector<float> out(nRgb); void* p = nullptr; D3D12_RANGE r{ 0, nRgb * 4ull };
      rbOut->Map(0, &r, &p); memcpy(out.data(), p, nRgb * 4ull); D3D12_RANGE w{ 0, 0 }; rbOut->Unmap(0, &w);
      WriteRaw(csvPfx + "_" + label + "_prof_rgb.f32", out); }

    auto avg = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / v.size(); };
    double pSum = 0; for (int k = 0; k < 5; k++) pSum += avg(profStage[k]);
    printf("PROF_AVG %s: Enc=%.2f | DiT_D=%.2f | DiT_S1=%.2f | DiT_S2=%.2f | Dec=%.2f | TOTAL=%.2f ms (baseline total %.2f ms), dispatches=%zu\n",
        label.c_str(), avg(profStage[0]), avg(profStage[1]), avg(profStage[2]), avg(profStage[3]), avg(profStage[4]), pSum, baseTot, rows.size());

    FILE* agg = nullptr; fopen_s(&agg, (csvPfx + "_" + label + "_avg.csv").c_str(), "w");
    if (agg) fprintf(agg, "idx,stage,block,kernel,name,a,b,c,d,e,f,g,gx,gy,gz,avg_ms,min_ms,gap_before_avg_ms\n");
    double dispSum = 0;
    for (size_t i = 0; i < rows.size(); i++) {
        const auto& rc = rows[i].rec;
        double a = avg(rows[i].ms), mn = rows[i].ms.empty() ? 0 : *std::min_element(rows[i].ms.begin(), rows[i].ms.end());
        dispSum += a;
        if (agg) fprintf(agg, "%zu,%s,%s,%s,%s,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.5f,%.5f,%.5f\n", i,
            rc.stage.c_str(), rc.block.c_str(), rc.kernel.c_str(), rc.name.c_str(), rc.a, rc.b, rc.c, rc.d, rc.e, rc.f, rc.g,
            rc.gx, rc.gy, rc.gz, a, mn, rows[i].gapBefore / runs);
    }
    if (agg) fclose(agg);
    printf("PROF_DISPATCH_SUM %.2f ms (sum of per-dispatch spans)\n", dispSum);

    // ---- microbenchmark: square INT8 GEMMs with the engine's own W8A8 linear kernel (SM 6.10 LinAlg Matrix) ----
    if (!eng.useW8A8 || eng.useW4A8) { printf("MICRO skipped (w8a8=%d w4a8=%d)\n", (int)eng.useW8A8, (int)eng.useW4A8); printf("PROFILE_OK\n"); return 0; }
    if (!eng.SetResolution(0, dev.Get(), q.Get(), ca.Get(), cl.Get(), fence.Get(), fv, ev)) { printf("SetResolution 1080p failed\n"); return 10; }
    for (int i = 0; i < 5; i++) printf("  1080p scratch b[%d] = %.1f MB\n", i, eng.bSzAlloc[i] / 1048576.0);
    // reference layer with the largest K*N product to borrow weight storage from
    std::string refName; uint64_t refBytes = 0;
    for (const auto& kv : eng.lin) { uint64_t by = (uint64_t)kv.second.N * kv.second.K; if (by > refBytes) { refBytes = by; refName = kv.first; } }
    const DiffuserLin ref = eng.lin.at(refName);
    printf("MICRO weight source %s buf=%u wOff=%u sOff=%u N=%u K=%u (%.1f MB)\n", refName.c_str(), ref.buf, ref.wOff, ref.sOff, ref.N, ref.K, refBytes / 1048576.0);

    FILE* mc = nullptr; fopen_s(&mc, (csvPfx + "_" + label + "_micro.csv").c_str(), "w");
    if (mc) fprintf(mc, "M,N,K,repeats,gemm_avg_ms,gemm_min_ms,gemm_tops_avg,gemm_tops_min,quant_avg_ms\n");
    const uint32_t sizes[] = { 1024, 2048, 3072, 4096, 8192 };
    for (uint32_t S : sizes) {
        uint64_t wBytes = (uint64_t)S * S;
        uint64_t aBytes = (uint64_t)S * S;            // INT8 A
        uint64_t fBytes = (uint64_t)S * S * 2ull;     // FP16 source / output
        if (wBytes > refBytes) { printf("MICRO %u skipped: weights need %.1f MB > %.1f MB\n", S, wBytes / 1048576.0, refBytes / 1048576.0); continue; }
        if (eng.OFF_AQ + aBytes > eng.bSzAlloc[0] || fBytes > eng.bSzAlloc[1] || fBytes > eng.bSzAlloc[2] || eng.OFF_ASCALE + 4ull * S > eng.bSzAlloc[3]) {
            printf("MICRO %u skipped: scratch too small\n", S); continue;
        }
        DiffuserLin L = ref; L.N = S; L.K = S;
        std::string nm = "micro_" + std::to_string(S);
        eng.lin[nm] = L;
        const int reps = 20;
        std::vector<double> gms, qms;
        for (int pass = 0; pass < 2; pass++) { // pass 0 warmup (not recorded), pass 1 measured
            g_diffProf.recs.clear(); g_diffProf.marks.clear(); g_diffProf.next = 0; g_diffProf.cap = kQ; g_diffProf.heap = qh.Get();
            g_diffProf.stage = "micro"; g_diffProf.block = nm;
            bind();
            g_diffProf.on = true;
            // quantize FP16 B1[0] -> INT8 B0[OFF_AQ] once
            eng.RunLinear(cl.Get(), nm, S, 1, 0, 2, 0, 0, 0, false, 0, 0);
            for (int r = 0; r < reps; r++) eng.RunLinear(cl.Get(), nm, S, 1, 0, 2, 0, 0, 0, true, eng.OFF_AQ, eng.OFF_ASCALE);
            g_diffProf.on = false;
            UINT nq = g_diffProf.next;
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nq, tsBuf.Get(), 0);
            if (!submitWait()) { printf("MICRO submit failed\n"); return 11; }
            if (pass == 0) continue;
            std::vector<UINT64> ts; readTs(nq, ts);
            bool first = true;
            for (const auto& rc : g_diffProf.recs) {
                double ms = msOf(ts[rc.q0], ts[rc.q0 + 1]);
                if (rc.kernel == "quant_a") qms.push_back(ms);
                else if (rc.kernel.find("linear") == 0) { if (first) { first = false; continue; } gms.push_back(ms); }
            }
        }
        double ga = avg(gms), gmin = gms.empty() ? 0 : *std::min_element(gms.begin(), gms.end());
        double ops = 2.0 * S * S * S;
        printf("MICRO %ux%ux%u: GEMM avg %.4f ms (min %.4f) -> %.2f TOPS avg, %.2f TOPS min; quant_a avg %.4f ms (n=%zu)\n",
            S, S, S, ga, gmin, ops / (ga * 1e-3) / 1e12, ops / (gmin * 1e-3) / 1e12, avg(qms), gms.size());
        if (mc) fprintf(mc, "%u,%u,%u,%zu,%.5f,%.5f,%.3f,%.3f,%.5f\n", S, S, S, gms.size(), ga, gmin, ops / (ga * 1e-3) / 1e12, ops / (gmin * 1e-3) / 1e12, avg(qms));
    }
    // realistic DiT shapes: M = token counts at 540p, N/K of the layer types
    struct Shape { const char* layer; uint32_t M; };
    const Shape shapes[] = { { "d0.qkv_img", 4080 }, { "d0.out_img", 4080 }, { "d0.ff_in", 4080 }, { "d0.ff_out", 4080 },
                             { "s0.qkv_mlp", 1792 }, { "s0.qkv_mlp", 4592 }, { "s0.to_out", 4592 }, { "d0.qkv_txt", 512 } };
    for (const auto& sh : shapes) {
        if (!eng.lin.count(sh.layer)) continue;
        DiffuserLin L = eng.lin.at(sh.layer);
        std::string nm = sh.layer;
        const int reps = 20;
        std::vector<double> gms;
        for (int pass = 0; pass < 2; pass++) {
            g_diffProf.recs.clear(); g_diffProf.marks.clear(); g_diffProf.next = 0; g_diffProf.cap = kQ; g_diffProf.heap = qh.Get();
            bind();
            g_diffProf.on = true;
            for (int r = 0; r < reps; r++) eng.RunLinear(cl.Get(), nm, sh.M, 1, 0, 2, 0, 0, 0, false, 0, 0);
            g_diffProf.on = false;
            UINT nq = g_diffProf.next;
            cl->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nq, tsBuf.Get(), 0);
            if (!submitWait()) { printf("MICRO submit failed\n"); return 12; }
            if (pass == 0) continue;
            std::vector<UINT64> ts; readTs(nq, ts);
            for (const auto& rc : g_diffProf.recs) if (rc.kernel.find("linear") == 0) gms.push_back(msOf(ts[rc.q0], ts[rc.q0 + 1]));
        }
        double ga = avg(gms), ops = 2.0 * sh.M * L.N * L.K;
        printf("MICRO_SHAPE %s M=%u N=%u K=%u: GEMM(+quant) avg %.4f ms -> %.2f TOPS\n", sh.layer, sh.M, L.N, L.K, ga, ops / (ga * 1e-3) / 1e12);
        if (mc) fprintf(mc, "%u,%u,%u,%zu,%.5f,%.5f,%.3f,%.3f,0\n", sh.M, L.N, L.K, gms.size(), ga, ga, ops / (ga * 1e-3) / 1e12, ops / (ga * 1e-3) / 1e12);
    }
    if (mc) fclose(mc);
    printf("PROFILE_OK\n");
    return 0;
}
