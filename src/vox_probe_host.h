// OpenNR voxel probe host side: root signature, PSOs, scratch buffers and command recording for vox_probe.hlsl.
// Shared by the plugin (opennr_provider.cpp) and the validation tool (smoke/voxtest.cpp).
// All buffers stay in D3D12_RESOURCE_STATE_COMMON and are used as root UAVs (implicit promotion, like the pack pass).
#pragma once
#include <d3d12.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "vox_shaders.h"   // g_VP_* (dxc -Fh)

struct VoxProbe {
    static constexpr int kNC = 3, kN3 = 64 * 64 * 64, kNB3 = 16 * 16 * 16, kHistU = 196624, kRays = 8;
    static constexpr float kFovyDeg = 60.0f;   // training recipe (voxfeat_pairs.py), not the game FOV
    struct Consts {
        uint32_t W, H, W4, H4, W8, H8, FrameIdx, RRays;
        float CamPos[3], Th, CamRight[3], Asp, CamUp[3]; uint32_t FiltStep; float CamFwd[3]; uint32_t FiltLast;
        uint32_t ZeroCount, Flags, Slots, ThGameBits;   // [voxmem]
        float RelMax, AngMax, TransMax; uint32_t Misc;   // [voxstab] fit limits; Misc: failStreak 4b | gapExtra 4b | cutRatio*255 | cutDepth*100 | cutRel*100
    };
    static_assert(sizeof(Consts) == 32 * 4, "Consts");   // 32 root constants + 16 root descriptors = 64 DWORDs (the limit)
    enum { P_CLEAR, P_ZERO, P_HIST1, P_SEL1, P_HIST2, P_SEL2, P_WRITE, P_RESOLVE, P_OCC, P_TRACE, P_TEMP0, P_FILTER, P_POSEACC, P_POSESOLVE, P_DBGCLEAR, P_DBGVIEW, P_DBGSPLAT, P_DBGFRUST,
           P_GCLEAR, P_GINSERT, P_GRESOLVE, P_GBUDGET, P_GGRIDCLEAR, P_GGRIDINSERT, P_GTRACE, P_POSTFILTER, P_COUNT };   // [gauss]
    // [gauss] Gaussian offscreen memory (vox_probe.hlsl [gauss] block): table capacity, list-node pool, counter block
    static constexpr uint32_t kGCap = 262144, kGNodeCap = 1048576, kGCnt = kGCap + 2 * kGNodeCap, kGCntU = 128 + kGCap * 8;   // + per-slot 32 B trace records
    enum { GC_LIVE = 0, GC_NODES = 1, GC_THR = 2, GC_OVF = 3, GC_LIVELAST = 4, GC_NEW = 5 };
    static constexpr uint32_t kPoseFloats = 40, kPartFloats = 23;   // [voxstab] 40: + velocity, streak, reasons, counters; 23: + cut statistics
    // [voxmem] per-frame options: persistent memory with estimated pose, debug view (0 none, 1 memory, 2 3rd person)
    struct Opts { bool mem = false, cut = false; float thGame = 0; D3D12_GPU_VIRTUAL_ADDRESS ring = 0; uint32_t curSlot = 0, prevSlot = 0; int dbg = 0;
        // [voxstab] soft continuity (see vox_stab.h). Defaults = the old strict behaviour (any failed fit resets).
        bool nofit = false, rayGate = false; uint32_t gapExtra = 0, failStreak = 1;
        float relMax = 0.05f, angMax = 0.35f, transMax = 0.5f, cutRatio = 0, cutDepth = 0, cutRel = 0;
        // [hdrvox] HDR voxel write: invert the net-domain tonemap (0 ACES fit, 1 Reinhard, 2 none) instead of clip^2.2; E -> log(1+E)
        bool hdr = false; uint32_t tonemap = 1;
        bool hdrRaw = false;   // [hdrvox2] the rgb binding is exposure-normalised linear HDR (not net sRGB)
        // [gauss] OffscreenMemory=Gauss: budget (live disks; slots seen this frame are never dropped), stretch limit (cos min 0.5 = 2x)
        bool gauss = false; uint32_t gBudget = 100000; float gCosMin = 0.5f;
        // [gauss] optional GPU timestamps (bench): tsBase+0 start, +1 before trace (update done), +2 end
        ID3D12QueryHeap* ts = nullptr; uint32_t tsBase = 0; };

    Microsoft::WRL::ComPtr<ID3D12RootSignature> rs;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pso[P_COUNT];
    Microsoft::WRL::ComPtr<ID3D12Resource> pos4, nrm4, accum, vox, vkey, brick, probe, fa, fb, hist, pose, parts, dbg;
    Microsoft::WRL::ComPtr<ID3D12Resource> gacc, gpar, gmisc;   // [gauss] created on first Gauss frame (43 MB)
    Microsoft::WRL::ComPtr<ID3D12Device> dev; int lastMode = -1;
    uint32_t maxW = 0, maxH = 0;
    const char* err = nullptr;

    static uint32_t OutFloats(uint32_t W, uint32_t H) { return (W / 8) * (H / 8) * 9; }   // [R26] buffer [1,9,H/8,W/8]; a 7-ch model reads the first 7 NCHW planes
    static uint32_t OutFloatsC(uint32_t W, uint32_t H, int c) { return (W / 8) * (H / 8) * (uint32_t)c; }

    bool Init(ID3D12Device* d, uint32_t mW, uint32_t mH) {
        maxW = mW; maxH = mH; dev = d;
        D3D12_ROOT_PARAMETER p[17] = {};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants = { 0, 0, 32 };
        for (int i = 0; i < 15; i++) { p[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[1 + i].Descriptor = { (UINT)i, 0 }; }
        p[16].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[16].Descriptor = { 0, 0 };   // [voxmem] t0 plugin hist ring
        D3D12_ROOT_SIGNATURE_DESC rsd{ 17, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        Microsoft::WRL::ComPtr<ID3DBlob> blob, e;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &e))) { err = "vox root sig serialize"; return false; }
        if (FAILED(d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs)))) { err = "vox root sig"; return false; }
        struct BC { const unsigned char* b; size_t n; } bc[P_COUNT] = {
            { g_VP_Clear, sizeof g_VP_Clear }, { g_VP_Zero, sizeof g_VP_Zero }, { g_VP_Hist1, sizeof g_VP_Hist1 }, { g_VP_Select1, sizeof g_VP_Select1 },
            { g_VP_Hist2, sizeof g_VP_Hist2 }, { g_VP_Select2, sizeof g_VP_Select2 }, { g_VP_Write, sizeof g_VP_Write }, { g_VP_Resolve, sizeof g_VP_Resolve },
            { g_VP_Occupancy, sizeof g_VP_Occupancy }, { g_VP_Trace, sizeof g_VP_Trace }, { g_VP_Temporal0, sizeof g_VP_Temporal0 }, { g_VP_Filter, sizeof g_VP_Filter },
            { g_VP_PoseAcc, sizeof g_VP_PoseAcc }, { g_VP_PoseSolve, sizeof g_VP_PoseSolve }, { g_VP_DbgClear, sizeof g_VP_DbgClear },
            { g_VP_DbgView, sizeof g_VP_DbgView }, { g_VP_DbgSplat, sizeof g_VP_DbgSplat }, { g_VP_DbgFrustum, sizeof g_VP_DbgFrustum },
            { g_VP_GClear, sizeof g_VP_GClear }, { g_VP_GInsert, sizeof g_VP_GInsert }, { g_VP_GResolve, sizeof g_VP_GResolve },
            { g_VP_GBudget, sizeof g_VP_GBudget }, { g_VP_GGridClear, sizeof g_VP_GGridClear }, { g_VP_GGridInsert, sizeof g_VP_GGridInsert }, { g_VP_GTrace, sizeof g_VP_GTrace }, { g_VP_PostFilter, sizeof g_VP_PostFilter } };
        for (int i = 0; i < P_COUNT; i++) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bc[i].b, bc[i].n };
            if (FAILED(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso[i])))) { err = "vox PSO"; return false; }
        }
        const uint64_t W4 = mW / 4, H4 = mH / 4, W8 = mW / 8, H8 = mH / 8;
        auto mk = [&](uint64_t bytes, Microsoft::WRL::ComPtr<ID3D12Resource>& o, const wchar_t* nm) {
            D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
            D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
            bool ok = SUCCEEDED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&o)));
            if (ok) o->SetName(nm);
            return ok;
        };
        if (!mk(W4 * H4 * 16, pos4, L"OpenNR vox pos4") || !mk(W4 * H4 * 16, nrm4, L"OpenNR vox nrm4") ||
            !mk((uint64_t)kNC * kN3 * 16, accum, L"OpenNR vox accum") || !mk((uint64_t)kNC * kN3 * 16, vox, L"OpenNR vox L") ||
            !mk((uint64_t)kNC * kN3 * 4, vkey, L"OpenNR vox key") || !mk((uint64_t)kNC * kNB3 * 16, brick, L"OpenNR vox brick") ||
            !mk(W8 * H8 * 48, probe, L"OpenNR vox probe") || !mk(W8 * H8 * 36, fa, L"OpenNR vox fa") || !mk(W8 * H8 * 36, fb, L"OpenNR vox fb") ||
            !mk((uint64_t)kHistU * 4, hist, L"OpenNR vox median hist") || !mk(kPoseFloats * 4, pose, L"OpenNR vox pose") ||
            !mk(((W4 + 7) / 8) * ((H4 + 7) / 8) * kPartFloats * 4, parts, L"OpenNR vox pose partials") || !mk((uint64_t)mW * mH * 12, dbg, L"OpenNR vox debug")   /* sized like the plugin t6 view (3 * W*H f32) */) { err = "vox buffers"; return false; }
        return true;
    }

    static bool MkBuf(ID3D12Device* d, uint64_t bytes, Microsoft::WRL::ComPtr<ID3D12Resource>& o, const wchar_t* nm) {
        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
        bool ok = SUCCEEDED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&o)));
        if (ok) o->SetName(nm);
        return ok;
    }
    // [gauss] lazily allocated (zero-initialised committed buffers): table params/accum 2 x 16 MiB, keys + list nodes + counters 9 MiB
    bool EnsureGauss() {
        if (gmisc) return true;
        if (!dev || !MkBuf(dev.Get(), (uint64_t)kGCap * 64, gacc, L"OpenNR gauss accum") || !MkBuf(dev.Get(), (uint64_t)kGCap * 64, gpar, L"OpenNR gauss params") ||
            !MkBuf(dev.Get(), ((uint64_t)kGCnt + kGCntU) * 4, gmisc, L"OpenNR gauss keys/nodes/counters")) { gacc.Reset(); gpar.Reset(); gmisc.Reset(); err = "gauss buffers"; return false; }
        return true;
    }
    static uint64_t GaussBytes() { return (uint64_t)kGCap * 128 + ((uint64_t)kGCnt + kGCntU) * 4; }
    static uint64_t VoxelBytes() { return (uint64_t)kNC * kN3 * 36 + (uint64_t)kNC * kNB3 * 16; }   // accum + L + key + bricks (shared with gauss: key=heads, bricks)
    static void Uav(ID3D12GraphicsCommandList* cl) { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b.UAV.pResource = nullptr; cl->ResourceBarrier(1, &b); }
    Consts Make(uint32_t W, uint32_t H) const {
        Consts k{};   /* Flags 0: no memory, Fresh() always */ k.W = W; k.H = H; k.W4 = W / 4; k.H4 = H / 4; k.W8 = W / 8; k.H8 = H / 8; k.FrameIdx = 0; k.RRays = kRays;
        k.Th = (float)std::tan((double)kFovyDeg * 3.14159265358979323846 / 180.0 / 2.0); k.Asp = (float)((double)W / (double)H);   // f32(np.tan(radians(60)/2)), f32(W/H)
        k.CamRight[0] = 1; k.CamUp[1] = 1; k.CamFwd[2] = 1; k.FiltStep = 1;
        k.RelMax = 0.05f; k.AngMax = 0.35f; k.TransMax = 0.5f; k.Misc = 1;   // [voxstab] old limits, failStreak 1
        return k;
    }
    void BindAll(ID3D12GraphicsCommandList* cl, D3D12_GPU_VIRTUAL_ADDRESS rgb, D3D12_GPU_VIRTUAL_ADDRESS dep, D3D12_GPU_VIRTUAL_ADDRESS src, D3D12_GPU_VIRTUAL_ADDRESS dst, D3D12_GPU_VIRTUAL_ADDRESS ring = 0) {
        cl->SetComputeRootSignature(rs.Get());
        D3D12_GPU_VIRTUAL_ADDRESS a[15] = { rgb, dep, pos4->GetGPUVirtualAddress(), nrm4->GetGPUVirtualAddress(), accum->GetGPUVirtualAddress(),
            vox->GetGPUVirtualAddress(), vkey->GetGPUVirtualAddress(), brick->GetGPUVirtualAddress(), probe->GetGPUVirtualAddress(), src, dst, hist->GetGPUVirtualAddress(),
            pose->GetGPUVirtualAddress(), parts->GetGPUVirtualAddress(), dbg->GetGPUVirtualAddress() };
        for (int i = 0; i < 15; i++) cl->SetComputeRootUnorderedAccessView(1 + i, a[i]);
        cl->SetComputeRootShaderResourceView(16, ring ? ring : hist->GetGPUVirtualAddress());
    }
    // Zero `floats` floats of buffer `dst` (the "off" vox tensor). Changes the compute root signature.
    void RecordZero(ID3D12GraphicsCommandList* cl, D3D12_GPU_VIRTUAL_ADDRESS dst, uint32_t floats) {
        Consts k = Make(8, 8); k.ZeroCount = floats;
        BindAll(cl, dst, dst, fa->GetGPUVirtualAddress(), dst);
        cl->SetComputeRoot32BitConstants(0, 32, &k, 0); cl->SetPipelineState(pso[P_ZERO].Get());
        cl->Dispatch((floats + 63) / 64, 1, 1); Uav(cl);
    }
    // Full per-frame probe from the packed net inputs (rgb NCHW f32, gdepth f32) into out ([1,7,H/8,W/8] f32).
    // Changes the compute root signature / PSO: the caller must re-bind its own afterwards.
    // [voxmem] memory mode: pose from depth+MV (hist ring of the plugin: slots cur/prev, NHIST*W*H float4), the clear and
    // median passes only run when the pose is not tracked (cut / bad fit / first frame) -> single-frame training recipe.
    bool Record(ID3D12GraphicsCommandList* cl, D3D12_GPU_VIRTUAL_ADDRESS rgb, D3D12_GPU_VIRTUAL_ADDRESS dep, D3D12_GPU_VIRTUAL_ADDRESS out, uint32_t W, uint32_t H, const Opts& o = Opts()) {
        if (W > maxW || H > maxH || W < 16 || H < 16) return false;
        Consts k = Make(W, H);
        const bool mem = o.mem && o.ring;
        k.Flags = (mem ? 1u : 0u) | (o.cut ? 2u : 0u) | (o.nofit ? 16u : 0u) | (o.rayGate ? 32u : 0u)
                | (o.hdr ? 64u : 0u) | ((std::min(o.tonemap, 2u) & 3u) << 7)   // [hdrvox]
                | (o.hdr && o.hdrRaw ? 1024u : 0u);   // [hdrvox2]
        k.Slots = (o.curSlot & 0xff) | ((o.prevSlot & 0xff) << 8);
        {   // [voxstab] fit limits / cut detection thresholds
            auto q8 = [](float v, float sc) { long x = std::lround((double)v * sc); return (uint32_t)std::clamp(x, 0L, 255L); };
            k.RelMax = o.relMax; k.AngMax = o.angMax; k.TransMax = o.transMax;
            k.Misc = std::clamp(o.failStreak, 1u, 15u) | (std::min(o.gapExtra, 15u) << 4) | (q8(o.cutRatio, 255.f) << 8) | (q8(o.cutDepth, 100.f) << 16) | (q8(o.cutRel, 100.f) << 24);
        }
        float th = o.thGame > 0.01f && o.thGame < 10.f ? o.thGame : k.Th; std::memcpy(&k.ThGameBits, &th, 4);
        const bool gs = o.gauss && EnsureGauss();   // [gauss] falls back to the voxel path if the buffers cannot be made
        const int mode = gs ? 1 : 0;
        if (lastMode >= 0 && mode != lastMode) k.Flags |= 2u;   // [gauss] switching the memory type = reset
        lastMode = mode;
        if (gs) {
            k.Flags |= 512u;
            uint32_t cq = (uint32_t)std::clamp((long)std::lround((double)o.gCosMin * 1023.0), 1L, 1023L);
            k.ZeroCount = std::min(o.gBudget, 0x3fffffu) | (cq << 22);
        }
        const D3D12_GPU_VIRTUAL_ADDRESS A = fa->GetGPUVirtualAddress(), B = fb->GetGPUVirtualAddress();
        BindAll(cl, rgb, dep, A, B, o.ring);
        if (gs) { cl->SetComputeRootUnorderedAccessView(1 + 4, gacc->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(1 + 5, gpar->GetGPUVirtualAddress());
                  cl->SetComputeRootUnorderedAccessView(1 + 14, gmisc->GetGPUVirtualAddress()); }
        auto tsq = [&](uint32_t i) { if (o.ts) cl->EndQuery(o.ts, D3D12_QUERY_TYPE_TIMESTAMP, o.tsBase + i); };
        tsq(0);
        auto run = [&](int p, uint32_t gx, uint32_t gy) { cl->SetComputeRoot32BitConstants(0, 32, &k, 0); cl->SetPipelineState(pso[p].Get()); cl->Dispatch(gx, gy, 1); Uav(cl); };
        if (mem) { run(P_POSEACC, (k.W4 + 7) / 8, (k.H4 + 7) / 8); run(P_POSESOLVE, 1, 1); }
        run(P_CLEAR, (kNC * kN3 + 63) / 64, 1);
        run(P_HIST1, (W + 7) / 8, (H + 7) / 8);
        run(P_SEL1, 1, 1);
        run(P_HIST2, (W + 7) / 8, (H + 7) / 8);
        run(P_SEL2, 1, 1);
        if (gs) run(P_GCLEAR, (kGCap + 63) / 64, 1);
        run(P_WRITE, (k.W4 + 7) / 8, (k.H4 + 7) / 8);
        if (gs) {
            run(P_GINSERT, (k.W4 + 7) / 8, (k.H4 + 7) / 8);
            run(P_GRESOLVE, (kGCap + 63) / 64, 1);
            run(P_GBUDGET, 1, 1);
            run(P_GGRIDCLEAR, (kNC * kN3 + 63) / 64, 1);
            run(P_GGRIDINSERT, (kGCap + 63) / 64, 1);
        } else {
            run(P_RESOLVE, (kNC * kN3 + 63) / 64, 1);
            run(P_OCC, (kNC * kNB3 + 63) / 64, 1);
        }
        tsq(1);
        if (gs) run(P_GTRACE, (k.W8 * k.H8 + 7) / 8, 1);   // [gauss] one thread per ray
        else run(P_TRACE, (k.W8 + 7) / 8, (k.H8 + 7) / 8);
        run(P_TEMP0, (k.W8 + 7) / 8, (k.H8 + 7) / 8);
        k.FiltStep = 1; k.FiltLast = 0; run(P_FILTER, (k.W8 + 7) / 8, (k.H8 + 7) / 8);          // A -> B (NHWC)
        cl->SetComputeRootUnorderedAccessView(1 + 9, B); cl->SetComputeRootUnorderedAccessView(1 + 10, A);
        k.FiltStep = 2; k.FiltLast = 2; run(P_FILTER, (k.W8 + 7) / 8, (k.H8 + 7) / 8);          // B -> A (NHWC, finalized + emissive clamp 1.5)
        cl->SetComputeRootUnorderedAccessView(1 + 9, A); cl->SetComputeRootUnorderedAccessView(1 + 10, out);
        run(P_POSTFILTER, (k.W8 + 7) / 8, (k.H8 + 7) / 8);                                      // A -> out (3x3 depth-aware probe filter, NCHW, fp16-rounded)
        tsq(2);
        if (o.dbg && !gs) {   // [gauss] debug views read the voxel buffers: voxel mode only   // [voxmem] debug image (net res) for the plugin's final-output pass
            run(P_DBGCLEAR, (W * H + 63) / 64, 1);
            if (o.dbg == 1) run(P_DBGVIEW, (W + 7) / 8, (H + 7) / 8);
            else { run(P_DBGSPLAT, (kNC * kN3 + 63) / 64, 1); run(P_DBGFRUST, 1, 1); }
        }
        return true;
    }
};
