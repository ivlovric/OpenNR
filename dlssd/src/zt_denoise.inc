// [zt 2026-12-11] Zero-training temporal denoisers for the RR colour. Included by dlssd_stub.cpp.
//   Active modes: 1 = A-SVGF 3x3 (4p), 3 = OpenNR Denoiser (default), 4 = ReLAX (TAA), 5/6 = Hybrid3 (SM6.10 / HLSL fp16)
// Everything is recorded into the game's command list (lag 0), at render resolution (any size), shaders embedded (DXC 1.10.2611).
// Returns the denoised colour (RGBA16F, NON_PIXEL_SHADER_RESOURCE) or the original colour when off / on any failure.
#include "zt/gen/zt_prep.h"
#include "zt/gen/zt_asvgf_temp.h"
#include "zt/gen/zt_asvgf_atrous.h"
#include "zt/gen/zt_relax_prep.h"   // [relax 2026-12-13] mode 4: ReLAX-style, training-free
#include "zt/gen/zt_relax_temp.h"
#include "zt/gen/zt_relax_fix.h"
#include "zt/gen/zt_relax_clamp.h"
#include "zt/gen/zt_relax_atrous.h"
#include "zt/gen/zt_nn_pool.h"   // [hybrid 2026-12-13] mode 5: ReLAX trunk + NN multi-scale kernel blend
#include "zt/gen/zt_nn_final.h"
#include "zt/gen/zt_nn_final610.h"
#include "zt/gen/zt_nn_acc2.h"   // [hybrid2 2026-12-14]
#include "zt/gen/zt_nn_lfilt.h"
#include "zt/gen/zt_nn_taa.h"
#include "zt/gen/zt_nn_final610b.h"
#include "zt/gen/zt_nn_final610c.h"
#include "zt/gen/zt_nn_final610e.h"
#include "zt/nn2_wbuf.h"
#include "zt/gen/zt_nn_final16.h"   // [hybrid3]

static const char* kZtModeName[6] = { "OpenNR Denoiser", "A-SVGF 3x3 (4p)", "OpenNR Denoiser", "OpenNR Denoiser", "ReLAX (TAA)", "Hybrid3" };
struct ZtTex { ComPtr<ID3D12Resource> r; D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COMMON; UINT arr = 1; DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN; };
struct ZtDen {
    ComPtr<ID3D12RootSignature> rs;
    ComPtr<ID3D12PipelineState> pPrep, pAT, pAA, pRP, pRT, pRF, pRC, pRA, pNP, pNF, pNF6, pN2A, pNL, pNT, pNF16, pNF6v[4];   // [relax] pR*
    ComPtr<ID3D12DescriptorHeap> heap; UINT inc = 0, ring = 0;
    uint32_t w = 0, h = 0; int mode = -1; bool histValid = false; int cur = 0;
    ZtTex col, alb, nrm[2], z[2], mv, out, hist[2], mom[2], filt[2], acc[2], fout[2], pa[3], pb[3], pt[3], pf[3], acc2[2], taa[2], nno, aalb[2];
    std::deque<std::pair<uint64_t, ComPtr<ID3D12Resource>>> grave;   // old textures kept alive for in-flight frames
    bool failed = false; uint64_t frames = 0, lastPublish = 0; ComPtr<ID3D12Resource> wbuf, wup, wopt; bool wready = false, woptOk = false;
};
static int g_ztFlr = -1;              // -1 not probed, 0 unavailable, 1 available (game device)
static std::string g_ztFlrWhy = "not probed yet (needs an RR session)";
static std::vector<ZtDen*> g_ztParked;
static const UINT kZtSrv = 19, kZtUav = 5, kZtBlk = 24, kZtHeap = 8192;

// [sm610guard 2026-12-17] Some Intel driver app profiles remove the whole device (DXGI_ERROR_DRIVER_INTERNAL_ERROR) when an SM 6.10 PSO
// is compiled (verified with driver 32.0.101.9261: any exe named HogwartsLegacy.exe; the same PSOs compile fine under other exe names).
// So every SM 6.10 PSO is first test-compiled ONCE on a throw-away device (independent ID3D12DeviceFactory on the same adapter and the
// same loaded D3D12Core). Only if that device survives is the PSO created on the game device; otherwise SM 6.10 is skipped (HLSL fallback).
static HRESULT ZtPsoRaw(ID3D12Device* d, const D3D12_COMPUTE_PIPELINE_STATE_DESC* pd, ID3D12PipelineState** o) {
    __try { return d->CreateComputePipelineState(pd, __uuidof(ID3D12PipelineState), (void**)o); }
    __except (EXCEPTION_EXECUTE_HANDLER) { return E_FAIL; }
}
static std::mutex g_sm610Mx;
static std::map<ID3D12RootSignature*, ComPtr<ID3DBlob>> g_sm610Rs;
static std::map<const void*, int> g_sm610Ok;
static ComPtr<ID3D12Device> g_sm610Sac;
static int g_sm610Dead = 0;
static std::string g_sm610Why;
static bool (*g_sm610Canary)(ID3D12Device* testDev) = nullptr;   // set by opennr_denoiser.inc: compiles the OpenNR Denoiser coop-vec PSOs on the test device
static bool g_sm610CanaryDone = false;
static void Sm610RegRs(ID3D12RootSignature* rs, ID3DBlob* b) { std::lock_guard<std::mutex> lk(g_sm610Mx); if (rs && b) g_sm610Rs[rs] = b; }
static UINT DxilShaderModel(const void* bc, size_t n) {   // 0x6A = SM 6.10; 0 = not DXIL / unknown
    const uint8_t* p = (const uint8_t*)bc; if (!p || n < 32 || memcmp(p, "DXBC", 4)) return 0;
    uint32_t parts = 0; memcpy(&parts, p + 28, 4); if (parts > 64 || 32 + parts * 4ull > n) return 0;
    for (uint32_t i = 0; i < parts; i++) {
        uint32_t off = 0; memcpy(&off, p + 32 + i * 4, 4); if (off + 12ull > n) continue;
        if (!memcmp(p + off, "DXIL", 4)) { uint32_t v = 0; memcpy(&v, p + off + 8, 4); return ((v >> 4) & 0xF) * 16 + (v & 0xF); }
    }
    return 0;
}
static bool Sm610MakeSac() {
    char b[400]; LUID luid = g_device->GetAdapterLuid();
    ComPtr<IDXGIFactory4> fac; ComPtr<IDXGIAdapter1> ad;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) || FAILED(fac->EnumAdapterByLuid(luid, IID_PPV_ARGS(&ad)))) { g_sm610Why = "SM 6.10 test device: adapter lookup failed"; return false; }
    ComPtr<ID3D12DeviceFactory> df; const char* how = "";
    if (HMODULE core = GetModuleHandleW(L"D3D12Core.dll")) {   // same D3D12Core the game device uses (e.g. OptiScaler's Agility upgrade)
        const UINT* ver = (const UINT*)GetProcAddress(core, "D3D12SDKVersion"); char path[MAX_PATH] = {};
        if (ver && GetModuleFileNameA(core, path, MAX_PATH)) {
            if (char* s = strrchr(path, '\\')) s[1] = 0;
            ComPtr<ID3D12SDKConfiguration1> cfg;
            if (SUCCEEDED(D3D12GetInterface(CLSID_D3D12SDKConfiguration, IID_PPV_ARGS(&cfg))) && SUCCEEDED(cfg->CreateDeviceFactory(*ver, path, IID_PPV_ARGS(&df)))) how = "loaded D3D12Core";
        }
    }
    if (!df && SUCCEEDED(D3D12GetInterface(CLSID_D3D12DeviceFactory, IID_PPV_ARGS(&df)))) how = "default device factory";
    if (!df) { g_sm610Why = "SM 6.10 test device: no ID3D12DeviceFactory"; return false; }
    df->SetFlags(D3D12_DEVICE_FACTORY_FLAG_DISALLOW_STORING_NEW_DEVICE_AS_SINGLETON);
    HRESULT h = df->CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&g_sm610Sac));
    if (FAILED(h) || !g_sm610Sac) { snprintf(b, sizeof b, "SM 6.10 test device: CreateDevice hr 0x%08X", (unsigned)h); g_sm610Why = b; g_sm610Sac.Reset(); return false; }
    D3D12_FEATURE_DATA_SHADER_MODEL sm{}; sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6a;
    if (FAILED(g_sm610Sac->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) || (UINT)sm.HighestShaderModel < 0x6a) {
        snprintf(b, sizeof b, "SM 6.10 test device (%s) reports highest SM 0x%02X - cannot verify", how, (unsigned)sm.HighestShaderModel); g_sm610Why = b; g_sm610Sac.Reset(); return false; }
    Log("SM 6.10 guard: test device created (%s, separate from the game device)", how);
    return true;
}
static bool Sm610SafeFor(const D3D12_COMPUTE_PIPELINE_STATE_DESC* pd) {
    std::lock_guard<std::mutex> lk(g_sm610Mx);
    if (g_sm610Dead) return false;
    auto it = g_sm610Ok.find(pd->CS.pShaderBytecode); if (it != g_sm610Ok.end()) return it->second == 1;
    if (!g_sm610Sac && !Sm610MakeSac()) { g_sm610Dead = 1; Log("SM 6.10 guard: %s - SM 6.10 PSOs skipped (HLSL fallback)", g_sm610Why.c_str()); return false; }
    if (!g_sm610CanaryDone) {   // canary first: the OpenNR Denoiser coop-vec PSOs (known good on healthy drivers). If they kill the test device, the driver/app profile
        g_sm610CanaryDone = true;   // is broken for cooperative vectors in this process (HogwartsLegacy.exe also loses the device at RUNTIME with the ZT coop-vec NN) -> all SM 6.10 off
        if (g_sm610Canary && !g_sm610Canary(g_sm610Sac.Get())) {
            char b[400]; snprintf(b, sizeof b, "driver removed the TEST device while compiling the SM 6.10 coop-vec canary PSOs (reason 0x%08X) - this driver/app profile breaks SM 6.10 cooperative vectors in this process; all SM 6.10 paths off, game device untouched", (unsigned)g_sm610Sac->GetDeviceRemovedReason());
            g_sm610Why = b; g_sm610Dead = 1; g_sm610Sac.Reset(); Log("SM 6.10 guard: %s", b); return false;
        }
        Log("SM 6.10 guard: coop-vec canary PSOs compiled on the test device, test device alive");
    }
    auto rb = g_sm610Rs.find(pd->pRootSignature);
    ComPtr<ID3D12RootSignature> rs;
    if (rb == g_sm610Rs.end() || FAILED(g_sm610Sac->CreateRootSignature(0, rb->second->GetBufferPointer(), rb->second->GetBufferSize(), IID_PPV_ARGS(&rs)))) { g_sm610Ok[pd->CS.pShaderBytecode] = 0; Log("SM 6.10 guard: no root signature for the test compile - PSO skipped"); return false; }
    D3D12_COMPUTE_PIPELINE_STATE_DESC p2 = *pd; p2.pRootSignature = rs.Get(); ComPtr<ID3D12PipelineState> o;
    HRESULT h = ZtPsoRaw(g_sm610Sac.Get(), &p2, o.GetAddressOf());
    HRESULT rr = g_sm610Sac->GetDeviceRemovedReason();
    if (FAILED(rr) || h == DXGI_ERROR_DEVICE_REMOVED) {
        char b[400]; snprintf(b, sizeof b, "driver removed the TEST device while compiling an SM 6.10 PSO (hr 0x%08X, reason 0x%08X) - this driver/app profile cannot compile SM 6.10 here, game device untouched", (unsigned)h, (unsigned)rr);
        g_sm610Why = b; g_sm610Dead = 1; o.Reset(); g_sm610Sac.Reset(); Log("SM 6.10 guard: %s", b); return false;
    }
    const bool ok = SUCCEEDED(h) && o; g_sm610Ok[pd->CS.pShaderBytecode] = ok ? 1 : 0;
    return ok;
}
static HRESULT ZtPsoSeh(ID3D12Device* d, const D3D12_COMPUTE_PIPELINE_STATE_DESC* pd, ID3D12PipelineState** o) {
    if (pd && d == g_device.Get() && DxilShaderModel(pd->CS.pShaderBytecode, pd->CS.BytecodeLength) >= 0x6a && !Sm610SafeFor(pd)) return E_ABORT;
    return ZtPsoRaw(d, pd, o);
}
static HRESULT ZtFeatSeh(ID3D12Device* d, D3D12_FEATURE f, void* data, UINT size) {
    __try { return d->CheckFeatureSupport(f, data, size); }
    __except (EXCEPTION_EXECUTE_HANDLER) { return E_FAIL; }
}
static bool ZtPso(ZtDen* z, const unsigned char* bc, size_t n, ComPtr<ID3D12PipelineState>& o) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = z->rs.Get(); pd.CS = { bc, n };
    o.Reset(); return SUCCEEDED(ZtPsoSeh(g_device.Get(), &pd, o.GetAddressOf())) && o;
}
// SM 6.10 + LinearAlgebraTier 1_0 + real PSO creation. Safe on every runtime: unknown feature ids / shader models just fail.
static void ZtProbeSm610() {
    if (g_ztFlr >= 0) return;
    D3D12_FEATURE_DATA_SHADER_MODEL sm{}; sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6a;
    HRESULT h1 = ZtFeatSeh(g_device.Get(), D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
    struct { UINT tier; } la{ 0 };
    HRESULT h2 = ZtFeatSeh(g_device.Get(), (D3D12_FEATURE)77 /*D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT*/, &la, sizeof la);
    char b[256];
    if (FAILED(h1) || (UINT)sm.HighestShaderModel < 0x6a) { snprintf(b, sizeof b, "SM 6.10 not supported (hr 0x%08X, highest 0x%02X)", (unsigned)h1, SUCCEEDED(h1) ? (unsigned)sm.HighestShaderModel : 0u); g_ztFlr = 0; }
    else if (FAILED(h2) || la.tier < 0x10) { snprintf(b, sizeof b, "LinearAlgebraTier < 1_0 (hr 0x%08X, tier 0x%X)", (unsigned)h2, la.tier); g_ztFlr = 0; }
    else { snprintf(b, sizeof b, "SM 6.10 + LinearAlgebraTier 0x%X", la.tier); g_ztFlr = 1; }
    g_ztFlrWhy = b;
    Log("ZT denoiser: SM 6.10 %s: %s", g_ztFlr ? "available" : "unavailable (HLSL fallback)", b);
}
static bool ZtInit(ZtDen* z) {
    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = kZtSrv; rg[0].OffsetInDescriptorsFromTableStart = 0;
    rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = kZtUav; rg[1].OffsetInDescriptorsFromTableStart = 0;
    D3D12_ROOT_PARAMETER rp[3] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 20; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 1, &rg[0] }; rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = { 1, &rg[1] }; rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_STATIC_SAMPLER_DESC ss{}; ss.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR; ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP; ss.MaxLOD = D3D12_FLOAT32_MAX; ss.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rd{ 3, rp, 1, &ss, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) { Log("ZT: root signature serialize failed"); return false; }
    if (FAILED(g_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&z->rs)))) { Log("ZT: CreateRootSignature failed"); return false; } Sm610RegRs(z->rs.Get(), blob.Get());   // [sm610guard]
    bool ok = ZtPso(z, g_zt_prep, sizeof g_zt_prep, z->pPrep) && ZtPso(z, g_zt_asvgf_temp, sizeof g_zt_asvgf_temp, z->pAT) && ZtPso(z, g_zt_asvgf_atrous, sizeof g_zt_asvgf_atrous, z->pAA);
    if (!ok) { Log("ZT: SM 6.0 A-SVGF PSO creation failed"); return false; }
    if (!(ZtPso(z, g_zt_relax_prep, sizeof g_zt_relax_prep, z->pRP) && ZtPso(z, g_zt_relax_temp, sizeof g_zt_relax_temp, z->pRT) && ZtPso(z, g_zt_relax_fix, sizeof g_zt_relax_fix, z->pRF) && ZtPso(z, g_zt_relax_clamp, sizeof g_zt_relax_clamp, z->pRC) && ZtPso(z, g_zt_relax_atrous, sizeof g_zt_relax_atrous, z->pRA)))
    { z->pRP.Reset(); Log("ZT: ReLAX PSO creation failed - mode 4 falls back to A-SVGF 3x3 (4p)"); }   // [relax]
    if (z->pRP) { ZtPso(z, g_zt_nn_pool, sizeof g_zt_nn_pool, z->pNP); ZtPso(z, g_zt_nn_final, sizeof g_zt_nn_final, z->pNF); ZtPso(z, g_zt_nn_final610, sizeof g_zt_nn_final610, z->pNF6); ZtPso(z, g_zt_nn_final610b, sizeof g_zt_nn_final610b, z->pNF6v[0]); ZtPso(z, g_zt_nn_final610c, sizeof g_zt_nn_final610c, z->pNF6v[1]); ZtPso(z, g_zt_nn_final610e, sizeof g_zt_nn_final610e, z->pNF6v[3]); Log("ZT NN SM 6.10 PSO v5 coopvec MulOptimal=%d", z->pNF6v[3] ? 1 : 0); Log("ZT NN SM 6.10 PSOs: v1 WaveMMA(groupshared weights)=%d v2 coopvec(Thread matrices, buffer)=%d v3 WaveMMA(A from buffer)=%d", z->pNF6 ? 1 : 0, z->pNF6v[0] ? 1 : 0, z->pNF6v[1] ? 1 : 0); ZtPso(z, g_zt_nn_acc2, sizeof g_zt_nn_acc2, z->pN2A); ZtPso(z, g_zt_nn_lfilt, sizeof g_zt_nn_lfilt, z->pNL); ZtPso(z, g_zt_nn_taa, sizeof g_zt_nn_taa, z->pNT); ZtPso(z, g_zt_nn_final16, sizeof g_zt_nn_final16, z->pNF16); Log("ZT hybrid PSOs: pool=%d final=%d final610=%d acc2=%d lfilt=%d taa=%d", z->pNP ? 1 : 0, z->pNF ? 1 : 0, z->pNF6 ? 1 : 0, z->pN2A ? 1 : 0, z->pNL ? 1 : 0, z->pNT ? 1 : 0); }   // [hybrid]
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kZtHeap, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    if (FAILED(g_device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&z->heap)))) { Log("ZT: descriptor heap failed"); return false; }
    z->inc = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    ZtProbeSm610();
    return true;
}
static bool ZtMk(ZtDen* z, ZtTex& t, UINT w, UINT h, DXGI_FORMAT f, UINT arr = 1) {
    if (t.r) z->grave.push_back({ z->frames, t.r });
    t = ZtTex{}; t.arr = arr; t.fmt = f;
    D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = (UINT16)arr; d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(g_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&t.r)));
}
static bool ZtAlloc(ZtDen* z, uint32_t w, uint32_t h, int mode) {
    const DXGI_FORMAT H4 = DXGI_FORMAT_R16G16B16A16_FLOAT, F4 = DXGI_FORMAT_R32G32B32A32_FLOAT;
    bool ok = ZtMk(z, z->col, w, h, H4) && ZtMk(z, z->alb, w, h, H4) && ZtMk(z, z->mv, w, h, H4) && ZtMk(z, z->out, w, h, H4);
    for (int i = 0; i < 2 && ok; i++) ok = ZtMk(z, z->nrm[i], w, h, H4) && ZtMk(z, z->z[i], w, h, DXGI_FORMAT_R32_FLOAT);
    // backend-specific history (only the selected backend is allocated)
    for (int i = 0; i < 2; i++) { for (ZtTex* t : { &z->hist[i], &z->mom[i], &z->filt[i], &z->acc[i], &z->fout[i] }) if (t->r) { z->grave.push_back({ z->frames, t->r }); *t = ZtTex{}; } }
    for (ZtTex* t : { &z->pa[0], &z->pa[1], &z->pa[2], &z->pb[0], &z->pb[1], &z->pb[2], &z->pt[0], &z->pt[1], &z->pt[2], &z->pf[0], &z->pf[1], &z->pf[2], &z->acc2[0], &z->acc2[1], &z->taa[0], &z->taa[1], &z->nno, &z->aalb[0], &z->aalb[1] }) if (t->r) { z->grave.push_back({ z->frames, t->r }); *t = ZtTex{}; }
    if (mode == 4 || mode == 5) {   // [relax] slow hist[2] (rgb,len), fast acc[2], moments mom[2], filt[2] a-trous ping-pong, fout[0..1] temporal temps
        for (int i = 0; i < 2 && ok; i++) ok = ZtMk(z, z->hist[i], w, h, H4) && ZtMk(z, z->acc[i], w, h, H4) && ZtMk(z, z->mom[i], w, h, DXGI_FORMAT_R32G32_FLOAT) && ZtMk(z, z->filt[i], w, h, F4) && ZtMk(z, z->fout[i], w, h, H4);
    } else {
        for (int i = 0; i < 2 && ok; i++) ok = ZtMk(z, z->hist[i], w, h, H4) && ZtMk(z, z->mom[i], w, h, DXGI_FORMAT_R32G32_FLOAT) && ZtMk(z, z->filt[i], w, h, F4);
    }
    if (mode == 5 && ok) { UINT pw = w, ph = h; for (int i = 0; i < 3 && ok; i++) { pw = (pw + 3) / 4; ph = (ph + 3) / 4; ok = ZtMk(z, z->pa[i], pw, ph, F4) && ZtMk(z, z->pb[i], pw, ph, F4) && ZtMk(z, z->pt[i], pw, ph, F4) && ZtMk(z, z->pf[i], pw, ph, F4); } for (int i = 0; i < 2 && ok; i++) ok = ZtMk(z, z->acc2[i], w, h, F4) && ZtMk(z, z->taa[i], w, h, H4) && ZtMk(z, z->aalb[i], w, h, H4); ok = ok && ZtMk(z, z->nno, w, h, H4); }   // [hybrid] pyramid 1/4,1/16,1/64
    z->w = w; z->h = h; z->mode = mode; z->histValid = false; z->cur = 0;
    return ok;
}
static void ZtPublish(ZtDen* z, int active, const char* text) {
    if (g_onr.ztPublish) g_onr.ztPublish(active, g_ztFlr == 1 ? 1 : 0, 0.0f, text);
    (void)z;
}
static void ZtDestroy(Feature* f) {
    ZtDen* z = f->zt; if (!z) return; f->zt = nullptr;
    Log("ZT denoiser session end after %llu denoised frames", (unsigned long long)z->frames);
    g_ztParked.push_back(z);   // never freed here (resources may still be referenced by in-flight command lists)
}
// enabled + mode from the OpenNR tab (provider export), else OpenNR_dlssd.ini [Stub] ZtEnable / ZtMode
// [deghost 2026-12-14] acc2 long history clamped to the ReLAX fast-history 5x5 mean +- 1.0 sigma (YCoCg) + history-length shortening (standard anti-lag); NN-result clamp to the trunk 3x3 is OFF
static float ZtDgK() { return 1.0f; }
static float ZtNnK() { return 0.0f; }
static bool ZtWanted(int* mode) {
    if (_wcsicmp(g_set.output.c_str(), L"bilinear") != 0) g_onr.Load();
    int m = g_set.ztMode, on = g_set.ztEnable;
    if (g_onr.ztGet) on = g_onr.ztGet(&m);
    m = std::clamp(m, 0, 6);   // [rrfix 2026-12-13] 3 = OpenNR Denoiser; [relax] 4 = ReLAX (no train)
    if (g_set.ztForce >= 0 && g_set.ztForce <= 6) m = g_set.ztForce;   // [relax] OpenNR_dlssd.ini [Stub] ZtModeForce (until the provider dropdown lists mode 4)
    if (m == 0 || m == 2) m = 3;   // removed legacy modes -> OpenNR Denoiser
    if (m == 5 || m == 6) m = 3;   // [rebuild2 2026-12-18] Hybrid3 (SM6.10 / HLSL fp16) removed -> OpenNR Denoiser
    *mode = m; return on != 0;
}
#include "opennr_denoiser.inc"

// [bench_h3 2026-12-14] optional per-pass GPU timestamps (OPENNR_ZT_BENCH=<csv path>); raw ticks, 7 slots per frame
struct ZtBench { ID3D12QueryHeap* qh = nullptr; ID3D12Resource* rb = nullptr; bool pending = false; int frame = 0; int mask = 0; char path[512] = {}; bool checked = false; bool on = false; };
static ZtBench g_zb;
static void ZbInit() { if (g_zb.checked) return; g_zb.checked = true; 
#ifdef ZT_BENCH
    if (!GetEnvironmentVariableA("OPENNR_ZT_BENCH", g_zb.path, 500) || !g_zb.path[0]) return;
#else
    return;
#endif

    D3D12_QUERY_HEAP_DESC qd{}; qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; qd.Count = 8; if (FAILED(g_device->CreateQueryHeap(&qd, IID_PPV_ARGS(&g_zb.qh)))) return;
    D3D12_HEAP_PROPERTIES rp{}; rp.Type = D3D12_HEAP_TYPE_READBACK; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = 64; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(g_device->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_zb.rb)))) return;
    g_zb.on = true; FILE* f = fopen(g_zb.path, "w"); if (f) fclose(f); }
static void ZbPrev() { if (!g_zb.pending) return; g_zb.pending = false; UINT64* t = nullptr; D3D12_RANGE rr{ 0, 64 }; if (SUCCEEDED(g_zb.rb->Map(0, &rr, (void**)&t))) { FILE* f = fopen(g_zb.path, "a");
    if (f) { fprintf(f, "%d", g_zb.frame); for (int i = 0; i < 7; i++) fprintf(f, ",%llu", (unsigned long long)t[i]); fprintf(f, "\n"); fclose(f); } D3D12_RANGE wr{ 0, 0 }; g_zb.rb->Unmap(0, &wr); } g_zb.frame++; }
static ID3D12Resource* ZtProcess(Feature* f, ID3D12GraphicsCommandList* cl, const NVSDK_NGX_Parameter* P, ID3D12Resource* color, ID3D12Resource* depth, ID3D12Resource* mvRes, uint32_t rw, uint32_t rh) {
    int mode = 1;
    static std::map<Feature*, int> s_lastPath;   // [rrfix] last denoiser path per feature (3 = OpenNR Denoiser, 0 = classic ZT)
    if (!ZtWanted(&mode)) {
        { auto lp = s_lastPath.find(f); if (lp != s_lastPath.end()) { s_lastPath.erase(lp); ZtPublish(f->zt, 0, "Denoiser: off"); } }   // [rrfix] toggling off/on restarts history
        if (f->zt && f->zt->histValid) { f->zt->histValid = false; ZtPublish(f->zt, 0, "Denoiser: off"); }
        return color;
    }
    // [rrfix 2026-12-13] dropdown drives the algorithm live: 0/1/2 classic ZT, 3 OpenNR Denoiser (DenoiserEnabled=0 in the ini disables it -> A-SVGF 4p).
    // Each path keeps its own history; when the user switches paths the newly selected one restarts its history (no stale reprojection).
    int hybVar = 0; if (mode == 5) hybVar = 1; else if (mode == 6) { mode = 5; hybVar = 2; }   // [install 2026-12-14] UI 5 = hybrid3 SM 6.10 coop-vec MulOptimal (auto fallback), UI 6 = hybrid3 HLSL fp16; both run the internal hybrid mode 5
    const int path = mode == 3 ? 3 : 0, prevPath = s_lastPath.count(f) ? s_lastPath[f] : -1;
    s_lastPath[f] = path;
    if (mode == 3) {
        if (g_set.denoiser != 0) {
            if (prevPath != 3) { auto it = g_kp.find(f); if (it != g_kp.end() && it->second.k) it->second.k->histValid = false; }
            ID3D12Resource* kr = KpProcess(f, cl, P, color, depth, mvRes, rw, rh); if (kr) return kr;
        }
        mode = 1;   // OpenNR Denoiser disabled / init failed -> A-SVGF 3x3 (4p)
        s_lastPath[f] = 0;
    }
    if (prevPath == 3 && f->zt) f->zt->histValid = false;
    if (f->ztFailed || !rw || !rh) return color;
    if (!f->zt) {
        auto* z = new ZtDen();
        if (!ZtInit(z)) { f->ztFailed = true; g_ztParked.push_back(z); ZtPublish(nullptr, 0, "Denoiser: init failed - plain RR colour (see dlssd_stub.log)"); return color; }
        f->zt = z;
    }
    ZtDen* z = f->zt;
    if (mode == 5 && (!z->pNP || !z->pNF || !z->pN2A || !z->pNL)) mode = 4;   // [hybrid]
    if (mode == 4 && !z->pRP) mode = 1;   // [relax]
    const bool reset = GetU(P, "Reset", 0) == 1;
    if (rw != z->w || rh != z->h || mode != z->mode) {
        if (!ZtAlloc(z, rw, rh, mode)) { f->ztFailed = true; Log("ZT: texture allocation %ux%u failed - denoiser off for this session", rw, rh); return color; }
        Log("ZT denoiser: %s at %ux%u (history reset)", kZtModeName[mode], rw, rh);
    }
    if (reset) z->histValid = false;
    while (!z->grave.empty() && z->grave.front().first + 8 < z->frames) z->grave.pop_front();

    // camera (z_view = B / (d - A)) when the projection is a standard row-vector LH perspective
    float A = 0, B = 0; uint32_t hasCam = 0;
    { void* v = nullptr; float b[16]; if (GetP(P, "ViewToClipMatrix", &v) && v && SafeRead16(v, b) && fabsf(b[11] - 1.0f) < 1e-3f && fabsf(b[14]) > 1e-9f) { A = b[10]; B = b[14]; hasCam = 1; } }
    const bool inv = (f->createFlags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0;

    ID3D12DescriptorHeap* hs[] = { z->heap.Get() };
    cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(z->rs.Get());
    auto cpu = [&](UINT i) { auto hh = z->heap->GetCPUDescriptorHandleForHeapStart(); hh.ptr += SIZE_T(i) * z->inc; return hh; };
    auto gpu = [&](UINT i) { auto hh = z->heap->GetGPUDescriptorHandleForHeapStart(); hh.ptr += UINT64(i) * z->inc; return hh; };
    auto use = [&](ZtTex& t, D3D12_RESOURCE_STATES s) { if (t.st != s) { Trans(cl, t.r.Get(), t.st, s); t.st = s; } };
    UINT base = 0;
    auto begin = [&]() {   // fresh 17-descriptor block, all slots null-initialised (Texture2D)
        base = z->ring; z->ring = (z->ring + kZtBlk) % (kZtHeap - kZtBlk);
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        for (UINT i = 0; i < kZtSrv; i++) g_device->CreateShaderResourceView(nullptr, &sd, cpu(base + i));
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = DXGI_FORMAT_R8G8B8A8_UNORM; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        for (UINT i = 0; i < kZtUav; i++) g_device->CreateUnorderedAccessView(nullptr, nullptr, &ud, cpu(base + kZtSrv + i));
    };
    auto srv = [&](UINT slot, ZtTex& t) {
        use(t, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = t.fmt; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (t.arr > 1) { sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY; sd.Texture2DArray.MipLevels = 1; sd.Texture2DArray.ArraySize = t.arr; }
        else { sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 1; }
        g_device->CreateShaderResourceView(t.r.Get(), &sd, cpu(base + slot));
    };
    auto uav = [&](UINT slot, ZtTex& t) {
        use(t, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = t.fmt;
        if (t.arr > 1) { ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY; ud.Texture2DArray.ArraySize = t.arr; } else ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        g_device->CreateUnorderedAccessView(t.r.Get(), nullptr, &ud, cpu(base + kZtSrv + slot));
    };
    auto gsrv = [&](UINT slot, ID3D12Resource* r, bool depthLike) -> int {   // game resource (already shader-readable, as for the blit/dump passes); 0 none, 1 float, 2 unorm-encoded
        D3D12_RESOURCE_DESC d{}; if (!r || !SafeDesc(r, &d)) return 0;
        ReadFmt rf = ReadFormat(d.Format); if (depthLike && d.Format == DXGI_FORMAT_R16_TYPELESS) rf.srv = DXGI_FORMAT_R16_UNORM;
        if (rf.srv == DXGI_FORMAT_UNKNOWN || rf.type != 0) return 0;
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = rf.srv; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        g_device->CreateShaderResourceView(r, &sd, cpu(base + slot));
        const bool un = d.Format == DXGI_FORMAT_R10G10B10A2_UNORM || d.Format == DXGI_FORMAT_R10G10B10A2_TYPELESS || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM || d.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        return un ? 2 : 1;
    };
    uint32_t C[20] = {}; float* Cf = (float*)C;
    C[0] = rw; C[1] = rh;
    auto run = [&](ID3D12PipelineState* pso, UINT gx, UINT gy) {
        cl->SetPipelineState(pso); cl->SetComputeRoot32BitConstants(0, 20, C, 0);
        cl->SetComputeRootDescriptorTable(1, gpu(base)); cl->SetComputeRootDescriptorTable(2, gpu(base + kZtSrv));
        cl->Dispatch(gx, gy, 1);
    };
    const UINT gx = (rw + 7) / 8, gy = (rh + 7) / 8;
    ZbInit(); if (g_zb.on) { ZbPrev(); g_zb.mask = 0; cl->EndQuery(g_zb.qh, D3D12_QUERY_TYPE_TIMESTAMP, 0); g_zb.mask |= 1; }
    auto bts = [&](int i) { if (g_zb.on) { cl->EndQuery(g_zb.qh, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)i); g_zb.mask |= 1 << i; } };
    const int c = z->cur, p = c ^ 1;
    const uint32_t hv = z->histValid ? 1u : 0u;

    // ---- 0: prep (game inputs -> canonical)
    begin();
    ID3D12Resource* rd = GetRes(P, "DLSS.Input.DiffuseAlbedo"); if (!rd) rd = GetRes(P, "GBuffer.Albedo");
    ID3D12Resource* rsp = GetRes(P, "DLSS.Input.SpecularAlbedo"); ID3D12Resource* rn = GetRes(P, "GBuffer.Normals");
    const int kC = gsrv(0, color, false), kDf = gsrv(1, rd, false), kSp = gsrv(2, rsp, false), kNr = gsrv(3, rn, false), kDp = gsrv(4, depth, true), kMv = gsrv(5, mvRes, false);
    if (!kC) { if (!f->ztLoggedFirst) Log("ZT: colour format not readable - plain RR colour"); f->ztLoggedFirst = true; return color; }
    uav(0, z->col); uav(1, z->alb); uav(2, z->nrm[c]); uav(3, z->z[c]); uav(4, z->mv);
    C[8] = inv ? 1u : 0u; C[9] = kDf ? 1u : 0u; C[10] = kSp ? 1u : 0u; C[11] = (uint32_t)kNr; C[12] = kDp ? 1u : 0u; C[13] = kMv ? 1u : 0u;
    Cf[14] = GetF(P, "MV.Scale.X", 1.0f); Cf[15] = GetF(P, "MV.Scale.Y", 1.0f); Cf[16] = A; Cf[17] = B; C[18] = hasCam;
    int kRg = 0;   // [relax] roughness: texture .x (1), NGX packed in normals alpha (2), none (0)
    if (mode == 4 || mode == 5) { ID3D12Resource* rr = GetRes(P, "GBuffer.Roughness"); if (!rr) rr = GetRes(P, "DLSS.Input.Roughness");
        if (rr && gsrv(6, rr, false)) kRg = 1; else if (rn && GetU(P, "DLSS.Roughness.Mode", 0) == 1) kRg = 2; C[19] = (uint32_t)kRg; }
    run((mode == 4 || mode == 5) ? z->pRP.Get() : z->pPrep.Get(), gx, gy); bts(1);
    if (mode == 4 && !f->ztLoggedRelax) { f->ztLoggedRelax = true; Log("ReLAX first frame %ux%u: colour=%d diffuse=%d specular=%d normals=%d roughness=%d depth=%d mv=%d (scale %.3f/%.3f)", rw, rh, kC, kDf, kSp, kNr, kRg, kDp, kMv, Cf[14], Cf[15]); }
    if (!f->ztLoggedFirst) { f->ztLoggedFirst = true; Log("ZT first frame: %s, %ux%u, inputs colour=%d diffuse=%d specular=%d normals=%d depth=%d(%s) mv=%d (scale %.3f/%.3f), FLR: %s", kZtModeName[mode], rw, rh, kC, kDf, kSp, kNr, kDp, hasCam ? "camera z" : (inv ? "1/d" : "1/(1-d)"), kMv, Cf[14], Cf[15], g_ztFlrWhy.c_str()); }
    for (int i = 8; i < 20; i++) C[i] = 0;

    if (mode == 4 || mode == 5) {
        // ---- [relax 2026-12-13] ReLAX-style (training-free): temporal -> history fix -> history clamp + variance -> 5x a-trous 5x5 (1,2,4,8,16) -> remod
        begin(); C[3] = hv; Cf[4] = 0.05f; Cf[5] = 4.0f;   // depth rel. tolerance, fast-history cap
        srv(0, z->col); srv(1, z->alb); srv(2, z->nrm[c]); srv(3, z->z[c]); srv(4, z->mv); srv(5, z->hist[p]); srv(6, z->acc[p]); srv(7, z->mom[p]); srv(8, z->z[p]); srv(9, z->nrm[p]);
        uav(0, z->fout[0]); uav(1, z->fout[1]); uav(2, z->mom[c]); run(z->pRT.Get(), gx, gy);
        begin(); C[3] = 0; srv(0, z->fout[0]); srv(1, z->fout[1]); srv(2, z->nrm[c]); srv(3, z->z[c]); uav(0, z->filt[0]); uav(1, z->acc[c]); run(z->pRF.Get(), gx, gy);
        begin(); Cf[4] = 2.0f; Cf[5] = 0.5f;   // clamp sigma scale (ReLAX default 2), anti-lag strength
        srv(0, z->filt[0]); srv(1, z->acc[c]); srv(2, z->mom[c]); srv(3, z->col); srv(4, z->alb); uav(0, z->hist[c]); uav(1, z->filt[1]); run(z->pRC.Get(), gx, gy);
        const int nAt = mode == 5 ? 2 : 5;   // [hybrid] mode 5: 3 a-trous passes (1,2,4) feed the NN
        for (int i = 0; i < nAt; i++) {
            const bool last = mode == 4 && i == 4;
            begin(); C[2] = 1u << i; C[3] = last ? 1u : 0u; Cf[4] = 4.0f; Cf[5] = 64.0f;   // phiL, normal power
            srv(0, z->filt[(i + 1) & 1]); srv(1, z->nrm[c]); srv(2, z->z[c]); srv(3, z->alb); srv(4, z->col); srv(5, z->hist[c]);
            uav(0, last ? z->out : z->filt[i & 1]); run(z->pRA.Get(), gx, gy);
        }
        bts(2);
        if (mode == 5) {   // [hybrid2 2026-12-14] long history (Catmull-Rom) + filtered guided pyramid + MLP 48-32-32-32 blend (17 candidates) + TAA resolve (YCoCg clip)
            static int sLoggedVar = -1; static bool sLoggedFb = false, sLoggedFb2 = false; const int sDump = 0, sNoTaa = 0, sFp32 = 0; int sNo610 = (hybVar == 1) ? 5 : 0;

            ZtTex& D = z->filt[(nAt - 1) & 1];
            begin(); C[3] = hv; Cf[4] = 0.05f; srv(0, z->col); srv(1, z->alb); srv(2, z->nrm[c]); srv(3, z->z[c]); srv(4, z->mv); srv(5, z->acc2[p]); srv(6, z->z[p]); srv(7, z->nrm[p]); srv(8, z->aalb[p]); srv(9, z->acc[c]); Cf[5] = ZtDgK(); uav(0, z->acc2[c]); uav(1, z->aalb[c]); run(z->pN2A.Get(), gx, gy); bts(3);
            Cf[4] = 0;
            if (sDump == 0) {
                UINT cw = rw, ch = rh;
                for (int L = 0; L < 3; L++) {
                    const UINT ow = (cw + 3) / 4, oh = (ch + 3) / 4;
                    begin(); C[0] = ow; C[1] = oh; C[3] = L == 0 ? 0u : 1u; C[6] = cw; C[7] = ch;
                    if (L == 0) { srv(0, D); srv(1, z->nrm[c]); srv(2, z->z[c]); srv(3, z->alb); } else { srv(4, z->pa[L - 1]); srv(5, z->pb[L - 1]); }
                    uav(0, z->pa[L]); uav(1, z->pb[L]); run(z->pNP.Get(), (ow + 7) / 8, (oh + 7) / 8);
                    C[6] = 0; C[7] = 0;
                    begin(); C[2] = 1; C[3] = 0; Cf[4] = 2.0f; srv(0, z->pa[L]); srv(1, z->pb[L]); uav(0, z->pf[L]); run(z->pNL.Get(), (ow + 7) / 8, (oh + 7) / 8);   // [hybrid3] 3 iterations, steps 1,2,4, luminance stop 2,1,0.5
                    begin(); C[2] = 2; C[3] = 1; Cf[4] = 1.0f; srv(0, z->pa[L]); srv(1, z->pb[L]); srv(2, z->pf[L]); uav(0, z->pt[L]); run(z->pNL.Get(), (ow + 7) / 8, (oh + 7) / 8);
                    begin(); C[2] = 4; C[3] = 1; Cf[4] = 0.5f; srv(0, z->pa[L]); srv(1, z->pb[L]); srv(2, z->pt[L]); uav(0, z->pf[L]); run(z->pNL.Get(), (ow + 7) / 8, (oh + 7) / 8); Cf[4] = 0;
                    cw = ow; ch = oh;
                }
                C[0] = rw; C[1] = rh; C[2] = 0; bts(4);
            }
            ID3D12PipelineState* pv = nullptr; if (sDump == 0 && sNo610 >= 1) { if (sNo610 == 1) pv = z->pNF6.Get(); else if (sNo610 <= 5) pv = z->pNF6v[sNo610 - 2].Get(); if (!pv && !sLoggedFb) { sLoggedFb = true; Log("ZT NN: requested SM 6.10 variant %d but its PSO is missing - FALLBACK to HLSL", sNo610); } }
            bool u610 = pv != nullptr; bool u16 = !u610 && z->pNF16 && sFp32 == 0;
            if (u610 && sNo610 >= 2 && !z->wready) {
                const UINT nb = (UINT)sizeof g_zt_nn_wbuf; D3D12_HEAP_PROPERTIES hp{}; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = nb; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                hp.Type = D3D12_HEAP_TYPE_DEFAULT; bool wok = SUCCEEDED(g_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&z->wbuf)));
                hp.Type = D3D12_HEAP_TYPE_UPLOAD; wok = wok && SUCCEEDED(g_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&z->wup)));
                if (wok) { void* mp = nullptr; D3D12_RANGE rr{ 0, 0 }; z->wup->Map(0, &rr, &mp); memcpy(mp, g_zt_nn_wbuf, nb); z->wup->Unmap(0, nullptr); cl->CopyBufferRegion(z->wbuf.Get(), 0, z->wup.Get(), 0, nb); Trans(cl, z->wbuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); if (sNo610 == 5) {
                    ComPtr<ID3D12Device17> d17; ComPtr<ID3D12GraphicsCommandList13> c13; bool cok = SUCCEEDED(g_device.As(&d17)) && SUCCEEDED(cl->QueryInterface(IID_PPV_ARGS(&c13)));
                    if (!cok) Log("ZT NN: ConvertLinearAlgebraMatrix unavailable (Device17/CommandList13 QI failed)");
                    else {
                        D3D12_HEAP_PROPERTIES hp2{}; hp2.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC bd2{}; bd2.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd2.Width = 12288; bd2.Height = 1; bd2.DepthOrArraySize = 1; bd2.MipLevels = 1; bd2.SampleDesc.Count = 1; bd2.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; bd2.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        if (SUCCEEDED(g_device->CreateCommittedResource(&hp2, D3D12_HEAP_FLAG_NONE, &bd2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&z->wopt)))) {
                            D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO ci[3] = {}; const UINT rows[3] = { 32, 32, 32 }, cols[3] = { 48, 32, 32 }, soff[3] = { 0, 3328, 5632 }, doff[3] = { 0, 4096, 8192 }; UINT dsz[3] = {};
                            for (int m = 0; m < 3; m++) {
                                ci[m].DestInfo.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL; ci[m].DestInfo.DestStride = 0; ci[m].DestInfo.NumRows = rows[m]; ci[m].DestInfo.NumColumns = cols[m]; ci[m].DestInfo.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
                                d17->GetLinearAlgebraMatrixConversionDestinationInfo(&ci[m].DestInfo); dsz[m] = ci[m].DestInfo.DestSize;
                                ci[m].SrcInfo.SrcSize = rows[m] * cols[m] * 2; ci[m].SrcInfo.SrcDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16; ci[m].SrcInfo.SrcLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR; ci[m].SrcInfo.SrcStride = cols[m] * 2;
                                ci[m].DataDesc.SrcVA = z->wbuf->GetGPUVirtualAddress() + soff[m]; ci[m].DataDesc.DestVA = z->wopt->GetGPUVirtualAddress() + doff[m];
                            }
                            c13->ConvertLinearAlgebraMatrix(ci, 3);
                            Trans(cl, z->wopt.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                            z->woptOk = true; Log("ZT NN: MUL_OPTIMAL conversion recorded; dest sizes %u / %u / %u bytes (slots of 4096)", dsz[0], dsz[1], dsz[2]);
                        } else Log("ZT NN: optimal weights buffer creation failed");
                    }
                }
                z->wready = true; Log("ZT NN: weights buffer %u bytes uploaded", nb); }
                else { Log("ZT NN: weights buffer creation failed"); }
            } const bool taa = z->pNT && sNoTaa == 0 && sDump == 0;
            if (u610 && sNo610 == 5 && !z->woptOk) { sNo610 = 2; pv = z->pNF6v[0].Get(); u610 = pv != nullptr; u16 = !u610 && z->pNF16 && sFp32 == 0; if (!sLoggedFb2) { sLoggedFb2 = true; Log("ZT NN: MulOptimal weight conversion unavailable - FALLBACK to SM 6.10 cooperative-vector RowMajor (v2)"); } }
    if (sLoggedVar != hybVar) { sLoggedVar = hybVar; Log("ZT hybrid2 NN path: %s, TAA %d (dump %d)", u610 ? (sNo610 == 1 ? "SM 6.10 Wave MMA (v1: weights via groupshared, original)" : sNo610 == 2 ? "SM 6.10 cooperative-vector MultiplyAdd (v2: Thread matrices from buffer, RowMajor)" : sNo610 == 5 ? "SM 6.10 cooperative-vector MultiplyAdd (v5: Thread matrices, MulOptimal layout converted at load)" : sNo610 == 4 ? "SM 6.10 cooperative-vector MLP repeated x4 (v4: MLP cost test)" : "SM 6.10 Wave MMA (v3: A matrices from buffer)") : (u16 ? "HLSL fallback FP16" : "HLSL fallback FP32"), taa ? 1 : 0, sDump); }
            begin(); C[3] = (uint32_t)sDump; srv(0, D); srv(1, z->nrm[c]); srv(2, z->z[c]); srv(3, z->alb); srv(4, z->col); srv(5, z->hist[c]);
            for (int L = 0; L < 3; L++) { srv(6 + 2 * L, z->pa[L]); srv(7 + 2 * L, z->pb[L]); srv(12 + L, z->pf[L]); }
            srv(15, z->acc2[c]); srv(16, z->aalb[c]); Cf[5] = ZtNnK(); uav(0, taa ? z->nno : z->out); if (u610 && sNo610 >= 2 && z->wready) { D3D12_SHADER_RESOURCE_VIEW_DESC wd{}; wd.Format = DXGI_FORMAT_R32_TYPELESS; wd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; wd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; wd.Buffer.NumElements = (UINT)sizeof g_zt_nn_wbuf / 4; wd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW; g_device->CreateShaderResourceView(z->wbuf.Get(), &wd, cpu(base + 17)); if (z->wopt) { wd.Buffer.NumElements = 12288 / 4; g_device->CreateShaderResourceView(z->wopt.Get(), &wd, cpu(base + 18)); } }
            if (u610) { if (sNo610 == 2 || sNo610 == 4 || sNo610 == 5) run(pv, gx, gy); else run(pv, (rw + 15) / 16, (rh + 7) / 8); } else run(u16 ? z->pNF16.Get() : z->pNF.Get(), gx, gy); bts(5);
            if (taa) { begin(); C[3] = hv; Cf[4] = 0.05f; srv(0, z->nno); srv(1, z->taa[p]); srv(2, z->mv); srv(3, z->z[c]); srv(4, z->z[p]); srv(5, z->nrm[c]); srv(6, z->nrm[p]); uav(0, z->out); uav(1, z->taa[c]); run(z->pNT.Get(), gx, gy); Cf[4] = 0; } bts(6);
        }
        C[2] = 0; C[3] = 0; Cf[4] = 0; Cf[5] = 0;
    } else {
        // ---- A-SVGF 3x3 (4p): temporal + 4 a-trous passes, steps 1,2,4,8; last pass remodulates into out
        begin(); C[3] = hv; srv(0, z->col); srv(1, z->nrm[c]); srv(2, z->z[c]); srv(3, z->mv); srv(4, z->hist[p]); srv(5, z->mom[p]); srv(6, z->z[p]); srv(7, z->nrm[p]); srv(8, z->alb);
        uav(0, z->hist[c]); uav(1, z->mom[c]); uav(2, z->filt[0]); run(z->pAT.Get(), gx, gy);
        const int np = 4;
        for (int i = 0; i < np; i++) {
            const bool last = i == np - 1;
            begin(); C[2] = 1u << i; C[3] = last ? 1u : 0u;
            srv(0, z->filt[i & 1]); srv(1, z->nrm[c]); srv(2, z->z[c]); srv(3, z->alb); srv(4, z->col);
            uav(0, last ? z->out : z->filt[(i + 1) & 1]); run(z->pAA.Get(), gx, gy);
        }
        C[2] = 0; C[3] = 0;
    }
    if (g_zb.on) { for (int i = 1; i < 7; i++) if (!(g_zb.mask & (1 << i))) bts(i); cl->ResolveQueryData(g_zb.qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 7, g_zb.rb, 0); g_zb.pending = true; }
    use(z->out, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    z->cur ^= 1; z->histValid = true; z->frames++;
    if (z->frames - z->lastPublish >= 60 || z->frames == 1) {
        z->lastPublish = z->frames; char t[400];
        snprintf(t, sizeof t, "Denoiser: %s | %ux%u | %llu frames | SM6.10: %s", kZtModeName[mode], rw, rh, (unsigned long long)z->frames, g_ztFlr == 1 ? "available" : g_ztFlrWhy.c_str());
        ZtPublish(z, 1, t);
    }
    return z->out.r.Get();
}

