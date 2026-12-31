// [OpenNR Denoiser 2026-12-17] Neural RR denoiser OpenNR Denoiser (7,408 params, portable fp16 weights.bin next to the dll - swap weights without recompiling).
// Path is chosen per device at init: SM 6.10 cooperative vectors (dx::linalg, F16) for the K1A + K2 MLPs when the runtime reports SM 6.10 + LinearAlgebraTier >= 1_0,
// the coop-vec PSOs compile and ID3D12Device17 / ID3D12GraphicsCommandList13 exist; weight matrices are converted ONCE from the row-major fp16 weights.bin into the
// GPU's own MUL_OPTIMAL layout (GetLinearAlgebraMatrixConversionDestinationInfo + ConvertLinearAlgebraMatrix, vendor-agnostic sizes/offsets, 128 B aligned).
// Otherwise (or if anything in that chain fails) the standard HLSL cs_6_0 FP32 path runs. K3 always runs cs_6_0 (faster than coop-vec for its 16-wide layers on B580).
// OpenNR_dlssd.ini [Stub] DenoiserEnabled=1: when the Denoiser is ON the OpenNR Denoiser runs (mode 3).
#include "zt/gen/opennr_denoiser_prep.h"
#include "zt/gen/opennr_denoiser_exph.h"
#include "zt/gen/opennr_denoiser_expr.h"
#include "zt/gen/opennr_denoiser_k1a.h"
#include "zt/gen/opennr_denoiser_k1b.h"
#include "zt/gen/opennr_denoiser_k1c.h"
#include "zt/gen/opennr_denoiser_k1d.h"
#include "zt/gen/opennr_denoiser_k2.h"
#include "zt/gen/opennr_denoiser_k3.h"
#include "zt/gen/opennr_denoiser_k1a_cv.h"
#include "zt/gen/opennr_denoiser_k2_cv.h"
#include "zt/gen/opennr_denoiser_default_weights.h"
static const UINT kKpNW = 7408;   // OpenNR Denoiser: K1A 32-32-32-32-16, K2 32-32-32-16, K3 32-16-16-16 (W row-major [out][in] then bias, per layer)
static const UINT kKpNL = 10, kKpRows[10] = { 32, 32, 32, 16, 32, 32, 16, 16, 16, 16 }, kKpCols[10] = { 32, 32, 32, 32, 32, 32, 32, 32, 16, 16 }, kKpOff[10] = { 0, 1056, 2112, 3168, 3696, 4752, 5808, 6336, 6864, 7136 };
struct KpDen {
    ComPtr<ID3D12RootSignature> rs; ComPtr<ID3D12PipelineState> pPrep, pEH, pER, pA, pB, pC, pD, p2, p3;
    ComPtr<ID3D12DescriptorHeap> heap; UINT inc = 0, ring = 0; ComPtr<ID3D12Resource> wbuf;
    ComPtr<ID3D12PipelineState> pAcv, p2cv; ComPtr<ID3D12Resource> wr, wup, wt, wo; std::vector<uint16_t> wh; UINT woBytes = 0; bool cvAvail = false, cvTried = false, cvReady = false;
    uint32_t w = 0, h = 0; bool histValid = false; int cur = 0; uint64_t frames = 0, lastPublish = 0;
    ZtTex X, alb, nrm[2], vz[2], mv, hl, hist, E, XC, HS, HM, O1[4], ACC, mom[2], len[2], P1R, col[2], OA, OB, RES;
    std::deque<std::pair<uint64_t, ComPtr<ID3D12Resource>>> grave;
};
static const UINT kKpSrv = 19, kKpUav = 8, kKpBlk = 27, kKpHeap = 8184;   // t16 portable fp16 weights (raw), t17 MUL_OPTIMAL offset table, t18 MUL_OPTIMAL matrices
static std::string g_kpWhy = "not loaded";
#include "../../src/opennr_denoiser_weights.h"   // [denoiser] external .onrd weights (models\denoiser\*.onrd)
// [denoiser] Looks for external .onrd weights in <models>\denoiser:
//   1. asks OpenNR.dll (OpenNR_DenoiserWeightsGet), which scans its own data dir
//      (OptiScaler: <plugin>\models\denoiser, Standalone: <game>\OpenNR\models\denoiser);
//   2. if OpenNR.dll is not loaded or has no such export, scans the usual models folders relative to this stub.
// Returns true and fills hv when a valid external file was selected.
static bool KpLoadExternalDenoiser(std::vector<uint16_t>& hv) {
    HMODULE onr = GetModuleHandleW(L"OpenNR.dll");
    if (!onr) {   // Standalone: the plugin DLL is renamed (dxgi.dll / version.dll / winmm.dll); find the module that exports OpenNR_ZtGet
        for (const wchar_t* n : { L"dxgi.dll", L"version.dll", L"winmm.dll" }) {
            HMODULE h = GetModuleHandleW(n);
            if (h && GetProcAddress(h, "OpenNR_ZtGet")) { onr = h; break; }
        }
    }
    if (onr) {
        auto fn = (int (*)(uint16_t*, int))GetProcAddress(onr, "OpenNR_DenoiserWeightsGet");
        if (!fn) {
            static const volatile unsigned char legacyExport[] = { 0x15, 0x1b, 0x19, 0xe3, 0xd0, 0xfd, 0x9f, 0x9a, 0x92, 0x90, 0x6a, 0x42, 0x43, 0x5e, 0x2f, 0x31, 0x1e, 0x08, 0xcb, 0xf8, 0xda };
            const std::string legacyName = OpenNRLegacyDecode(legacyExport, sizeof legacyExport);
            fn = (int (*)(uint16_t*, int))GetProcAddress(onr, legacyName.c_str());
        }
        if (fn) {
            int rc = fn(hv.data(), (int)kKpNW);
            if (rc == (int)kKpNW) { Log("OpenNR Denoiser: using external .onrd weights selected by OpenNR.dll"); return true; }
            return false;   // OpenNR.dll scanned its models\denoiser and found no valid .onrd
        }
    }
    fs::path base(g_dllDir);
    std::error_code ec;
    fs::path od = fs::path(g_set.openNRDll); if (od.is_relative()) od = base / od;
    std::vector<fs::path> dirs = { od.parent_path() / L"models", base / L".." / L"ffx" / L"models", base / L"models",
                                   base / L"OpenNR" / L"models", base / L".." / L"OpenNR" / L"models", base / L".." / L"models" };
    for (auto& d : dirs) {
        auto sel = onr_denoiser::SelectFromModelsDir(fs::weakly_canonical(d, ec).wstring());
        for (auto& r : sel.rejected) Log("OpenNR Denoiser: ignoring invalid external weights %s", r.c_str());
        if (sel.found) { memcpy(hv.data(), sel.weights.data(), kKpNW * 2); Log("OpenNR Denoiser: loaded external weights %ls", sel.path.c_str()); return true; }
    }
    return false;
}
static bool KpLoadWeights(std::vector<float>& wf, std::vector<uint16_t>& hv) {
    std::wstring wb = g_dllDir + L"\\weights.bin";
    hv.assign(kKpNW, 0);
    if (KpLoadExternalDenoiser(hv)) {
        // external .onrd selected
    } else if (FILE* f = _wfopen(wb.c_str(), L"rb")) {
        size_t n = fread(hv.data(), 2, kKpNW, f); char extra; size_t more = fread(&extra, 1, 1, f); fclose(f);
        if (n != kKpNW || more != 0) { g_kpWhy = "external weights.bin size != 14816 B (OpenNR Denoiser)"; return false; }
        Log("OpenNR Denoiser: loaded external weights.bin override (14816 B)");
    } else {
        memcpy(hv.data(), kDefaultDenoiserWeights, kKpNW * sizeof(uint16_t));
        Log("OpenNR Denoiser: using embedded default weights (14816 B)");
    }
    wf.resize(kKpNW);
    for (size_t i = 0; i < kKpNW; i++) {
        uint32_t x = hv[i], s = (x >> 15) & 1, e = (x >> 10) & 31, m = x & 1023; float v;
        if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = NAN; else v = ldexpf((float)(m | 1024), (int)e - 25);
        wf[i] = s ? -v : v;
        if (!std::isfinite(wf[i])) { g_kpWhy = "non-finite weight"; return false; }
    }
    return true;
}
// [sm610guard 2026-12-17] canary for the SM 6.10 guard (zt_denoise.inc): OpenNR Denoiser coop-vec K1A + K2 PSOs compiled on the throw-away test device
static bool KpSm610Canary(ID3D12Device* d) {
    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = kKpSrv; rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = kKpUav;
    D3D12_ROOT_PARAMETER rp[3] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 20; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 1, &rg[0] }; rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = { 1, &rg[1] }; rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rd{ 3, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err; ComPtr<ID3D12RootSignature> rs;
    if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err)) || FAILED(d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs)))) return SUCCEEDED(d->GetDeviceRemovedReason());
    const unsigned char* bc[2] = { g_opennr_denoiser_k1a_cv, g_opennr_denoiser_k2_cv }; const size_t n[2] = { sizeof g_opennr_denoiser_k1a_cv, sizeof g_opennr_denoiser_k2_cv };
    for (int i = 0; i < 2; i++) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bc[i], n[i] }; ComPtr<ID3D12PipelineState> o;
        HRESULT h = ZtPsoRaw(d, &pd, o.GetAddressOf());
        if (h == DXGI_ERROR_DEVICE_REMOVED || FAILED(d->GetDeviceRemovedReason())) return false;
    }
    return true;
}
static const bool g_kpSm610CanaryReg = (g_sm610Canary = KpSm610Canary, true);
static bool KpPso(ComPtr<ID3D12RootSignature>& rs, const unsigned char* bc, size_t n, ComPtr<ID3D12PipelineState>& o) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get(); pd.CS = { bc, n };
    o.Reset(); return SUCCEEDED(ZtPsoSeh(g_device.Get(), &pd, o.GetAddressOf())) && o;
}
static bool KpInit(KpDen* z) {
    std::vector<float> wf; if (!KpLoadWeights(wf, z->wh)) return false;
    D3D12_DESCRIPTOR_RANGE rg[2] = {};
    rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = kKpSrv;
    rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = kKpUav;
    D3D12_ROOT_PARAMETER rp[3] = {};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 20; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 1, &rg[0] }; rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = { 1, &rg[1] }; rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rd{ 3, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) { g_kpWhy = "root signature serialize failed"; return false; }
    if (FAILED(g_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&z->rs)))) { g_kpWhy = "CreateRootSignature failed"; return false; } Sm610RegRs(z->rs.Get(), blob.Get());   // [sm610guard]
    bool ok = KpPso(z->rs, g_opennr_denoiser_prep, sizeof g_opennr_denoiser_prep, z->pPrep) && KpPso(z->rs, g_opennr_denoiser_exph, sizeof g_opennr_denoiser_exph, z->pEH) && KpPso(z->rs, g_opennr_denoiser_expr, sizeof g_opennr_denoiser_expr, z->pER)
        && KpPso(z->rs, g_opennr_denoiser_k1a, sizeof g_opennr_denoiser_k1a, z->pA) && KpPso(z->rs, g_opennr_denoiser_k1b, sizeof g_opennr_denoiser_k1b, z->pB) && KpPso(z->rs, g_opennr_denoiser_k1c, sizeof g_opennr_denoiser_k1c, z->pC)
        && KpPso(z->rs, g_opennr_denoiser_k1d, sizeof g_opennr_denoiser_k1d, z->pD) && KpPso(z->rs, g_opennr_denoiser_k2, sizeof g_opennr_denoiser_k2, z->p2) && KpPso(z->rs, g_opennr_denoiser_k3, sizeof g_opennr_denoiser_k3, z->p3);
    if (!ok) { g_kpWhy = "PSO creation failed"; return false; }
    {   // SM 6.10 cooperative-vector probe on this device (safe on every runtime: unknown feature ids / shader models just fail -> HLSL fallback)
        D3D12_FEATURE_DATA_SHADER_MODEL sm{}; sm.HighestShaderModel = (D3D_SHADER_MODEL)0x6a;
        HRESULT h1 = ZtFeatSeh(g_device.Get(), D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
        struct { UINT tier; } la{ 0 }; HRESULT h2 = ZtFeatSeh(g_device.Get(), (D3D12_FEATURE)77 /*D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT*/, &la, sizeof la);
        ComPtr<ID3D12Device17> d17; char b[512];
        if (FAILED(h1) || (UINT)sm.HighestShaderModel < 0x6a) snprintf(b, sizeof b, "SM 6.10 not supported (hr 0x%08X, highest 0x%02X)", (unsigned)h1, SUCCEEDED(h1) ? (unsigned)sm.HighestShaderModel : 0u);
        else if (FAILED(h2) || la.tier < 0x10) snprintf(b, sizeof b, "LinearAlgebraTier < 1_0 (hr 0x%08X, tier 0x%X)", (unsigned)h2, la.tier);
        else if (FAILED(g_device.As(&d17))) snprintf(b, sizeof b, "ID3D12Device17 unavailable");
        else if (!KpPso(z->rs, g_opennr_denoiser_k1a_cv, sizeof g_opennr_denoiser_k1a_cv, z->pAcv) || !KpPso(z->rs, g_opennr_denoiser_k2_cv, sizeof g_opennr_denoiser_k2_cv, z->p2cv)) snprintf(b, sizeof b, "coop-vec PSO creation failed%s%s", g_sm610Why.empty() ? "" : " - ", g_sm610Why.c_str());   // [sm610guard]
        else { z->cvAvail = true; snprintf(b, sizeof b, "SM 6.10 + LinearAlgebraTier 0x%X, coop-vec PSOs ok", la.tier); }
        Log("OpenNR Denoiser SM 6.10 probe: %s", b);
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kKpHeap, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
    if (FAILED(g_device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&z->heap)))) { g_kpWhy = "descriptor heap failed"; return false; }
    z->inc = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_UPLOAD }; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = kKpNW * 4; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(g_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&z->wbuf)))) { g_kpWhy = "weight buffer failed"; return false; }
    void* m = nullptr; D3D12_RANGE r0{ 0, 0 }; if (FAILED(z->wbuf->Map(0, &r0, &m)) || !m) { g_kpWhy = "weight map failed"; return false; }
    memcpy(m, wf.data(), kKpNW * 4); z->wbuf->Unmap(0, nullptr);
    g_kpWhy = z->cvAvail ? "OpenNR Denoiser, SM 6.10 cooperative vectors available (MUL_OPTIMAL conversion on first frame)" : "OpenNR Denoiser, standard HLSL compute (cs_6_0, FP32 MLP from fp16 weights.bin)";
    return true;
}
static bool KpMk(KpDen* z, ZtTex& t, UINT w, UINT h, DXGI_FORMAT f) {
    if (t.r) z->grave.push_back({ z->frames, t.r });
    t = ZtTex{}; t.fmt = f;
    D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(g_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&t.r)));
}
static bool KpAlloc(KpDen* z, uint32_t w, uint32_t h) {
    const DXGI_FORMAT F4 = DXGI_FORMAT_R32G32B32A32_FLOAT, H4 = DXGI_FORMAT_R16G16B16A16_FLOAT, F2 = DXGI_FORMAT_R32G32_FLOAT, F1 = DXGI_FORMAT_R32_FLOAT;
    bool ok = KpMk(z, z->X, w, h, F4) && KpMk(z, z->alb, w, h, H4) && KpMk(z, z->mv, w, h, F4) && KpMk(z, z->hl, w, h, F1) && KpMk(z, z->XC, w, h, F4) && KpMk(z, z->HS, w, h, F4) && KpMk(z, z->HM, w, h, F4)
        && KpMk(z, z->ACC, w, h, F4) && KpMk(z, z->P1R, w, h, F4) && KpMk(z, z->OA, w, h, F4) && KpMk(z, z->OB, w, h, F4) && KpMk(z, z->RES, w, h, H4);
    for (int i = 0; i < 4 && ok; i++) ok = KpMk(z, z->O1[i], w, h, F4);
    for (int i = 0; i < 2 && ok; i++) ok = KpMk(z, z->nrm[i], w, h, H4) && KpMk(z, z->vz[i], w, h, F1) && KpMk(z, z->mom[i], w, h, F2) && KpMk(z, z->len[i], w, h, F1) && KpMk(z, z->col[i], w, h, F4);
    if (ok && !z->hist.r) ok = KpMk(z, z->hist, 2048, 1, DXGI_FORMAT_R32_UINT) && KpMk(z, z->E, 1, 1, F1);
    z->w = w; z->h = h; z->histValid = false; z->cur = 0;
    return ok;
}
struct KpDenHolder { KpDen* k = nullptr; bool failed = false, logged = false; };
static std::map<Feature*, KpDenHolder> g_kp;
static ID3D12Resource* KpProcess(Feature* f, ID3D12GraphicsCommandList* cl, const NVSDK_NGX_Parameter* P, ID3D12Resource* color, ID3D12Resource* depth, ID3D12Resource* mvRes, uint32_t rw, uint32_t rh) {
    KpDenHolder& H = g_kp[f];
    if (H.failed || !rw || !rh) return nullptr;
    if (!H.k) { auto* z = new KpDen(); if (!KpInit(z)) { H.failed = true; Log("OpenNR Denoiser init failed: %s - classic ZT denoiser used instead", g_kpWhy.c_str()); return nullptr; } H.k = z; Log("OpenNR Denoiser ready: %s", g_kpWhy.c_str()); }
    KpDen* z = H.k;
    if (rw != z->w || rh != z->h) {
        if (!KpAlloc(z, rw, rh)) { H.failed = true; Log("OpenNR Denoiser: texture allocation %ux%u failed", rw, rh); return nullptr; }
        Log("OpenNR Denoiser at %ux%u (history reset)", rw, rh);
    }
    if (GetU(P, "Reset", 0) == 1) z->histValid = false;
    while (!z->grave.empty() && z->grave.front().first + 8 < z->frames) z->grave.pop_front();
    float A = 0, B = 0; uint32_t hasCam = 0, fxBits = 0; float fx = rw * 0.5f;
    { void* v = nullptr; float b[16]; if (GetP(P, "ViewToClipMatrix", &v) && v && SafeRead16(v, b)) { if (fabsf(b[11] - 1.0f) < 1e-3f && fabsf(b[14]) > 1e-9f) { A = b[10]; B = b[14]; hasCam = 1; } if (b[0] > 1e-3f && b[0] < 100.f) fx = b[0] * rw * 0.5f; } }
    memcpy(&fxBits, &fx, 4);
    const bool inv = (f->createFlags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0;
    if (z->cvAvail && !z->cvTried) {   // [OpenNR Denoiser] one-time portable fp16 -> MUL_OPTIMAL conversion, recorded on this command list (any vendor; sizes from the driver)
        z->cvTried = true; const char* why = nullptr;
        ComPtr<ID3D12Device17> d17; ComPtr<ID3D12GraphicsCommandList13> c13;
        auto mkbuf = [&](UINT64 n, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_STATES st, D3D12_RESOURCE_FLAGS fl, ComPtr<ID3D12Resource>& r) { D3D12_HEAP_PROPERTIES hp{ ht }; D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = n; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; bd.Flags = fl; return SUCCEEDED(g_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, st, nullptr, IID_PPV_ARGS(&r))); };
        if (FAILED(g_device.As(&d17)) || FAILED(cl->QueryInterface(IID_PPV_ARGS(&c13)))) why = "ID3D12Device17 / ID3D12GraphicsCommandList13 unavailable";
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO ci[kKpNL] = {}; uint32_t tbl[kKpNL] = {}; UINT64 acc = 0;
        for (UINT l = 0; l < kKpNL && !why; l++) {
            ci[l].DestInfo.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL; ci[l].DestInfo.DestStride = 0; ci[l].DestInfo.NumRows = kKpRows[l]; ci[l].DestInfo.NumColumns = kKpCols[l]; ci[l].DestInfo.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
            d17->GetLinearAlgebraMatrixConversionDestinationInfo(&ci[l].DestInfo);
            if (ci[l].DestInfo.DestSize == 0) { why = "driver reported MUL_OPTIMAL size 0"; break; }
            acc = (acc + 127) & ~127ull; tbl[l] = (uint32_t)acc; acc += ci[l].DestInfo.DestSize;
            ci[l].SrcInfo.SrcSize = kKpRows[l] * kKpCols[l] * 2; ci[l].SrcInfo.SrcDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16; ci[l].SrcInfo.SrcLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR; ci[l].SrcInfo.SrcStride = kKpCols[l] * 2;
        }
        const UINT64 wrBytes = (kKpNW * 2 + 255) & ~255ull; z->woBytes = (UINT)((acc + 255) & ~255ull);
        if (!why && (!mkbuf(wrBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, z->wr) || !mkbuf(wrBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, z->wup)
            || !mkbuf(z->woBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, z->wo) || !mkbuf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, z->wt))) why = "weight buffer allocation failed";
        if (!why) {
            void* m = nullptr; D3D12_RANGE r0{ 0, 0 };
            if (FAILED(z->wup->Map(0, &r0, &m)) || !m) why = "weight upload map failed"; else { memset(m, 0, (size_t)wrBytes); memcpy(m, z->wh.data(), kKpNW * 2); z->wup->Unmap(0, nullptr); }
            m = nullptr; if (!why && (FAILED(z->wt->Map(0, &r0, &m)) || !m)) why = "offset table map failed"; else if (!why) { memset(m, 0, 256); memcpy(m, tbl, sizeof tbl); z->wt->Unmap(0, nullptr); }
        }
        if (!why) {
            cl->CopyBufferRegion(z->wr.Get(), 0, z->wup.Get(), 0, wrBytes);
            Trans(cl, z->wr.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            for (UINT l = 0; l < kKpNL; l++) { ci[l].DataDesc.SrcVA = z->wr->GetGPUVirtualAddress() + UINT64(kKpOff[l]) * 2; ci[l].DataDesc.DestVA = z->wo->GetGPUVirtualAddress() + tbl[l]; }
            c13->ConvertLinearAlgebraMatrix(ci, kKpNL);
            Trans(cl, z->wo.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            z->cvReady = true;
            Log("OpenNR Denoiser: SM 6.10 cooperative vectors ACTIVE (K1A + K2 F16 coop-vec, K3 cs_6_0); MUL_OPTIMAL %u bytes, layer offsets %u %u %u %u %u %u %u %u %u %u", z->woBytes, tbl[0], tbl[1], tbl[2], tbl[3], tbl[4], tbl[5], tbl[6], tbl[7], tbl[8], tbl[9]);
        } else { z->wr.Reset(); z->wup.Reset(); z->wo.Reset(); z->wt.Reset(); Log("OpenNR Denoiser: SM 6.10 path not used (%s) - standard HLSL cs_6_0 FALLBACK", why); }
        g_kpWhy = z->cvReady ? "OpenNR Denoiser, SM 6.10 cooperative vectors (F16, MUL_OPTIMAL) + cs_6_0" : "OpenNR Denoiser, standard HLSL compute (cs_6_0, FP32 MLP from fp16 weights.bin)";
    }
    ID3D12DescriptorHeap* hs[] = { z->heap.Get() };
    cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(z->rs.Get());
    auto cpu = [&](UINT i) { auto hh = z->heap->GetCPUDescriptorHandleForHeapStart(); hh.ptr += SIZE_T(i) * z->inc; return hh; };
    auto gpu = [&](UINT i) { auto hh = z->heap->GetGPUDescriptorHandleForHeapStart(); hh.ptr += UINT64(i) * z->inc; return hh; };
    auto use = [&](ZtTex& t, D3D12_RESOURCE_STATES s) { if (t.st != s) { Trans(cl, t.r.Get(), t.st, s); t.st = s; } };
    UINT base = 0; std::vector<ZtTex*> uavs;
    auto begin = [&]() {
        base = z->ring; z->ring = (z->ring + kKpBlk) % (kKpHeap - kKpBlk); uavs.clear();
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        for (UINT i = 0; i < kKpSrv - 1; i++) g_device->CreateShaderResourceView(nullptr, &sd, cpu(base + i));
        D3D12_SHADER_RESOURCE_VIEW_DESC wd{}; wd.Format = DXGI_FORMAT_R32_FLOAT; wd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; wd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; wd.Buffer.NumElements = kKpNW;
        g_device->CreateShaderResourceView(z->wbuf.Get(), &wd, cpu(base + 15));
        { ID3D12Resource* rr[3] = { z->cvReady ? z->wr.Get() : nullptr, z->cvReady ? z->wt.Get() : nullptr, z->cvReady ? z->wo.Get() : nullptr }; const UINT nb[3] = { ((kKpNW * 2 + 255) & ~255u), 256u, z->woBytes };
          for (int j = 0; j < 3; j++) { D3D12_SHADER_RESOURCE_VIEW_DESC rv{}; rv.Format = DXGI_FORMAT_R32_TYPELESS; rv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; rv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; rv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW; rv.Buffer.NumElements = rr[j] ? nb[j] / 4 : 1; g_device->CreateShaderResourceView(rr[j], &rv, cpu(base + 16 + j)); } }
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = DXGI_FORMAT_R8G8B8A8_UNORM; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        for (UINT i = 0; i < kKpUav; i++) g_device->CreateUnorderedAccessView(nullptr, nullptr, &ud, cpu(base + kKpSrv + i));
    };
    auto srv = [&](UINT slot, ZtTex& t) {
        use(t, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = t.fmt; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 1;
        g_device->CreateShaderResourceView(t.r.Get(), &sd, cpu(base + slot));
    };
    auto uav = [&](UINT slot, ZtTex& t) {
        use(t, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); uavs.push_back(&t);
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = t.fmt; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        g_device->CreateUnorderedAccessView(t.r.Get(), nullptr, &ud, cpu(base + kKpSrv + slot));
    };
    auto gsrv = [&](UINT slot, ID3D12Resource* r, bool depthLike) -> int {
        D3D12_RESOURCE_DESC d{}; if (!r || !SafeDesc(r, &d)) return 0;
        ReadFmt rf = ReadFormat(d.Format); if (depthLike && d.Format == DXGI_FORMAT_R16_TYPELESS) rf.srv = DXGI_FORMAT_R16_UNORM;
        if (rf.srv == DXGI_FORMAT_UNKNOWN || rf.type != 0) return 0;
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = rf.srv; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        g_device->CreateShaderResourceView(r, &sd, cpu(base + slot));
        const bool un = d.Format == DXGI_FORMAT_R10G10B10A2_UNORM || d.Format == DXGI_FORMAT_R10G10B10A2_TYPELESS || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM || d.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        return un ? 2 : 1;
    };
    uint32_t C[20] = {}; float* Cf = (float*)C; C[0] = rw; C[1] = rh;
    auto run = [&](ID3D12PipelineState* pso, UINT gx, UINT gy) {
        cl->SetPipelineState(pso); cl->SetComputeRoot32BitConstants(0, 20, C, 0);
        cl->SetComputeRootDescriptorTable(1, gpu(base)); cl->SetComputeRootDescriptorTable(2, gpu(base + kKpSrv));
        cl->Dispatch(gx, gy, 1);
        std::vector<D3D12_RESOURCE_BARRIER> bs; for (ZtTex* t : uavs) { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b.UAV.pResource = t->r.Get(); bs.push_back(b); }
        if (!bs.empty()) cl->ResourceBarrier((UINT)bs.size(), bs.data());
    };
    const UINT g8x = (rw + 7) / 8, g8y = (rh + 7) / 8, g16x = (rw + 15) / 16, g16y = (rh + 15) / 16;
    const int c = z->cur, p = c ^ 1;
    begin();
    ID3D12Resource* rd = GetRes(P, "DLSS.Input.DiffuseAlbedo"); if (!rd) rd = GetRes(P, "GBuffer.Albedo");
    ID3D12Resource* rsp = GetRes(P, "DLSS.Input.SpecularAlbedo"); ID3D12Resource* rn = GetRes(P, "GBuffer.Normals");
    const int kC = gsrv(0, color, false), kDf = gsrv(1, rd, false), kSp = gsrv(2, rsp, false), kNr = gsrv(3, rn, false), kDp = gsrv(4, depth, true), kMv = gsrv(5, mvRes, false);
    if (!kC) return nullptr;
    const uint32_t gf = ((kDf || kSp) && kNr) ? 1u : 0u;
    uav(0, z->X); uav(1, z->alb); uav(2, z->nrm[c]); uav(3, z->vz[c]); uav(4, z->mv); uav(5, z->hl);
    C[6] = gf; C[7] = fxBits; C[8] = inv ? 1u : 0u; C[9] = kDf ? 1u : 0u; C[10] = kSp ? 1u : 0u; C[11] = (uint32_t)kNr; C[12] = kDp ? 1u : 0u; C[13] = kMv ? 1u : 0u;
    Cf[14] = GetF(P, "MV.Scale.X", 1.0f); Cf[15] = GetF(P, "MV.Scale.Y", 1.0f); Cf[16] = A; Cf[17] = B; C[18] = hasCam;
    run(z->pPrep.Get(), g8x, g8y);
    if (!H.logged) { H.logged = true; Log("OpenNR Denoiser first frame %ux%u: colour=%d diffuse=%d specular=%d normals=%d depth=%d(%s) mv=%d (scale %.3f/%.3f) gbuffer=%u fx=%.1f", rw, rh, kC, kDf, kSp, kNr, kDp, inv ? "0.1/d reverse-Z" : (hasCam ? "camera z" : "0.1/(1-d)"), kMv, Cf[14], Cf[15], gf, fx); }
    begin(); srv(0, z->hl); uav(0, z->hist); run(z->pEH.Get(), (rw + 31) / 32, (rh + 31) / 32);
    begin(); uav(0, z->hist); uav(1, z->E); run(z->pER.Get(), 1, 1);
    C[3] = z->histValid ? 1u : 0u;
    begin(); srv(0, z->X); srv(1, z->alb); srv(2, z->nrm[c]); srv(3, z->vz[c]); srv(4, z->mv); srv(5, z->col[p]); srv(6, z->mom[p]); srv(7, z->len[p]); srv(8, z->vz[p]); srv(9, z->nrm[p]); srv(10, z->E);
    uav(0, z->XC); uav(1, z->HS); uav(2, z->HM); for (int i = 0; i < 4; i++) uav(3 + i, z->O1[i]); run(z->cvReady ? z->pAcv.Get() : z->pA.Get(), g16x, g16y);
    begin(); srv(0, z->XC); srv(1, z->HS); srv(2, z->HM); uav(0, z->ACC); uav(1, z->mom[c]); uav(2, z->len[c]); run(z->pB.Get(), g8x, g8y);
    begin(); srv(0, z->ACC); srv(1, z->vz[c]); srv(2, z->nrm[c]); srv(3, z->O1[0]); srv(4, z->O1[1]); srv(5, z->O1[2]); srv(6, z->O1[3]); srv(10, z->E); uav(0, z->P1R); run(z->pC.Get(), g8x, g8y);
    begin(); srv(0, z->P1R); srv(6, z->O1[3]); srv(10, z->E); uav(0, z->col[c]); uav(1, z->OA); run(z->pD.Get(), g8x, g8y);
    begin(); srv(0, z->OA); srv(1, z->vz[c]); srv(2, z->nrm[c]); srv(3, z->alb); srv(4, z->mom[c]); srv(5, z->len[c]); srv(6, z->XC); srv(10, z->E); uav(0, z->OB); run(z->cvReady ? z->p2cv.Get() : z->p2.Get(), g16x, g16y);
    begin(); srv(0, z->OB); srv(1, z->vz[c]); srv(2, z->nrm[c]); srv(3, z->alb); srv(4, z->mom[c]); srv(5, z->len[c]); srv(6, z->XC); srv(10, z->E); uav(0, z->RES); run(z->p3.Get(), g16x, g16y);
    use(z->RES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    z->cur ^= 1; z->histValid = true; z->frames++;
    if (z->frames - z->lastPublish >= 60 || z->frames == 1) {
        z->lastPublish = z->frames; char t[400];
        snprintf(t, sizeof t, "Denoiser: OpenNR Denoiser (%s) | %ux%u | %llu frames", z->cvReady ? "SM 6.10 coop-vec" : "HLSL cs_6_0", rw, rh, (unsigned long long)z->frames);
        ZtPublish(nullptr, 1, t);
        if (z->frames == 1 || z->frames % 600 == 0) Log("%s", t);
    }
    return z->RES.r.Get();
}
