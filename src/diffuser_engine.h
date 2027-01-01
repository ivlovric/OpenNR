// OpenNR 1-Step Neural Diffuser Pure DX12 .linalg Engine (SM 6.10 LinAlg Matrix + W8A8 + FlashAttn opt12 + async4 + 1080p/720p/540p)
// Zero ONNX, zero PyTorch runtime dependency.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <string>
#include <vector>
#include <functional>
#include "real_gpu_vendor.h"
#include <map>
#include <fstream>
#include "diffuser_style_label.h"
#include "legacy_model_names.h"
#include "focal_plan.h"
#include <sstream>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <cstdlib>

// [taef-skip] One encoder->decoder gated skip declared by the plan line "taef_skip <name> <encIdx> <decIdx> <ch>".
struct DiffuserTaefSkip {
    std::string name;
    uint32_t encIdx = 0, decIdx = 0, ch = 64, div = 1;
    uint32_t gateDecW = 0, gateBias = 0, gateEncW = 0, projW = 0, projB = 0, alpha = 0;
    uint64_t storeOff = 0; // byte offset of the saved encoder feature inside B3
};

struct DiffuserLin { uint32_t buf, wOff, sOff, N, K; uint32_t gsOff = 0; };

static const char* const kDiffuserSm610Required = "Diffuser requires SM 6.10 LinAlg";

struct DiffuserEngine {
    using ComPtrRes = Microsoft::WRL::ComPtr<ID3D12Resource>;
    std::string pkgDir;
    bool useSm610 = false;
    bool useW8A8 = false;
    bool useW4A8 = false;
    bool useColMajW8 = false;
    bool useColVAttn = false;
    uint32_t w4GroupSize = 64u;
    uint32_t flashBQ = 64;
    uint32_t vaeAttnBQ = 32;
    uint32_t cs62Tile = 32;
    uint32_t linTileM = 128;   // SM 6.10 W8A8 tile rows; NVIDIA m32 64x128 fallback uses 64, NVIDIA m32 128x128 BK=64 uses 128
    uint32_t linTileN = 128;   // SM 6.10 W8A8 tile columns
    uint32_t attnI8BQ = 128;   // INT8 flash-attention query block; NVIDIA bq64 winner uses 64
    int curResMode = -1; // -1=uninitialized, 0=1080p, 1=720p, 2=540p, 3=1024x576 (offline parity), 4=480p (854x480), 5=360p (640x360)
    uint32_t W = 1920, H = 1080, Hp = 1088, padTop = 4, latH = 68, latW = 120;
    uint32_t contentW = 1920; // [reslow] logical net width; W is the buffer width, reflect-padded on the right to a multiple of 16 (854 -> 864)
    uint32_t S_TXT = 512, S_IMG = 8160, S_TOT = 16832, DIM = 3072, HEADS = 24;
    int nDouble = 4, nSingle = 10;
    bool useFullVaeEnc = false;
    bool taefDecNorm = false;      // [klein-fidelity] pass normalized x0=nz-v to TAEF2 decoder (taef2_dec_fixed)
    bool refBnNorm = false;        // [klein-fidelity] BN-normalize Full-VAE reference tokens; legacy students were trained without this
    bool useDepthAdapter = true;   // [klein-fidelity] run DepthAdapter residual (false for base Klein / empty ad)
    std::vector<DiffuserTaefSkip> taefSkips; // [taef-skip] empty for packages without gated skips
    bool useHist = false;          // [klein-hist] latent-space history input (cached prev DiT x0 + MV warp + extended x_embedder)
    bool useFocalAttn = false;     // [focal-attn] screen-space focal attention (plan "attn_mode focal")
    uint32_t focalTile = 8u;
    uint32_t focalWins[3][2] = { {24u, 24u}, {48u, 48u}, {96u, 96u} };
    uint32_t focalP = 0u, focalNTiles = 0u;
    FocalPlanOffsets focalOff{};
    ID3D12QueryHeap* attnTsHeap = nullptr;
    uint32_t attnTsSlot = 0u;
    bool hasPrevLat = false;
    bool histInputProvided = false;
    bool forceHistReset = false;
    uint32_t vaeBaseCh = 128u;
    uint32_t mlpHidden = 9216u;
    bool encInt8 = false; // plan "enc_int8 1": INT8 encoder requested (dispatch not wired yet on perf/enc-xmx) // 128 for full_vae (128/256/512/512), 64 for vae_encoder_64 (64/128/256/256)
    bool forceCs62Conv = false;
    uint32_t activeVendorId = 0x8086;
    std::string activeVendorName = "Intel";
    bool usedVendorOverride = false;
    std::string selectedLinCso, selectedConvCso, selectedAttnCso, selectedAttnI8Cso, selectedVaeAttnCso;
    std::string psoLog;
    uint32_t dxgiVendorId = 0;
    uint32_t physVendorId = 0;
    bool physVendorValid = false;
    LinAlgShapeCaps shapeCaps{};

    uint64_t szW0 = 0, szW1 = 0, szWA = 0;
    std::map<std::string, uint32_t> aux, ad, taef, vae;
    std::map<std::string, uint32_t> vaeBytes, taefBytes; // plan byte sizes (shape/dtype inference for the load-time conv repack)
    // [enc-fast 2026-12-25] Intel SM 6.10 FP16 64x16 direct-B conv (conv2d_sm610_fp16_64x16_directb): original weight offset -> packed ColMajor offset in wa
    std::map<uint32_t, uint32_t> encFastOff;
    uint64_t encFastBytes = 0;
    uint32_t encFastCount = 0;
    std::map<std::string, DiffuserLin> lin;

    // .kstyle hot-swap styles (styles/*.kstyle = raw 512x3072 FP16 = 3,145,728 B)
    std::vector<std::string> styleNames;
    std::vector<std::string> stylePaths;
    int curStyleIdx = 0;
    float curStyleStrength = 1.0f;   // [stylestr] strength uploaded with curStyleIdx

    // Host copies of 1080p RoPE & noise_seed0 for instant 2D slicing on resolution switch (21 MB host RAM)
    std::vector<float> origRopeCos, origRopeSin, origNoise;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> rs;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoLin, psoLn, psoQk, psoAttn, psoElem, psoDitIo, psoConv, psoConvC64, psoConvSm610, psoVaeAttn, psoVaeAttnSm610, psoPrePost;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoQuant, psoRepack, psoRepackW4, psoAttn128, psoQuantQkv, psoAttn128I8;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoConvEncFast;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoHistWarp;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoTaefSkip;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoQuantQkvFocal, psoFocalPoolKv, psoAttnFocalI8;
    ComPtrRes focalBuf;
    uint64_t focalBufSz = 0;
    ComPtrRes prevLatBuf, histMvBuf, hasSrcBuf;
    uint64_t prevLatSz = 0;
    void ResetHistory() { hasPrevLat = false; forceHistReset = true; }
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> asyncCa[6];
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> asyncCl[6];
    ComPtrRes w0, w1, wa;
    ComPtrRes b[5]; // Dynamically sized per active resolution (saves ~1.45 GB VRAM at 540p/576p!)
    uint64_t bSzAlloc[5] = { 0, 0, 0, 0, 0 };

    uint32_t OFF_A       = 104u * 1024u * 1024u;
    uint32_t OFF_RGB_IO  = 210u * 1024u * 1024u;
    uint32_t OFF_DEP_IO  = 236u * 1024u * 1024u;
    uint32_t OFF_OUT_IO  = 245u * 1024u * 1024u;
    uint32_t OFF_ADAPTER = 4u << 20;
    uint32_t OFF_B1_MLP  = 104u * 1024u * 1024u;
    uint32_t OFF_AQ      = 112u * 1024u * 1024u;
    uint32_t OFF_ASCALE  = 104u * 1024u * 1024u;

    uint64_t TotalVramBytes() const {
        uint64_t scr = bSzAlloc[0] + bSzAlloc[1] + bSzAlloc[2] + bSzAlloc[3] + bSzAlloc[4];
        return szW0 + szW1 + szWA + encFastBytes + scr;
    }

    static void ScanStyleFiles(const std::string& dir, std::vector<std::string>& outNames, std::vector<std::string>* outPaths = nullptr) {
        outNames.clear();
        if (outPaths) outPaths->clear();
        std::string sdir = dir;
        if (!sdir.empty() && sdir.back() != '\\' && sdir.back() != '/') sdir += "\\";
        sdir += "styles\\";
        WIN32_FIND_DATAA fd{};
        HANDLE fh = FindFirstFileA((sdir + "*.kstyle").c_str(), &fd);
        std::vector<std::pair<std::string, std::string>> found;
        if (fh != INVALID_HANDLE_VALUE) {
            do {
                if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                    std::string fn = fd.cFileName;
                    if (fn.size() > 7) found.push_back({ fn.substr(0, fn.size() - 7), sdir + fn });
                }
            } while (FindNextFileA(fh, &fd));
            FindClose(fh);
        }
        std::sort(found.begin(), found.end());
        bool hasGameFaithful = false;
        for (const auto& kv : found) if (kv.first == "game_faithful") { hasGameFaithful = true; outNames.push_back(kv.first); if (outPaths) outPaths->push_back(kv.second); }
        if (!hasGameFaithful) {
            for (const auto& kv : found) if (kv.first == "default") { outNames.push_back(kv.first); if (outPaths) outPaths->push_back(kv.second); }
        }
        for (const auto& kv : found) if (!IsBaselineStyleName(kv.first)) { outNames.push_back(kv.first); if (outPaths) outPaths->push_back(kv.second); }
    }

    void ComputeScratchLayout(uint32_t nW, uint32_t nHp, uint32_t nSTot, uint64_t outSz[5]) {
        auto align1M = [](uint64_t x) { return ((x + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull)); };
        uint32_t nImg2 = (nSTot > S_TXT) ? (nSTot - S_TXT) : 0u;
        uint64_t vaeSz    = align1M((uint64_t)(useFullVaeEnc ? vaeBaseCh : 64u) * (uint64_t)nHp * (uint64_t)nW * 2ull);
        uint64_t tokSz    = align1M((uint64_t)nSTot * DIM * 2ull);
        uint64_t qkvI8Sz  = (((uint64_t)nSTot * HEADS * 128ull) + 255ull) & ~255ull;
        uint64_t vI8PadSz = (((((uint64_t)nSTot + 31ull) & ~31ull) * HEADS * 128ull) + 255ull) & ~255ull;
        uint64_t qkvScSz  = (((uint64_t)nSTot * HEADS * 4ull) + 255ull) & ~255ull;
        uint64_t attnI8Sz = (nSTot <= 5632u) ? (2ull * qkvI8Sz + vI8PadSz + 3ull * qkvScSz) : 0ull;
        uint64_t focalAttnI8Sz = 0ull;
        if (useFocalAttn) {
            uint64_t sExt = (uint64_t)nSTot + 2ull * (uint64_t)focalP;
            uint64_t fQI8  = (((uint64_t)nSTot * HEADS * 128ull) + 255ull) & ~255ull;
            uint64_t fKVI8 = ((sExt * HEADS * 128ull) + 255ull) & ~255ull;
            uint64_t fQSc  = (((uint64_t)nSTot * HEADS * 4ull) + 255ull) & ~255ull;
            uint64_t fKVSc = ((sExt * HEADS * 4ull) + 255ull) & ~255ull;
            focalAttnI8Sz = fQI8 + 2ull * fKVI8 + fQSc + 2ull * fKVSc;
        }
        const uint64_t mlpH    = (uint64_t)mlpHidden;
        const uint64_t toOutK  = (uint64_t)DIM + mlpH;
        const uint64_t qkvMlpN = 9216ull + 2ull * mlpH;
        uint64_t aqSz     = align1M(std::max<uint64_t>({ (uint64_t)nSTot * DIM, (uint64_t)std::min<uint32_t>(nSTot, 8448u) * toOutK, attnI8Sz, focalAttnI8Sz }));
        uint64_t mlpSz    = align1M((uint64_t)nSTot * mlpH * 2ull);
        uint64_t ffInSz   = align1M((uint64_t)std::min<uint32_t>(nImg2, 5632u) * (2ull * mlpH) * 2ull);
        uint64_t toOutIn  = align1M((uint64_t)std::min<uint32_t>(nSTot, 8448u) * toOutK * 2ull);
        uint64_t ffSwiglu = align1M((uint64_t)std::min<uint32_t>(nImg2, 5632u) * mlpH * 2ull);
        uint64_t qkvImgSz = align1M((uint64_t)std::min<uint32_t>(nImg2, 5504u) * 9216ull * 2ull);
        uint64_t qkvMlpSz = align1M((uint64_t)std::min<uint32_t>(nSTot, 1792u) * qkvMlpN * 2ull);   // s*.qkv_mlp writes [m, 9216+2*mlpH] fp16 (Q|K|V|MLP) at B4[OFF_A]
        uint64_t aGap     = std::max<uint64_t>({ tokSz, qkvImgSz, qkvMlpSz });
        uint64_t b3Base   = std::max<uint64_t>(tokSz, ffSwiglu);
        OFF_ADAPTER = 4u << 20;
        OFF_AQ      = (uint32_t)tokSz;
        OFF_B1_MLP  = (uint32_t)tokSz;
        OFF_ASCALE  = (uint32_t)b3Base;
        OFF_A       = (uint32_t)tokSz;
        OFF_RGB_IO  = (uint32_t)(tokSz + aGap);
        OFF_DEP_IO  = OFF_RGB_IO + (26u << 20);
        OFF_OUT_IO  = OFF_DEP_IO + (9u << 20);
        outSz[0] = std::max<uint64_t>({ vaeSz, tokSz + aqSz, 64ull << 20 });
        outSz[1] = std::max<uint64_t>({ vaeSz, tokSz + mlpSz });
        outSz[2] = std::max<uint64_t>({ vaeSz, tokSz, ffInSz, toOutIn });
        outSz[3] = b3Base + (4ull << 20);
        outSz[4] = (uint64_t)OFF_OUT_IO + (27ull << 20);
        if (!taefSkips.empty()) {
            // [taef-skip] B3[0] holds one gate map during decode; saved encoder features live past every other B3 use.
            uint64_t off = align1M(std::max<uint64_t>(outSz[3], vaeSz));
            for (auto& sk : taefSkips) {
                sk.storeOff = off;
                off += align1M((uint64_t)sk.ch * (uint64_t)(nHp / sk.div) * (uint64_t)(nW / sk.div) * 2ull);
            }
            outSz[3] = off;
        }
    }

    bool AllocScratchForDims(ID3D12Device* dev, uint32_t nW, uint32_t nHp, uint32_t nSTot, bool updateHeap) {
        uint64_t req[5] = {};
        ComputeScratchLayout(nW, nHp, nSTot, req);
        bool same = true;
        uint64_t reqPrevLat = useHist ? (((32ull * (uint64_t)(nHp / 8u) * (uint64_t)(nW / 8u) * 2ull) + 255ull) & ~255ull) : 0ull;
        for (int i = 0; i < 5; i++) if (!b[i] || bSzAlloc[i] != req[i]) same = false;
        if (useHist && (!prevLatBuf || prevLatSz != reqPrevLat)) same = false;
        if (same) return true;
        if (useHist) {
            prevLatBuf.Reset(); prevLatSz = 0; hasPrevLat = false;
            if (reqPrevLat > 0 && !MkBuf(dev, reqPrevLat, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, prevLatBuf)) return false;
            prevLatSz = reqPrevLat;
        }
        for (int i = 0; i < 5; i++) { b[i].Reset(); bSzAlloc[i] = 0; }
        for (int i = 0; i < 5; i++) {
            if (!MkBuf(dev, req[i], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, b[i])) return false;
            bSzAlloc[i] = req[i];
        }
        if (updateHeap && heap) {
            UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            auto ch = heap->GetCPUDescriptorHandleForHeapStart();
            ch.ptr += 4ull * inc; // skip 4 SRVs (w0, w1, wa, focalBuf)
            for (int i = 0; i < 5; i++) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                u.Buffer.NumElements = (UINT)(bSzAlloc[i] / 4); u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
                dev->CreateUnorderedAccessView(b[i].Get(), nullptr, &u, ch); ch.ptr += inc;
            }
        }
        return true;
    }

    static bool ReadFileBin(const std::string& p, std::vector<uint8_t>& out) {
        FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
        _fseeki64(f, 0, SEEK_END); long long s = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
        out.resize((size_t)s); bool ok = fread(out.data(), 1, (size_t)s, f) == (size_t)s; fclose(f); return ok;
    }

    static bool MkBuf(ID3D12Device* dev, uint64_t sz, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtrRes& o) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht;
        D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
        return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &r, st, nullptr, IID_PPV_ARGS(&o)));
    }

    bool Load(ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca, ID3D12GraphicsCommandList* cl,
              ID3D12Fence* fence, uint64_t& fv, HANDLE ev, const std::string& dir, bool wantSm610, std::string& err,
              const std::function<bool()>& isCancelled = {}, bool* cancelledOut = nullptr) {
        pkgDir = dir; if (!pkgDir.empty() && pkgDir.back() != '\\' && pkgDir.back() != '/') pkgDir += "\\";
        if (!wantSm610) { err = kDiffuserSm610Required; return false; }
        useSm610 = wantSm610;
        useW8A8 = false;
        curResMode = -1;
        W = 1920; H = 1080; Hp = 1088; padTop = 4; latH = 68; latW = 120; S_IMG = 8160; S_TOT = 16832; contentW = 1920;

        aux.clear(); ad.clear(); taef.clear(); vae.clear(); lin.clear();
        taefSkips.clear(); psoTaefSkip.Reset();
        vaeBytes.clear(); taefBytes.clear(); encFastOff.clear(); encFastBytes = 0; encFastCount = 0; psoConvEncFast.Reset();
        nDouble = 4; nSingle = 10; useFullVaeEnc = false; taefDecNorm = false; refBnNorm = false; useDepthAdapter = true; vaeBaseCh = 128u; mlpHidden = 9216u;
        std::ifstream pf(pkgDir + "plan_diffuser.txt");
        if (!pf) { err = "plan_diffuser.txt not found in " + pkgDir; return false; }
        std::string line;
        while (std::getline(pf, line)) {
            std::istringstream ss(line); std::string tag; ss >> tag;
            if (tag == "sizes") ss >> szW0 >> szW1 >> szWA;
            else if (tag == "arch") ss >> nDouble >> nSingle;
            else if (tag == "mlp_hidden") ss >> mlpHidden;
            else if (tag == "enc_int8") { int v = 0; ss >> v; encInt8 = (v != 0); }
            else if (tag == "taef_dec_norm") { int v = 0; ss >> v; taefDecNorm = (v != 0); }
            else if (tag == "ref_bn_norm") { int v = 0; ss >> v; refBnNorm = (v != 0); }
            else if (tag == "use_depth_adapter") { int v = 1; ss >> v; useDepthAdapter = (v != 0); }
            else if (tag == "use_hist") { int v = 0; ss >> v; useHist = (v != 0); }
            else if (tag == "attn_mode") { std::string m; ss >> m; useFocalAttn = (m == "focal"); }
            else if (tag == "focal_tile") { ss >> focalTile; }
            else if (tag == "focal_windows") { for (int fi = 0; fi < 3; fi++) ss >> focalWins[fi][0] >> focalWins[fi][1]; }
            else if (tag == "enc_type" || tag == "encoder") { std::string et; ss >> et; if (et == "full_vae") { useFullVaeEnc = true; vaeBaseCh = 128u; } else if (OpenNRLegacyVaeEncoder(et)) { useFullVaeEnc = true; vaeBaseCh = 64u; } else { useFullVaeEnc = false; vaeBaseCh = 64u; } }
            else if (tag == "aux") { std::string n; uint32_t o, s; ss >> n >> o >> s; aux[n] = o; }
            else if (tag == "ad")  { std::string n; uint32_t o, s; ss >> n >> o >> s; ad[n] = o; }
            else if (tag == "vae") { std::string n; uint32_t o, s; ss >> n >> o >> s; vae[n] = o; vaeBytes[n] = s; }
            else if (tag == "taef"){ std::string n; uint32_t o, s; ss >> n >> o >> s; taef[n] = o; taefBytes[n] = s; }
            else if (tag == "taef_skip") { DiffuserTaefSkip sk; ss >> sk.name >> sk.encIdx >> sk.decIdx >> sk.ch; taefSkips.push_back(sk); }
            else if (tag == "lin") { std::string n; DiffuserLin L{}; ss >> n >> L.buf >> L.wOff >> L.sOff >> L.N >> L.K; lin[n] = L; }
        }
        // [2d0s] weights_1 may be empty (size 0) only for a model with zero single blocks (arch <D> 0);
        // a plan that declares single blocks but no weights_1 is still rejected as incomplete/corrupt.
        if (!szW0 || !szWA || lin.empty()) { err = "plan_diffuser.txt incomplete"; return false; }
        if (!szW1 && nSingle != 0) { err = "plan_diffuser.txt incomplete"; return false; }
        if (ad.empty()) useDepthAdapter = false;
        if (!taefSkips.empty() && !BindTaefSkips(err)) return false;
        // Legacy full_vae students were distilled with un-normalized reference tokens. Only packages that
        // opt in (ref_bn_norm, or the base package which sets taef_dec_norm 1) get the BN reference normalization.
        if (!refBnNorm && taefDecNorm) refBnNorm = true;
        // [5d10s 2026-12-24] Block counts come from the plan's "arch <D> <S>" line (default 4D+10S when absent).
        // Check that every block the runtime will record (d0..dD-1, s0..sS-1) exists and that the plan holds no block
        // beyond that count, so a mismatched plan fails at load instead of throwing from lin.at()/aux.at() mid-frame.
        {
            if (nDouble < 1 || nSingle < 0 || nDouble > 64 || nSingle > 64) {  // [2d0s] nSingle == 0 allowed
                err = "plan_diffuser.txt: bad arch " + std::to_string(nDouble) + " " + std::to_string(nSingle); return false;
            }
            if (mlpHidden < 64u || mlpHidden > 16384u || (mlpHidden % 64u) != 0u) {
                err = "plan_diffuser.txt: bad mlp_hidden " + std::to_string(mlpHidden); return false;
            }
            auto blkIdx = [](const std::string& n, char c) -> int {
                if (n.size() < 3 || n[0] != c || !isdigit((unsigned char)n[1])) return -1;
                size_t e = 1; while (e < n.size() && isdigit((unsigned char)n[e])) e++;
                return (e < n.size() && n[e] == '.') ? atoi(n.c_str() + 1) : -1;
            };
            int maxD = -1, maxS = -1;
            for (const auto& kv : lin) { maxD = std::max(maxD, blkIdx(kv.first, 'd')); maxS = std::max(maxS, blkIdx(kv.first, 's')); }
            if (maxD != nDouble - 1 || maxS != nSingle - 1) {
                err = "plan_diffuser.txt: arch " + std::to_string(nDouble) + "D+" + std::to_string(nSingle) + "S but blocks go to d" +
                      std::to_string(maxD) + "/s" + std::to_string(maxS); return false;
            }
            static const char* dReq[] = { "qkv_img", "qkv_txt", "out_img", "out_txt", "ff_in", "ff_out", "ffc_in", "ffc_out" };
            for (int i = 0; i < nDouble; i++) {
                for (const char* r : dReq) {
                    std::string n = "d" + std::to_string(i) + "." + r;
                    if (!lin.count(n)) { err = "plan_diffuser.txt: missing lin " + n; return false; }
                }
                std::string dp = "d" + std::to_string(i) + ".";
                if (lin.at(dp + "ff_in").N != 2u * mlpHidden || lin.at(dp + "ff_out").K != mlpHidden ||
                    lin.at(dp + "ffc_in").N != 2u * mlpHidden || lin.at(dp + "ffc_out").K != mlpHidden) {
                    err = "plan_diffuser.txt: " + dp + " FF dims mismatch mlp_hidden=" + std::to_string(mlpHidden); return false;
                }
            }
            for (int i = 0; i < nDouble; i++) for (const char* r : { "norm_q", "norm_k", "norm_aq", "norm_ak" }) {
                std::string n = "d" + std::to_string(i) + "." + r;
                if (!aux.count(n)) { err = "plan_diffuser.txt: missing aux " + n; return false; }
            }
            for (int i = 0; i < nSingle; i++) {
                std::string p = "s" + std::to_string(i) + ".";
                if (!lin.count(p + "qkv_mlp")) { err = "plan_diffuser.txt: missing lin " + p + "qkv_mlp"; return false; }
                if (!lin.count(p + "to_out")) { err = "plan_diffuser.txt: missing lin " + p + "to_out"; return false; }
                if (lin.at(p + "qkv_mlp").N != 9216u + 2u * mlpHidden || lin.at(p + "to_out").K != DIM + mlpHidden) {
                    err = "plan_diffuser.txt: " + p + " MLP dims mismatch mlp_hidden=" + std::to_string(mlpHidden); return false;
                }
                if (!aux.count(p + "norm_q") || !aux.count(p + "norm_k")) { err = "plan_diffuser.txt: missing aux " + p + "norm_q/k"; return false; }
            }
        }

        D3D12_DESCRIPTOR_RANGE rg[2] = {};
        rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 4; rg[0].BaseShaderRegister = 0; rg[0].OffsetInDescriptorsFromTableStart = 0;
        rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].BaseShaderRegister = 0; rg[1].OffsetInDescriptorsFromTableStart = 4;
        D3D12_ROOT_PARAMETER rp[2] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
        Microsoft::WRL::ComPtr<ID3DBlob> sig, eb;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &eb)) ||
            FAILED(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)))) {
            err = "CreateRootSignature failed"; return false;
        }

        psoLog.clear();
        auto logPso = [&](const std::string& msg) {
            if (!psoLog.empty()) psoLog += " | ";
            psoLog += msg;
        };
        auto checkCancel = [&]() -> bool {
            if (isCancelled && isCancelled()) {
                if (cancelledOut) *cancelledOut = true;
                err = "cancelled";
                return true;
            }
            return false;
        };

        auto mkPsoFile = [&](const std::string& fullPath, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso, std::string* failMsg = nullptr) -> bool {
            if (checkCancel()) return false;
            std::vector<uint8_t> bl;
            if (!ReadFileBin(fullPath, bl)) {
                std::string m = fullPath + ": FILE_NOT_FOUND";
                logPso("PSO FAIL " + m);
                if (failMsg) *failMsg = m;
                return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get();
            pd.CS.pShaderBytecode = bl.data(); pd.CS.BytecodeLength = bl.size();
            HRESULT hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&outPso));
            if (FAILED(hr)) {
                char hb[64];
                snprintf(hb, sizeof(hb), "REJECTED (CreateComputePipelineState hr=0x%08lX)", (unsigned long)hr);
                std::string m = fullPath + ": " + hb;
                Microsoft::WRL::ComPtr<ID3D12InfoQueue> iq;
                if (SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&iq)))) {
                    const UINT64 n = iq->GetNumStoredMessages();
                    for (UINT64 i = 0; i < n && i < 3; ++i) {
                        SIZE_T len = 0;
                        iq->GetMessage(i, nullptr, &len);
                        if (len > 0) {
                            std::vector<uint8_t> mb(len);
                            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(mb.data());
                            if (SUCCEEDED(iq->GetMessage(i, msg, &len)) && msg->pDescription) {
                                m += " [D3D12: ";
                                m += msg->pDescription;
                                m += "]";
                            }
                        }
                    }
                    iq->ClearStoredMessages();
                }
                logPso("PSO FAIL " + m);
                if (failMsg) *failMsg = m;
                return false;
            }
            return true;
        };
        std::string csoOverrideDir;
#ifdef OPENNR_ALLOW_FORCE_VENDOR
        if (const char* ov = getenv("OPENNR_CSO_OVERRIDE_DIR")) {
            csoOverrideDir = ov;
            if (!csoOverrideDir.empty() && csoOverrideDir.back() != '\\' && csoOverrideDir.back() != '/') csoOverrideDir.push_back('\\');
        }
#endif
        auto mkPso = [&](const std::string& sub, const char* name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso, std::string* failMsg = nullptr) -> bool {
            if (!csoOverrideDir.empty() && mkPsoFile(csoOverrideDir + sub + name, outPso, failMsg)) return true;
            return mkPsoFile(pkgDir + sub + name, outPso, failMsg);
        };

        // Query real physical GPU vendor (immune to OptiScaler DXGI spoofing) + LinAlg native shapes
        dxgiVendorId = 0x8086;
        SIZE_T dedVram = 12ull << 30;
        {
            LUID luid = dev->GetAdapterLuid();
            Microsoft::WRL::ComPtr<IDXGIFactory4> fac4;
            Microsoft::WRL::ComPtr<IDXGIAdapter1> ad1;
            if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac4))) &&
                SUCCEEDED(fac4->EnumAdapterByLuid(luid, IID_PPV_ARGS(&ad1)))) {
                DXGI_ADAPTER_DESC1 d{}; if (SUCCEEDED(ad1->GetDesc1(&d))) { dxgiVendorId = d.VendorId; dedVram = d.DedicatedVideoMemory; }
            }
            physVendorValid = QueryPhysicalAdapterVendorByLuid(luid, physVendorId);
        }
        UINT vendorId = ResolveRealGpuVendor(dxgiVendorId, physVendorId, physVendorValid);
#ifdef OPENNR_ALLOW_FORCE_VENDOR
        if (const char* fv = getenv("OPENNR_FORCE_VENDOR")) {
            std::string s(fv);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            if (s == "amd") { vendorId = 0x1002; usedVendorOverride = true; }
            else if (s == "nvidia" || s == "nv") { vendorId = 0x10DE; usedVendorOverride = true; }
            else if (s == "intel") { vendorId = 0x8086; usedVendorOverride = true; }
        }
#endif
        activeVendorId = vendorId;
        activeVendorName = VendorNameFromId(vendorId);
        // NVIDIA winners are chosen from the real physical vendor, never from a spoofed DXGI vendor.
        bool wantNvShaders = (vendorId == 0x10DEu);
#ifdef OPENNR_ALLOW_FORCE_NV_SHADERS
        if (const char* fnv = getenv("OPENNR_DIFFUSER_FORCE_NV")) {
            if (fnv[0] == '1') wantNvShaders = true;
        }
#endif
        {
            char vb[192];
            snprintf(vb, sizeof(vb), "vendor: dxgi=0x%04X(%s) physical=0x%04X(%s,ok=%d) active=0x%04X(%s)",
                     dxgiVendorId, VendorNameFromId(dxgiVendorId),
                     physVendorId, physVendorValid ? VendorNameFromId(physVendorId) : "n/a", (int)physVendorValid,
                     activeVendorId, activeVendorName.c_str());
            logPso(vb);
        }

        if (useSm610) {
            std::string shapeLog;
            shapeCaps = QueryLinAlgShapeCaps(dev, shapeLog);
            if (!shapeLog.empty()) logPso(shapeLog);
        }

        const bool allowLegacyIntel = (getenv("OPENNR_DIFFUSER_LEGACY_XMX") == nullptr);
        const DiffuserShaderPlan plan = SelectDiffuserShaderPlan(vendorId, shapeCaps, allowLegacyIntel);

        // Core cs_6_2 support shaders (always valid on any SM 6.2+ GPU; per-shader fallback from cso\ to cso_cs62\)
        auto mkSupportPso = [&](const char* name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
            std::string fm;
            if (useSm610 && mkPso("cso\\", name, outPso, &fm)) return true;
            if (checkCancel()) return false;
            if (mkPso("cso_cs62\\", name, outPso, &fm)) return true;
            if (!checkCancel()) err = std::string(name) + " failed (" + fm + ")";
            return false;
        };

        // Baseline FP16 linear & flash_attn: fall back per-shader to cso_cs62\ WITHOUT disabling SM 6.10 globally!
        bool baseLinIsSm610 = false;
        bool baseAttnIsSm610 = false;
        if (useSm610 && !plan.preferPortableF16 && mkPso("cso\\", "linear.cso", psoLin)) {
            baseLinIsSm610 = true;
            selectedLinCso = "cso/linear.cso";
        } else {
            if (checkCancel()) return false;
            std::string fm;
            if (!mkPso("cso_cs62\\", "linear.cso", psoLin, &fm)) {
                if (!checkCancel()) err = "linear.cso failed (" + fm + ")";
                return false;
            }
            selectedLinCso = "cso_cs62/linear.cso";
        }
        if (!mkSupportPso("ln_adaln.cso", psoLn) || !mkSupportPso("qknorm_rope.cso", psoQk) ||
            !mkSupportPso("elem_ops.cso", psoElem) || !mkSupportPso("dit_io.cso", psoDitIo) ||
            !mkSupportPso("conv2d.cso", psoConv) || !mkSupportPso("io_prepost.cso", psoPrePost)) {
            return false;
        }
        if (useSm610 && !plan.preferPortableF16 && mkPso("cso\\", "flash_attn.cso", psoAttn)) {
            baseAttnIsSm610 = true;
            selectedAttnCso = "cso/flash_attn.cso";
        } else {
            if (checkCancel()) return false;
            std::string fm;
            if (!mkPso("cso_cs62\\", "flash_attn.cso", psoAttn, &fm)) {
                if (!checkCancel()) err = "flash_attn.cso failed (" + fm + ")";
                return false;
            }
            selectedAttnCso = "cso_cs62/flash_attn.cso";
        }
        // conv2d_c64.cso is an optional M=8 fast path; never fail load if rejected
        if (useSm610 && !plan.preferPortableF16) {
            mkPso("cso\\", "conv2d_c64.cso", psoConvC64);
        }
        if (!taefSkips.empty() && !mkSupportPso("taef_skip.cso", psoTaefSkip)) return false;
        if (useHist) {
            if (!aux.count("x_embedder_hist")) { err = "use_hist=1 but aux x_embedder_hist missing"; return false; }
            if (!mkSupportPso("hist_warp.cso", psoHistWarp)) return false;
            const uint64_t mvBytes  = 2ull * 1920ull * 1080ull * 4ull;
            const uint64_t hasBytes = 1ull * 1920ull * 1080ull * 4ull;
            if (!MkBuf(dev, mvBytes,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, histMvBuf) ||
                !MkBuf(dev, hasBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, hasSrcBuf)) {
                err = "failed to allocate diffuser history MV/has buffers"; return false;
            }
        }

        // Load optimized SM 6.10 shaders with shape-aware portable selection and per-shader fallback
        flashBQ = baseAttnIsSm610 ? 64u : 16u;
        cs62Tile = 32u;
        if (useSm610) {
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pAttnOpt, pAttn128;
            if (!plan.preferPortableF16 && mkPso("cso\\", "flash_attn_opt12.cso", pAttnOpt)) {
                psoAttn = pAttnOpt;
                flashBQ = 256u;
                selectedAttnCso = "flash_attn_opt12.cso";
            }
            // FlashAttn FP16 BQ=128: portable first when M=8 F16 unsupported, else vendor -> generic -> portable
            if (plan.preferPortableF16) {
                if (mkPso("cso\\", "flash_attn_bq128_portable.cso", pAttn128)) { psoAttn128 = pAttn128; selectedAttnCso = "flash_attn_bq128_portable.cso"; }
            } else {
                const char* fa128Name = (vendorId == 0x10DE) ? "flash_attn_bq128_nvidia.cso" :
                                        (vendorId == 0x1002) ? "flash_attn_bq128_amd.cso" : "flash_attn_bq128.cso";
                if (mkPso("cso\\", fa128Name, pAttn128)) { psoAttn128 = pAttn128; selectedAttnCso = fa128Name; }
                else if (mkPso("cso\\", "flash_attn_bq128.cso", pAttn128)) { psoAttn128 = pAttn128; selectedAttnCso = "flash_attn_bq128.cso"; }
                else if (mkPso("cso\\", "flash_attn_bq128_portable.cso", pAttn128)) { psoAttn128 = pAttn128; selectedAttnCso = "flash_attn_bq128_portable.cso"; }
            }
            if (checkCancel()) return false;

            // FlashAttn INT8: Intel colV -> vendor/generic -> portable (I8 16x32x16 Wave32); if all fail, cleanly uses FP16 path
            if (getenv("OPENNR_DIFFUSER_NO_I8KV") == nullptr) {
                Microsoft::WRL::ComPtr<ID3D12PipelineState> pQQ, pAttnI8;
                if (plan.preferIntelFastAttn && !wantNvShaders &&
                    mkPso("cso\\", "quant_qkv_colv.cso", pQQ) &&
                    mkPso("cso\\", "flash_attn_bq64_i8_v4_gsq.cso", pAttnI8)) {
                    psoQuantQkv = pQQ;
                    psoAttn128I8 = pAttnI8;
                    useColVAttn = true;
                    selectedAttnI8Cso = "flash_attn_bq64_i8_v4_gsq.cso";
                } else if (mkPso("cso\\", "quant_qkv.cso", pQQ)) {
                    if (wantNvShaders && mkPso("cso\\", "flash_attn_i8_nv_bq64.cso", pAttnI8)) {
                        psoQuantQkv = pQQ; psoAttn128I8 = pAttnI8; useColVAttn = false;
                        attnI8BQ = 64u;
                        selectedAttnI8Cso = "flash_attn_i8_nv_bq64.cso";
                    } else if (plan.preferPortableI8 || wantNvShaders) {
                        if (mkPso("cso\\", "flash_attn_bq128_i8_portable.cso", pAttnI8)) {
                            psoQuantQkv = pQQ; psoAttn128I8 = pAttnI8; useColVAttn = false; selectedAttnI8Cso = "flash_attn_bq128_i8_portable.cso";
                        }
                    } else {
                        const char* faI8Name = (vendorId == 0x10DE) ? "flash_attn_bq128_i8_nvidia.cso" :
                                               (vendorId == 0x1002) ? "flash_attn_bq128_i8_amd.cso" : "flash_attn_bq128_i8.cso";
                        if (mkPso("cso\\", faI8Name, pAttnI8)) { psoQuantQkv = pQQ; psoAttn128I8 = pAttnI8; useColVAttn = false; selectedAttnI8Cso = faI8Name; }
                        else if (mkPso("cso\\", "flash_attn_bq128_i8.cso", pAttnI8)) { psoQuantQkv = pQQ; psoAttn128I8 = pAttnI8; useColVAttn = false; selectedAttnI8Cso = "flash_attn_bq128_i8.cso"; }
                        else if (mkPso("cso\\", "flash_attn_bq128_i8_portable.cso", pAttnI8)) { psoQuantQkv = pQQ; psoAttn128I8 = pAttnI8; useColVAttn = false; selectedAttnI8Cso = "flash_attn_bq128_i8_portable.cso"; }
                    }
                }
            }
            if (useFocalAttn) {
                std::string fm;
                bool okQ = mkPso("cso\\", "quant_qkv_focal.cso", psoQuantQkvFocal, &fm);
                bool okP = okQ && mkPso("cso\\", "focal_pool_kv.cso", psoFocalPoolKv, &fm);
                bool okA = false;
                std::vector<const char*> focalChoices;
                const char* focalPrimary = PreferredFocalAttnShader(vendorId, wantNvShaders, shapeCaps, plan);
                if (std::strcmp(focalPrimary, "flash_attn_focal_i8_portable.cso") != 0) focalChoices.push_back(focalPrimary);
                focalChoices.push_back("flash_attn_focal_i8_portable.cso");
                if (okP) {
                    for (const char* choice : focalChoices) {
                        if (mkPso("cso\\", choice, psoAttnFocalI8, &fm)) {
                            okA = true; selectedAttnI8Cso = choice;
                            break;
                        }
                    }
                }
                if (!okA) {
                    if (!checkCancel()) err = "focal attention shader load failed (" + fm + ")";
                    return false;
                }
            }
            if (checkCancel()) return false;

            // Conv2D SM 6.10 (VAE + TAEF2): portable first when M=8 F16 unsupported, else vendor -> generic -> portable
            if (plan.preferPortableF16) {
                if (mkPso("cso\\", "conv2d_sm610_portable.cso", psoConvSm610)) selectedConvCso = "conv2d_sm610_portable.cso";
            } else {
                const char* convName = (vendorId == 0x10DE) ? "conv2d_sm610_nvidia.cso" :
                                       (vendorId == 0x1002) ? "conv2d_sm610_amd.cso" : "conv2d_sm610.cso";
                if (mkPso("cso\\", convName, psoConvSm610)) selectedConvCso = convName;
                else if (mkPso("cso\\", "conv2d_sm610.cso", psoConvSm610)) selectedConvCso = "conv2d_sm610.cso";
                else if (mkPso("cso\\", "conv2d_sm610_portable.cso", psoConvSm610)) selectedConvCso = "conv2d_sm610_portable.cso";
            }
            // [enc-fast] lossless FP16 64x16 direct-B conv, Intel + M=8 only
            if (plan.preferIntelFastConv && getenv("OPENNR_DIFFUSER_NO_ENCFAST") == nullptr) {
                if (mkPso("cso\\", "conv2d_sm610_fp16_64x16_directb.cso", psoConvEncFast)) selectedConvCso = "conv2d_sm610_fp16_64x16_directb.cso";
            }
            if (checkCancel()) return false;

            // Full VAE mid_attn SM 6.10
            if (useFullVaeEnc) {
                const bool halfVae = (vaeBaseCh == 64u);
                vaeAttnBQ = (vendorId == 0x8086 && !plan.preferPortableF16) ? 64u : 32u;
                if (plan.preferPortableF16 && !halfVae) {
                    if (mkPso("cso\\", "vae_mid_attn_sm610_portable.cso", psoVaeAttnSm610)) selectedVaeAttnCso = "vae_mid_attn_sm610_portable.cso";
                } else {
                    const char* vaName = halfVae
                        ? ((vendorId == 0x10DE) ? "vae_mid_attn_d256_sm610_nvidia.cso" :
                           (vendorId == 0x1002) ? "vae_mid_attn_d256_sm610_amd.cso" : "vae_mid_attn_d256_sm610.cso")
                        : ((vendorId == 0x10DE) ? "vae_mid_attn_sm610_nvidia.cso" :
                           (vendorId == 0x1002) ? "vae_mid_attn_sm610_amd.cso" : "vae_mid_attn_sm610.cso");
                    const char* vaDef = halfVae ? "vae_mid_attn_d256_sm610.cso" : "vae_mid_attn_sm610.cso";
                    if (mkPso("cso\\", vaName, psoVaeAttnSm610)) selectedVaeAttnCso = vaName;
                    else if (mkPso("cso\\", vaDef, psoVaeAttnSm610)) selectedVaeAttnCso = vaDef;
                    else if (!halfVae && mkPso("cso\\", "vae_mid_attn_sm610_portable.cso", psoVaeAttnSm610)) selectedVaeAttnCso = "vae_mid_attn_sm610_portable.cso";
                }
            }
            if (checkCancel()) return false;

            // Linear W4A8 / W8A8 SM 6.10
            bool allowW4 = (getenv("OPENNR_DIFFUSER_NO_W4A8") == nullptr) && ((getenv("OPENNR_DIFFUSER_W4A8") != nullptr) || (dedVram <= (8ull << 30)));
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pLin4, pQ4, pRep4;
            std::string gotW4;
            if (allowW4 && mkPso("cso\\", "quant_a.cso", pQ4) && mkPso("cso\\", "repack_w4.cso", pRep4)) {
                if (plan.preferPortableI8) {
                    if (mkPso("cso\\", "linear_w4a8_portable.cso", pLin4)) gotW4 = "linear_w4a8_portable.cso";
                } else {
                    const char* lin4Name = (vendorId == 0x10DE) ? "linear_w4a8_nvidia.cso" :
                                           (vendorId == 0x1002) ? "linear_w4a8_amd.cso" : "linear_w4a8.cso";
                    if (mkPso("cso\\", lin4Name, pLin4)) gotW4 = lin4Name;
                    else if (mkPso("cso\\", "linear_w4a8.cso", pLin4)) gotW4 = "linear_w4a8.cso";
                    else if (mkPso("cso\\", "linear_w4a8_portable.cso", pLin4)) gotW4 = "linear_w4a8_portable.cso";
                }
                if (!gotW4.empty()) {
                    psoLin = pLin4; psoQuant = pQ4; psoRepackW4 = pRep4;
                    useW4A8 = true; useW8A8 = true; selectedLinCso = gotW4;
                }
            }
            if (!useW8A8) {
                Microsoft::WRL::ComPtr<ID3D12PipelineState> pLin8, pQ, pRep;
                if (plan.preferIntelFastW8 && !wantNvShaders &&
                    mkPso("cso\\", "linear_w8a8_v3_64x16_colmaj_directb.cso", pLin8) &&
                    mkPso("cso\\", "quant_a.cso", pQ) &&
                    mkPso("cso\\", "repack_w_colmaj.cso", pRep)) {
                    psoLin = pLin8; psoQuant = pQ; psoRepack = pRep;
                    useW8A8 = true; useColMajW8 = true; selectedLinCso = "linear_w8a8_v3_64x16_colmaj_directb.cso";
                } else if (mkPso("cso\\", "quant_a.cso", pQ) && mkPso("cso\\", "repack_w.cso", pRep)) {
                    std::string gotW8;
                    // NVIDIA W8A8 order: m32 128x128 BK=64 single-buffer (Bench 3.2.0 winner), then m32 64x128 double-buffer,
                    // then portable SM 6.10, then the cs_6_2 linear below.
                    // bk64 loads K in steps of 64 and writes 128-wide N tiles without an N tail check.
                    // The 64x128 fallback steps K by 32, but still uses 128-wide N tiles.
                    bool nvBk64Shapes = true, nvDbShapes = true;
                    for (const auto& kvLin : lin) {
                        if ((kvLin.second.N % 128u) != 0u) { nvBk64Shapes = false; nvDbShapes = false; }
                        if ((kvLin.second.K % 64u) != 0u) nvBk64Shapes = false;
                        if ((kvLin.second.K % 32u) != 0u) nvDbShapes = false;
                    }
                    if (wantNvShaders && nvBk64Shapes && mkPso("cso\\", "linear_w8a8_nv_m32_128x128_bk64_sb.cso", pLin8)) {
                        gotW8 = "linear_w8a8_nv_m32_128x128_bk64_sb.cso";
                        linTileM = 128u; linTileN = 128u;
                    } else if (wantNvShaders && nvDbShapes && mkPso("cso\\", "linear_w8a8_nv_m32_64x128_db.cso", pLin8)) {
                        gotW8 = "linear_w8a8_nv_m32_64x128_db.cso";
                        linTileM = 64u; linTileN = 128u;
                    } else if (plan.preferPortableI8 || wantNvShaders) {
                        if (mkPso("cso\\", "linear_w8a8_portable.cso", pLin8)) gotW8 = "linear_w8a8_portable.cso";
                    } else {
                        const char* linName = (vendorId == 0x10DE) ? "linear_w8a8_nvidia.cso" :
                                              (vendorId == 0x1002) ? "linear_w8a8_amd.cso" : "linear_w8a8_final.cso";
                        if (mkPso("cso\\", linName, pLin8)) gotW8 = linName;
                        else if (mkPso("cso\\", "linear_w8a8_final.cso", pLin8)) gotW8 = "linear_w8a8_final.cso";
                        else if (mkPso("cso\\", "linear_w8a8_portable.cso", pLin8)) gotW8 = "linear_w8a8_portable.cso";
                    }
                    if (!gotW8.empty()) {
                        psoLin = pLin8; psoQuant = pQ; psoRepack = pRep;
                        useW8A8 = true; useColMajW8 = false; selectedLinCso = gotW8;
                    }
                }
            }
            // Diffusion must use SM 6.10 matrix kernels; never fall back to cs_6_2 diffusion.
            if (!useW8A8 && !baseLinIsSm610) {
                if (!checkCancel()) err = kDiffuserSm610Required;
                return false;
            }
            // Diffusion uses SM 6.10 linear kernels.
            useSm610 = baseLinIsSm610 || useW8A8;
        } else {
            bool allowW4 = (getenv("OPENNR_DIFFUSER_NO_W4A8") == nullptr) && (getenv("OPENNR_DIFFUSER_W4A8") != nullptr);
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pLin4cs, pQ4, pRep4, pLin64;
            if (allowW4 &&
                mkPso("cso_cs62\\", "linear_w4a8_cs62.cso", pLin4cs) &&
                mkPso("cso\\", "quant_a.cso", pQ4) &&
                mkPso("cso\\", "repack_w4.cso", pRep4)) {
                psoLin = pLin4cs; psoQuant = pQ4; psoRepackW4 = pRep4;
                useW4A8 = true; useW8A8 = true; cs62Tile = 64u; selectedLinCso = "cso_cs62/linear_w4a8_cs62.cso";
            } else if (mkPso("cso_cs62\\", "linear_64x64.cso", pLin64)) {
                psoLin = pLin64; cs62Tile = 64u; selectedLinCso = "cso_cs62/linear_64x64.cso";
            }
        }

        if (useFullVaeEnc) {
            const char* vaCs62 = (vaeBaseCh == 64u) ? "vae_mid_attn_d256.cso" : "vae_mid_attn.cso";
            if (!mkSupportPso(vaCs62, psoVaeAttn)) return false;
        }
        logPso("selected: lin=" + selectedLinCso + " conv=" + (selectedConvCso.empty() ? "cso_cs62/conv2d.cso" : selectedConvCso) +
               " attn=" + selectedAttnCso + (selectedAttnI8Cso.empty() ? "" : (" attn_i8=" + selectedAttnI8Cso)) +
               (selectedVaeAttnCso.empty() ? "" : (" vae_attn=" + selectedVaeAttnCso)));

        // Scan styles/*.kstyle for instant GPU hot-swap
        curStyleIdx = 0;
        ScanStyleFiles(pkgDir, styleNames, &stylePaths);
        // Pre-create 6 async command allocators/lists for zero-stall chunked submission (supports 4D+10S and 5D+20S)
        for (int i = 0; i < 6; i++) {
            if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&asyncCa[i]))) ||
                FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, asyncCa[i].Get(), nullptr, IID_PPV_ARGS(&asyncCl[i])))) {
                err = "async command list creation failed"; return false;
            }
            asyncCl[i]->Close();
        }

        auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
        std::map<std::string, uint32_t> origWOff;
        if (useW4A8) {
            uint64_t off0 = 0, off1 = 0;
            for (auto& kv : lin) {
                auto& L = kv.second;
                origWOff[kv.first] = L.wOff;
                uint64_t w4Sz = align256(((uint64_t)L.N * (uint64_t)L.K) / 2ull);
                uint64_t gsSz = align256((uint64_t)L.N * (uint64_t)(L.K / w4GroupSize));
                uint64_t& cur = (L.buf == 0) ? off0 : off1;
                L.wOff  = (uint32_t)cur;
                L.gsOff = (uint32_t)(cur + w4Sz);
                cur += w4Sz + gsSz;
            }
            szW0 = off0; szW1 = off1;
        }
        // [enc-fast] build the packed ColMajor copies on the CPU before allocating wa (appended after the original aux data)
        std::vector<uint8_t> encFastPacked;
        std::vector<std::pair<uint32_t, uint32_t>> encFastMap; // (orig offset, packed offset relative to append base)
        if (psoConvEncFast && useSm610 && !forceCs62Conv) {
            std::vector<uint8_t> auxHost;
            FILE* fp = nullptr;
            if (fopen_s(&fp, (pkgDir + "weights_aux.bin").c_str(), "rb") == 0 && fp) {
                auxHost.resize((size_t)szWA);
                if (fread(auxHost.data(), 1, auxHost.size(), fp) != auxHost.size()) auxHost.clear();
                fclose(fp);
            }
            const uint64_t base = align256(szWA);
            auto addTensor = [&](uint32_t off, uint32_t bytes, uint32_t Cin, uint32_t Cout, uint32_t kh) {
                if (auxHost.empty() || (Cin % 16u) != 0u || (Cout % 16u) != 0u || Cin == 0u || Cout == 0u) return;
                const uint64_t elems = (uint64_t)Cin * Cout * kh * kh;
                bool f32;
                if (bytes == elems * 2u) f32 = false; else if (bytes == elems * 4u) f32 = true; else return;
                if ((uint64_t)off + bytes > auxHost.size()) return;
                for (const auto& m : encFastMap) if (m.first == off) return;
                std::vector<uint16_t> pk;
                EncFastPack(auxHost.data() + off, f32, Cin, Cout, kh, pk);
                const uint64_t rel = encFastPacked.size();
                if (base + rel + pk.size() * 2u > 0xFFFFFFFFull) return;
                const uint8_t* pb = (const uint8_t*)pk.data();
                encFastPacked.insert(encFastPacked.end(), pb, pb + pk.size() * 2u);
                while (encFastPacked.size() % 256u) encFastPacked.push_back(0u);
                encFastMap.push_back({ off, (uint32_t)rel });
            };
            if (useFullVaeEnc) {
                for (const auto& kv : vae) {
                    uint32_t Cin = 0, Cout = 0, kh = 0;
                    auto bs = vaeBytes.find(kv.first);
                    if (bs == vaeBytes.end()) continue;
                    if (EncFastVaeShape(kv.first, vaeBaseCh, Cin, Cout, kh)) addTensor(kv.second, bs->second, Cin, Cout, kh);
                }
            }
            // TAEF2 decoder (+ TAEF2 encoder when used): FP32 weights, converted to FP16 exactly as the baseline SLM load does.
            // OPENNR_DIFFUSER_ENCFAST_DEC=0 keeps the TAEF2 convs on the baseline kernel (A/B checks).
            const char* decEnv = getenv("OPENNR_DIFFUSER_ENCFAST_DEC");
            if (!(decEnv && decEnv[0] == '0')) {
                for (const auto& kv : taef) {
                    uint32_t Cin = 0, Cout = 0, kh = 0;
                    auto bs = taefBytes.find(kv.first);
                    if (bs == taefBytes.end()) continue;
                    if (EncFastTaefShape(kv.first, Cin, Cout, kh)) addTensor(kv.second, bs->second, Cin, Cout, kh);
                }
            }
            for (auto& m : encFastMap) encFastOff[m.first] = (uint32_t)(base + m.second);
            encFastBytes = encFastPacked.size();
            encFastCount = (uint32_t)encFastMap.size();
            if (getenv("OPENNR_DIFFUSER_ENCFAST_LOG")) printf("[enc-fast] packed %u conv tensors, %.1f MB appended to wa\n", encFastCount, encFastBytes / 1048576.0);
        }
        uint64_t aW0 = align256(szW0), aW1 = align256(szW1), aWA = align256(szWA) + encFastBytes;
        if (szW1 == 0) {  // [2d0s] zero single blocks: no linear weight lives in weights_1; keep a 256 B placeholder buffer + SRV
            for (const auto& kv : lin) if (kv.second.buf != 0) { err = "plan_diffuser.txt: empty weights_1 but lin " + kv.first + " is in buf 1"; return false; }
            aW1 = 256;
        }
        focalBufSz = 256;
        if (!MkBuf(dev, aW0, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, w0) ||
            !MkBuf(dev, aW1, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, w1) ||
            !MkBuf(dev, aWA, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, wa) ||
            !MkBuf(dev, focalBufSz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, focalBuf)) {
            err = "weight buffer allocation failed"; return false;
        }
        // Start with 540p scratch (~555 MB instead of 2,012 MB); SetResolution resizes on demand!
        if (!AllocScratchForDims(dev, 960u, 544u, 4592u, false)) {
            err = "activation scratch allocation failed"; return false;
        }

        // Cache 1080p RoPE & noise_seed0 on CPU for instant 2D slicing on resolution switches
        {
            FILE* fa = nullptr;
            if (fopen_s(&fa, (pkgDir + "weights_aux.bin").c_str(), "rb") == 0 && fa) {
                origRopeCos.resize(16832ull * 128ull);
                origRopeSin.resize(16832ull * 128ull);
                origNoise.resize(128ull * 68ull * 120ull);
                _fseeki64(fa, aux.at("rope_cos"), SEEK_SET);
                fread(origRopeCos.data(), 4, origRopeCos.size(), fa);
                _fseeki64(fa, aux.at("rope_sin"), SEEK_SET);
                fread(origRopeSin.data(), 4, origRopeSin.size(), fa);
                _fseeki64(fa, aux.at("noise_seed0"), SEEK_SET);
                fread(origNoise.data(), 4, origNoise.size(), fa);
                fclose(fa);
            }
        }

        const uint64_t CHUNK = 128ull << 20;
        ComPtrRes up;
        if (!MkBuf(dev, CHUNK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up)) {
            err = "upload chunk buffer failed"; return false;
        }
        auto waitGpu = [&]() -> bool {
            uint64_t v = ++fv;
            if (FAILED(q->Signal(fence, v))) return false;
            if (fence->GetCompletedValue() < v) {
                fence->SetEventOnCompletion(v, ev);
                if (WaitForSingleObject(ev, 120000) != WAIT_OBJECT_0) return false;
            }
            return true;
        };
        auto uploadFile = [&](const std::string& path, ID3D12Resource* dst, uint64_t totalSz) -> bool {
            FILE* fp = nullptr; if (fopen_s(&fp, path.c_str(), "rb") || !fp) return false;
            for (uint64_t off = 0; off < totalSz; off += CHUNK) {
                uint64_t n = std::min<uint64_t>(CHUNK, totalSz - off);
                void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
                if (FAILED(up->Map(0, &rr, &p))) { fclose(fp); return false; }
                size_t rd = fread(p, 1, (size_t)n, fp);
                up->Unmap(0, nullptr);
                if (rd != n) { fclose(fp); return false; }
                cl->CopyBufferRegion(dst, off, up.Get(), 0, n);
                if (FAILED(cl->Close())) { fclose(fp); return false; }
                ID3D12CommandList* l[] = { cl }; q->ExecuteCommandLists(1, l);
                if (!waitGpu()) { fclose(fp); return false; }
                ca->Reset(); cl->Reset(ca, nullptr);
            }
            fclose(fp); return true;
        };
        if (!uploadFile(pkgDir + "weights_aux.bin", wa.Get(), szWA)) {
            err = "weights_aux upload failed"; return false;
        }
        if (encFastBytes) {
            // [enc-fast] append packed weights at align256(szWA); wa is still COPY_DEST here
            const uint64_t dstBase = align256(szWA);
            for (uint64_t off = 0; off < encFastBytes; off += CHUNK) {
                uint64_t n = std::min<uint64_t>(CHUNK, encFastBytes - off);
                void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
                if (FAILED(up->Map(0, &rr, &p))) { err = "enc-fast upload map failed"; return false; }
                memcpy(p, encFastPacked.data() + off, (size_t)n);
                up->Unmap(0, nullptr);
                cl->CopyBufferRegion(wa.Get(), dstBase + off, up.Get(), 0, n);
                if (FAILED(cl->Close())) { err = "enc-fast upload close failed"; return false; }
                ID3D12CommandList* l[] = { cl }; q->ExecuteCommandLists(1, l);
                if (!waitGpu()) { err = "enc-fast upload wait failed"; return false; }
                ca->Reset(); cl->Reset(ca, nullptr);
            }
            std::vector<uint8_t>().swap(encFastPacked);
        }
        if (!useW4A8) {
            if (!uploadFile(pkgDir + "weights_0.bin", w0.Get(), szW0) ||
                !uploadFile(pkgDir + "weights_1.bin", w1.Get(), szW1)) {
                err = "weight upload failed"; return false;
            }
            D3D12_RESOURCE_BARRIER tr[3] = {};
            ID3D12Resource* ws[3] = { w0.Get(), w1.Get(), wa.Get() };
            for (int i = 0; i < 3; i++) {
                tr[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                tr[i].Transition = { ws[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
            }
            if (szW1 == 0) {  // [2d0s] placeholder weights_1 was never copied into, so it is still COMMON
                TransBuf(cl, w1.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            }
            cl->ResourceBarrier(3, tr);
        } else {
            TransBuf(cl, wa.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }

        D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 9, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
        if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) { err = "CreateDescriptorHeap failed"; return false; }
        UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        auto ch = heap->GetCPUDescriptorHandleForHeapStart();
        auto addSrv = [&](ID3D12Resource* r, uint64_t sz) {
            D3D12_SHADER_RESOURCE_VIEW_DESC s{}; s.Format = DXGI_FORMAT_R32_TYPELESS; s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; s.Buffer.NumElements = (UINT)(sz / 4); s.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            dev->CreateShaderResourceView(r, &s, ch); ch.ptr += inc;
        };
        auto addUav = [&](ID3D12Resource* r, uint64_t sz) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            u.Buffer.NumElements = (UINT)(sz / 4); u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            dev->CreateUnorderedAccessView(r, nullptr, &u, ch); ch.ptr += inc;
        };
        addSrv(w0.Get(), aW0); addSrv(w1.Get(), aW1); addSrv(wa.Get(), aWA); addSrv(focalBuf.Get(), focalBufSz);
        for (int i = 0; i < 5; i++) addUav(b[i].Get(), bSzAlloc[i]);

        // Streaming load-time GPU INT8 -> packed INT4 + FP16 group scales (never allocates full 3.68 GB VRAM!)
        if (useW4A8 && psoRepackW4) {
            FILE* fp0 = nullptr; FILE* fp1 = nullptr;
            if (fopen_s(&fp0, (pkgDir + "weights_0.bin").c_str(), "rb") || !fp0 ||
                fopen_s(&fp1, (pkgDir + "weights_1.bin").c_str(), "rb") || !fp1) {
                if (fp0) fclose(fp0); if (fp1) fclose(fp1);
                err = "failed to open weight files for W4A8 repack"; return false;
            }
            for (const auto& kv : lin) {
                const auto& L = kv.second;
                uint64_t origBytes = (uint64_t)L.N * (uint64_t)L.K;
                if (origBytes > CHUNK || origBytes > bSzAlloc[1]) {
                    fclose(fp0); fclose(fp1); err = "layer exceeds staging buffer for W4A8"; return false;
                }
                FILE* fp = (L.buf == 0) ? fp0 : fp1;
                _fseeki64(fp, (int64_t)origWOff.at(kv.first), SEEK_SET);
                void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
                if (FAILED(up->Map(0, &rr, &p))) { fclose(fp0); fclose(fp1); err = "up Map failed"; return false; }
                size_t rd = fread(p, 1, (size_t)origBytes, fp);
                up->Unmap(0, nullptr);
                if (rd != origBytes) { fclose(fp0); fclose(fp1); err = "weight read failed"; return false; }

                cl->CopyBufferRegion(b[1].Get(), 0, up.Get(), 0, origBytes);
                TransBuf(cl, b[1].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                ID3D12DescriptorHeap* hs[] = { heap.Get() };
                cl->SetDescriptorHeaps(1, hs);
                cl->SetComputeRootSignature(rs.Get());
                cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
                uint32_t gsRelOff = L.gsOff - L.wOff;
                uint32_t c[16] = { L.N, L.K, gsRelOff, w4GroupSize, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
                cl->SetPipelineState(psoRepackW4.Get()); SetCB(cl, c);
                cl->Dispatch(L.K / w4GroupSize, (L.N + 127u) / 128u, 1);
                UavBar(cl);

                uint64_t w4Sz = align256(origBytes / 2ull);
                uint64_t gsSz = align256((uint64_t)L.N * (uint64_t)(L.K / w4GroupSize));
                ID3D12Resource* dstW = (L.buf == 0) ? w0.Get() : w1.Get();
                TransBuf(cl, b[0].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cl->CopyBufferRegion(dstW, L.wOff, b[0].Get(), 0, w4Sz + gsSz);
                D3D12_RESOURCE_BARRIER rtr[2] = {};
                rtr[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                rtr[0].Transition = { b[0].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
                rtr[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                rtr[1].Transition = { b[1].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST };
                cl->ResourceBarrier(2, rtr);

                if (FAILED(cl->Close())) { fclose(fp0); fclose(fp1); err = "repack_w4 close failed"; return false; }
                ID3D12CommandList* l[] = { cl }; q->ExecuteCommandLists(1, l);
                if (!waitGpu()) { fclose(fp0); fclose(fp1); err = "repack_w4 wait failed"; return false; }
                ca->Reset(); cl->Reset(ca, nullptr);
            }
            fclose(fp0); fclose(fp1);
            if (szW1 == 0) {  // [2d0s] placeholder weights_1 was never written, so it is still COMMON
                TransBuf(cl, w1.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            }
            D3D12_RESOURCE_BARRIER ftr[3] = {};
            ftr[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            ftr[0].Transition = { w0.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
            ftr[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            ftr[1].Transition = { w1.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
            ftr[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            ftr[2].Transition = { b[1].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
            cl->ResourceBarrier(3, ftr);
            if (FAILED(cl->Close())) { err = "repack_w4 final barrier close failed"; return false; }
            ID3D12CommandList* l[] = { cl }; q->ExecuteCommandLists(1, l);
            if (!waitGpu()) { err = "repack_w4 final barrier wait failed"; return false; }
            ca->Reset(); cl->Reset(ca, nullptr);
        }

        // One-time GPU repack of all linear weights [N][K] -> [N/128][K][128] for W8A8 (~10 ms total)
        if (!useW4A8 && useW8A8 && psoRepack) {
            ID3D12DescriptorHeap* hs[] = { heap.Get() };
            cl->SetDescriptorHeaps(1, hs);
            cl->SetComputeRootSignature(rs.Get());
            cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
            for (const auto& kv : lin) {
                const auto& L = kv.second;
                uint64_t bytes = (uint64_t)L.N * (uint64_t)L.K;
                uint32_t c[16] = { L.N, L.K, L.buf, L.wOff, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
                cl->SetPipelineState(psoRepack.Get()); SetCB(cl, c);
                cl->Dispatch(useColMajW8 ? ((L.K + 31u) / 32u) : ((L.K + 7u) / 8u), (L.N + 127u) / 128u, 1);
                UavBar(cl);
                ID3D12Resource* dstW = (L.buf == 0) ? w0.Get() : w1.Get();
                D3D12_RESOURCE_BARRIER rtr[2] = {};
                rtr[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                rtr[0].Transition = { dstW, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
                rtr[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                rtr[1].Transition = { b[0].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
                cl->ResourceBarrier(2, rtr);
                cl->CopyBufferRegion(dstW, L.wOff, b[0].Get(), 0, bytes);
                rtr[0].Transition = { dstW, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
                rtr[1].Transition = { b[0].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
                cl->ResourceBarrier(2, rtr);
            }
            if (FAILED(cl->Close())) { err = "repack close failed"; return false; }
            ID3D12CommandList* l[] = { cl }; q->ExecuteCommandLists(1, l);
            if (!waitGpu()) { err = "repack wait failed"; return false; }
            ca->Reset(); cl->Reset(ca, nullptr);
        }
        return true;
    }

    // Switch internal diffuser resolution (0=1080p, 1=720p, 2=540p) in <5ms with proper 2D RoPE & noise_seed0 slicing!
    // Expects cl to be open for recording; leaves cl open after waiting.
    // Hot-swap .kstyle text embedding (512 x 3072 FP16 = 3 MB) directly into wa[txt_init] (<0.5 ms, zero DiT reload)
    // [stylestr] IEEE FP16 <-> FP32 (round to nearest even), used only for style strength != 1
    static float HalfToFloat(uint16_t h) {
        const uint32_t s = (uint32_t)(h >> 15) << 31; uint32_t e = (h >> 10) & 31u, m = h & 1023u, f;
        if (e == 0) {
            if (m == 0) f = s;
            else { e = 127 - 15 + 1; while ((m & 1024u) == 0) { m <<= 1; e--; } m &= 1023u; f = s | (e << 23) | (m << 13); }
        } else if (e == 31) f = s | 0x7f800000u | (m << 13);
        else f = s | ((e + 127 - 15) << 23) | (m << 13);
        float r; memcpy(&r, &f, 4); return r;
    }
    static uint16_t FloatToHalf(float v) {
        uint32_t f; memcpy(&f, &v, 4);
        const uint32_t s = (f >> 16) & 0x8000u; int32_t e = (int32_t)((f >> 23) & 0xffu) - 127 + 15; uint32_t m = f & 0x7fffffu;
        if (((f >> 23) & 0xffu) == 0xffu) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0u));
        if (e >= 31) return (uint16_t)(s | 0x7c00u);
        if (e <= 0) {
            if (e < -10) return (uint16_t)s;
            m |= 0x800000u;
            const uint32_t shift = (uint32_t)(14 - e);
            uint32_t hm = m >> shift; const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
            if (rem > half || (rem == half && (hm & 1u))) hm++;
            return (uint16_t)(s | hm);
        }
        uint32_t hm = m >> 13; const uint32_t rem = m & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) { hm++; if (hm == 1024u) { hm = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7c00u); } }
        return (uint16_t)(s | ((uint32_t)e << 10) | hm);
    }
    // [stylestr] txt_init = E_default + s * (E_style - E_default), element-wise on the FP16 .kstyle embedding.
    // s == 1 or the default style: the style file bytes are copied unchanged (bit-identical to the old path).
    static void BlendStyle(std::vector<uint8_t>& style, const std::vector<uint8_t>& def, float s) {
        const size_t n = style.size() / 2;
        for (size_t i = 0; i < n; i++) {
            uint16_t hs, hd; memcpy(&hs, &style[2 * i], 2); memcpy(&hd, &def[2 * i], 2);
            const float d = HalfToFloat(hd);
            const uint16_t o = FloatToHalf(d + s * (HalfToFloat(hs) - d));
            memcpy(&style[2 * i], &o, 2);
        }
    }
    bool SetStyle(int idx, ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca,
                  ID3D12GraphicsCommandList* cl, ID3D12Fence* fence, uint64_t& fv, HANDLE ev, float strength = 1.0f) {
        if (stylePaths.empty()) return true;
        idx = std::clamp(idx, 0, (int)stylePaths.size() - 1);
        strength = std::clamp(strength, 0.0f, 2.0f);
        if (idx == curStyleIdx && strength == curStyleStrength) return true;
        std::vector<uint8_t> raw;
        const size_t expected = (size_t)S_TXT * DIM * 2u;
        if (!ReadFileBin(stylePaths[idx], raw) || raw.size() != expected) return false;
        const bool isDefault = styleNames.size() > (size_t)idx && IsBaselineStyleName(styleNames[idx]);
        if (strength != 1.0f && !isDefault && !styleNames.empty() && IsBaselineStyleName(styleNames[0])) {
            std::vector<uint8_t> def;
            if (ReadFileBin(stylePaths[0], def) && def.size() == expected) BlendStyle(raw, def, strength);
        }
        ComPtrRes up;
        if (!MkBuf(dev, expected, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up)) return false;
        void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
        if (FAILED(up->Map(0, &rr, &p))) return false;
        memcpy(p, raw.data(), expected);
        up->Unmap(0, nullptr);
        D3D12_RESOURCE_BARRIER b0{};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = { wa.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
        cl->ResourceBarrier(1, &b0);
        cl->CopyBufferRegion(wa.Get(), aux.at("txt_init"), up.Get(), 0, expected);
        b0.Transition = { wa.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        cl->ResourceBarrier(1, &b0);
        if (FAILED(cl->Close())) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
        ID3D12CommandList* ls[] = { cl }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; bool ok = SUCCEEDED(q->Signal(fence, v));
        if (ok && fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); ok = WaitForSingleObject(ev, 10000) == WAIT_OBJECT_0; }
        ca->Reset(); cl->Reset(ca, nullptr);
        if (!ok) return false;
        curStyleIdx = idx;
        curStyleStrength = strength;
        return true;
    }

    bool UpdateFocalPlan(ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca,
                         ID3D12GraphicsCommandList* cl, ID3D12Fence* fence, uint64_t& fv, HANDLE ev,
                         uint32_t nLatH, uint32_t nLatW) {
        if (!useFocalAttn) return true;
        FocalPlanData fp = BuildFocalPlan(nLatH, nLatW, S_TXT, focalTile, focalWins);
        focalP      = fp.P;
        focalNTiles = fp.nTiles;
        focalOff    = fp.off;
        uint64_t sz = (uint64_t)fp.blob.size();
        ComPtrRes newBuf, up;
        if (!MkBuf(dev, sz, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, newBuf) ||
            !MkBuf(dev, sz, D3D12_HEAP_TYPE_UPLOAD,  D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up)) {
            return false;
        }
        void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
        if (FAILED(up->Map(0, &rr, &p))) return false;
        memcpy(p, fp.blob.data(), fp.blob.size());
        up->Unmap(0, nullptr);
        cl->CopyBufferRegion(newBuf.Get(), 0, up.Get(), 0, sz);
        TransBuf(cl, newBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (FAILED(cl->Close())) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
        ID3D12CommandList* ls[] = { cl }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; bool ok = SUCCEEDED(q->Signal(fence, v));
        if (ok && fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); ok = WaitForSingleObject(ev, 10000) == WAIT_OBJECT_0; }
        ca->Reset(); cl->Reset(ca, nullptr);
        if (!ok) return false;
        focalBuf = newBuf;
        focalBufSz = sz;
        if (heap) {
            UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            auto ch = heap->GetCPUDescriptorHandleForHeapStart();
            ch.ptr += 3ull * inc; // SRV t3 = focalBuf
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = DXGI_FORMAT_R32_TYPELESS; sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Buffer.NumElements = (UINT)(focalBufSz / 4); sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            dev->CreateShaderResourceView(focalBuf.Get(), &sd, ch);
        }
        return true;
    }

    bool SetResolution(int mode, ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca,
                       ID3D12GraphicsCommandList* cl, ID3D12Fence* fence, uint64_t& fv, HANDLE ev) {
        if (!useSm610) return false;
        mode = std::clamp(mode, 0, 5);
        if (mode == curResMode) return true;
        if (origRopeCos.empty() || origRopeSin.empty() || origNoise.empty()) return false;

        uint32_t nW = 1920, nH = 1080, nHp = 1088, nPadTop = 4, nLatH = 68, nLatW = 120, nCW = 1920;
        if (mode == 1)      { nW = 1280; nH = 720; nHp = 720; nPadTop = 0; nLatH = 45; nLatW = 80; }
        else if (mode == 2) { nW = 960;  nH = 540; nHp = 544; nPadTop = 2; nLatH = 34; nLatW = 60; }
        else if (mode == 3) { nW = 1024; nH = 576; nHp = 576; nPadTop = 0; nLatH = 36; nLatW = 64; }
        else if (mode == 4) { nCW = 854; nW = 864; nH = 480; nHp = 480; nPadTop = 0; nLatH = 30; nLatW = 54; } // 480p: width reflect-padded 854 -> 864
        else if (mode == 5) { nCW = 640; nW = 640; nH = 360; nHp = 368; nPadTop = 4; nLatH = 23; nLatW = 40; } // 360p: height reflect-padded 360 -> 368
        if (mode < 4) nCW = nW;

        const uint32_t nSImg = nLatH * nLatW;
        const uint32_t nSTot = S_TXT + 2u * nSImg;
        const uint64_t szRope = (uint64_t)nSTot * 128ull * 4ull;
        const uint64_t szNz   = 128ull * (uint64_t)nSImg * 4ull;
        const uint64_t totalUp = szRope * 2ull + szNz;

        ComPtrRes up;
        if (!MkBuf(dev, totalUp, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up)) return false;
        void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
        if (FAILED(up->Map(0, &rr, &p))) return false;
        float* dstCos = (float*)p;
        float* dstSin = (float*)((uint8_t*)p + szRope);
        float* dstNz  = (float*)((uint8_t*)p + szRope * 2ull);

        // Text tokens 0..511
        memcpy(dstCos, origRopeCos.data(), S_TXT * 128ull * 4ull);
        memcpy(dstSin, origRopeSin.data(), S_TXT * 128ull * 4ull);
        // 2D-sliced image & ref tokens (source grid is 68 x 120)
        for (uint32_t y = 0; y < nLatH; y++) {
            for (uint32_t x = 0; x < nLatW; x++) {
                size_t srcImg = (size_t)(512u + y * 120u + x) * 128ull;
                size_t dstImg = (size_t)(512u + y * nLatW + x) * 128ull;
                memcpy(dstCos + dstImg, origRopeCos.data() + srcImg, 128ull * 4ull);
                memcpy(dstSin + dstImg, origRopeSin.data() + srcImg, 128ull * 4ull);
                size_t srcRef = (size_t)(512u + 8160u + y * 120u + x) * 128ull;
                size_t dstRef = (size_t)(512u + nSImg + y * nLatW + x) * 128ull;
                memcpy(dstCos + dstRef, origRopeCos.data() + srcRef, 128ull * 4ull);
                memcpy(dstSin + dstRef, origRopeSin.data() + srcRef, 128ull * 4ull);
            }
        }
        // 2D-sliced noise_seed0 [128, latH, latW] from [128, 68, 120]
        for (uint32_t c = 0; c < 128u; c++) {
            for (uint32_t y = 0; y < nLatH; y++) {
                size_t srcRow = ((size_t)c * 68ull + y) * 120ull;
                size_t dstRow = ((size_t)c * nLatH + y) * nLatW;
                memcpy(dstNz + dstRow, origNoise.data() + srcRow, (size_t)nLatW * 4ull);
            }
        }
        up->Unmap(0, nullptr);

        D3D12_RESOURCE_BARRIER b0{};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = { wa.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
        cl->ResourceBarrier(1, &b0);
        cl->CopyBufferRegion(wa.Get(), aux.at("rope_cos"),    up.Get(), 0,             szRope);
        cl->CopyBufferRegion(wa.Get(), aux.at("rope_sin"),    up.Get(), szRope,        szRope);
        cl->CopyBufferRegion(wa.Get(), aux.at("noise_seed0"), up.Get(), szRope * 2ull, szNz);
        b0.Transition = { wa.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        cl->ResourceBarrier(1, &b0);
        if (FAILED(cl->Close())) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
        ID3D12CommandList* ls[] = { cl }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; bool ok = SUCCEEDED(q->Signal(fence, v));
        if (ok && fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); ok = WaitForSingleObject(ev, 10000) == WAIT_OBJECT_0; }
        ca->Reset(); cl->Reset(ca, nullptr);
        if (!ok) return false;

        if (useFocalAttn && !UpdateFocalPlan(dev, q, ca, cl, fence, fv, ev, nLatH, nLatW)) return false;
        if (!AllocScratchForDims(dev, nW, nHp, nSTot, true)) return false;
        W = nW; H = nH; Hp = nHp; padTop = nPadTop; latH = nLatH; latW = nLatW; S_IMG = nSImg; S_TOT = nSTot; contentW = nCW;
        curResMode = mode;
        hasPrevLat = false;
        return true;
    }

    void UavBar(ID3D12GraphicsCommandList* cl) {
        D3D12_RESOURCE_BARRIER u{}; u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cl->ResourceBarrier(1, &u);
    }
    void TransBuf(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER tb{};
        tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
        cl->ResourceBarrier(1, &tb);
    }
    void CopyUavToUav(ID3D12GraphicsCommandList* cl, ID3D12Resource* dst, uint64_t dstOff, ID3D12Resource* src, uint64_t srcOff, uint64_t bytes) {
        D3D12_RESOURCE_BARRIER tb[2] = {};
        tb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb[0].Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
        tb[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb[1].Transition = { dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST };
        cl->ResourceBarrier(2, tb);
        cl->CopyBufferRegion(dst, dstOff, src, srcOff, bytes);
        tb[0].Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        tb[1].Transition = { dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        cl->ResourceBarrier(2, tb);
    }
    void SetCB(ID3D12GraphicsCommandList* cl, const uint32_t c[16]) {
        cl->SetComputeRoot32BitConstants(0, 16, c, 0);
    }

    void RunLinear(ID3D12GraphicsCommandList* cl, const std::string& name, uint32_t M,
                   uint32_t srcBuf, uint32_t srcOff, uint32_t dstBuf, uint32_t dstOff,
                   uint32_t mode = 0, uint32_t gateOff = 0,
                   bool preQuant = false, uint32_t preQOff = 0, uint32_t preQSOff = 0) {
        const auto& L = lin.at(name);
        if (useW8A8) {
            uint32_t qOff = preQuant ? preQOff : OFF_AQ;
            uint32_t sOffA = preQuant ? preQSOff : OFF_ASCALE;
            if (!preQuant) {
                uint32_t cq[16] = { M, L.K, srcBuf, 0, srcOff, OFF_AQ, 3, OFF_ASCALE, 0,0,0,0,0,0,0,0 };
                cl->SetPipelineState(psoQuant.Get()); SetCB(cl, cq);
                cl->Dispatch(M, 1, 1);
                UavBar(cl);
            }
            uint32_t c[16] = { M, L.N, L.K, 0, dstBuf, L.buf, qOff, dstOff, L.wOff, L.sOff, mode, gateOff, L.K, L.N, sOffA, useW4A8 ? L.gsOff : 0u };
            cl->SetPipelineState(psoLin.Get()); SetCB(cl, c);
            uint32_t tileNw = useSm610 ? linTileN : cs62Tile;
            uint32_t tileMw = useSm610 ? linTileM : cs62Tile;
            cl->Dispatch((L.N + tileNw - 1u) / tileNw, (M + tileMw - 1u) / tileMw, 1);
            UavBar(cl);
            return;
        }
        uint32_t c[16] = { M, L.N, L.K, srcBuf, dstBuf, L.buf, srcOff, dstOff, L.wOff, L.sOff, mode, gateOff, L.K, L.N, 0, 0 };
        cl->SetPipelineState(psoLin.Get()); SetCB(cl, c);
        uint32_t tileN = useSm610 ? 128u : cs62Tile;
        uint32_t tileM = useSm610 ? 128u : cs62Tile;
        cl->Dispatch((L.N + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
        UavBar(cl);
    }
    void RunLnAdaln(ID3D12GraphicsCommandList* cl, uint32_t M, uint32_t srcBuf, uint32_t srcOff, uint32_t dstBuf, uint32_t dstOff, uint32_t shiftOff, uint32_t scaleOff,
                    uint32_t qMode = 0, uint32_t qDstBuf = 0, uint32_t qDstOff = 0, uint32_t qScaleOff = 0) {
        uint32_t c[16] = { M, DIM, srcBuf, dstBuf, srcOff, dstOff, shiftOff, scaleOff, qMode, qDstBuf, qDstOff, qScaleOff, 0,0,0,0 };
        cl->SetPipelineState(psoLn.Get()); SetCB(cl, c);
        cl->Dispatch(M, 1, 1); UavBar(cl);
    }
    void RunQkRope(ID3D12GraphicsCommandList* cl, uint32_t S, uint32_t tokOff, uint32_t bufIdx, uint32_t bufOff, uint32_t normOff) {
        uint32_t c[16] = { S, HEADS, tokOff, bufIdx, bufOff, normOff, aux.at("rope_cos"), aux.at("rope_sin"), 0,0,0,0,0,0,0,0 };
        cl->SetPipelineState(psoQk.Get()); SetCB(cl, c);
        cl->Dispatch(S, HEADS, 1); UavBar(cl);
    }
    void RunFlashAttn(ID3D12GraphicsCommandList* cl) {
        if (attnTsHeap) cl->EndQuery(attnTsHeap, D3D12_QUERY_TYPE_TIMESTAMP, attnTsSlot++);
        struct AttnTsGuard { ID3D12GraphicsCommandList* c; ID3D12QueryHeap* h; uint32_t* s; ~AttnTsGuard(){ if (h) c->EndQuery(h, D3D12_QUERY_TYPE_TIMESTAMP, (*s)++); } } _atg{ cl, attnTsHeap, &attnTsSlot };
        if (useFocalAttn && useSm610 && psoAttnFocalI8 && psoQuantQkvFocal && psoFocalPoolKv) {
            uint32_t sExt   = S_TOT + 2u * focalP;
            uint32_t qI8Sz  = ((S_TOT * HEADS * 128u) + 255u) & ~255u;
            uint32_t kvI8Sz = ((sExt  * HEADS * 128u) + 255u) & ~255u;
            uint32_t qScSz  = ((S_TOT * HEADS * 4u)   + 255u) & ~255u;
            uint32_t kvScSz = ((sExt  * HEADS * 4u)   + 255u) & ~255u;
            uint32_t qOff   = OFF_AQ;
            uint32_t kOff   = qOff + qI8Sz;
            uint32_t vOff   = kOff + kvI8Sz;
            uint32_t qScOff = vOff + kvI8Sz;
            uint32_t kScOff = qScOff + qScSz;
            uint32_t vScOff = kScOff + kvScSz;
            uint32_t cq[16] = { S_TOT, HEADS, sExt, qOff, kOff, vOff, qScOff, kScOff, vScOff, 0,0,0,0,0,0,0 };
            cl->SetPipelineState(psoQuantQkvFocal.Get()); SetCB(cl, cq);
            cl->Dispatch(S_TOT, HEADS, 3); UavBar(cl);
            if (focalP > 0u) {
                uint32_t cp[16] = { S_TOT, HEADS, sExt, focalP, S_TXT, S_IMG,
                                    kOff, vOff, kScOff, vScOff,
                                    aux.at("rope_cos"), aux.at("rope_sin"),
                                    focalOff.poolDescOff, focalOff.poolSrcOff,
                                    focalOff.poolRopeCosOff, focalOff.poolRopeSinOff };
                cl->SetPipelineState(psoFocalPoolKv.Get()); SetCB(cl, cp);
                cl->Dispatch(2u * focalP, HEADS, 1); UavBar(cl);
            }
            uint32_t ca[16] = { S_TOT, HEADS, sExt, focalNTiles,
                                qOff, kOff, vOff, 4u,
                                OFF_A, qScOff, kScOff, vScOff,
                                focalOff.tileDescOff, focalOff.qIdxOff, focalOff.kIdxOff, 0u };
            cl->SetPipelineState(psoAttnFocalI8.Get()); SetCB(cl, ca);
            cl->Dispatch(focalNTiles, HEADS, 1); UavBar(cl);
            return;
        }
        if (useSm610 && psoAttn128I8 && psoQuantQkv && S_TOT <= 5632u) {
            uint32_t qkvI8Sz = ((S_TOT * HEADS * 128u) + 255u) & ~255u;
            uint32_t vI8Sz   = useColVAttn ? (((((S_TOT + 31u) & ~31u) * HEADS * 128u) + 255u) & ~255u) : qkvI8Sz;
            uint32_t scSz    = ((S_TOT * HEADS * 4u)   + 255u) & ~255u;
            uint32_t qOff = OFF_AQ;
            uint32_t kOff = qOff + qkvI8Sz;
            uint32_t vOff = kOff + qkvI8Sz;
            uint32_t qScOff = vOff + vI8Sz;
            uint32_t kScOff = qScOff + scSz;
            uint32_t vScOff = kScOff + scSz;
            uint32_t cq[16] = { S_TOT, HEADS, qOff, kOff, vOff, qScOff, kScOff, vScOff, 0,0,0,0,0,0,0,0 };
            cl->SetPipelineState(psoQuantQkv.Get()); SetCB(cl, cq);
            cl->Dispatch(useColVAttn ? ((S_TOT + 31u) / 32u) : S_TOT, HEADS, 3); UavBar(cl);
            uint32_t ca[16] = { S_TOT, HEADS, qOff, kOff, vOff, 4u, OFF_A, qScOff, kScOff, vScOff, 0,0,0,0,0,0 };
            cl->SetPipelineState(psoAttn128I8.Get()); SetCB(cl, ca);
            cl->Dispatch(useColVAttn ? ((S_TOT + 63u) / 64u) : ((S_TOT + attnI8BQ - 1u) / attnI8BQ), HEADS, 1); UavBar(cl);
            return;
        }
        uint32_t c[16] = { S_TOT, HEADS, 2, 3, 4, 4, 0, 0, 0, OFF_A, 0,0,0,0,0,0 };
        if (useSm610 && psoAttn128 && S_TOT <= 5632u) {
            cl->SetPipelineState(psoAttn128.Get()); SetCB(cl, c);
            cl->Dispatch((S_TOT + 127u) / 128u, HEADS, 1); UavBar(cl);
        } else {
            cl->SetPipelineState(psoAttn.Get()); SetCB(cl, c);
            cl->Dispatch((S_TOT + flashBQ - 1) / flashBQ, HEADS, 1); UavBar(cl);
        }
    }
    void RunElem(ID3D12GraphicsCommandList* cl, uint32_t mode, uint32_t M, uint32_t tokOff, uint32_t srcBuf, uint32_t dstBuf, uint32_t srcOff, uint32_t dstOff, uint32_t auxBuf = 0, uint32_t auxOff = 0) {
        uint32_t c[16] = { mode, M, tokOff, srcBuf, dstBuf, srcOff, dstOff, auxBuf, auxOff, mlpHidden, 0,0,0,0,0,0 };
        cl->SetPipelineState(psoElem.Get()); SetCB(cl, c);
        uint32_t mlpHalf = mlpHidden >> 1u;
        uint32_t thr = (mode == 0) ? M * mlpHalf : (mode == 1) ? M * (1536u + mlpHalf) : (mode == 2) ? M * 4608u : (mode == 3) ? M * (4608u + mlpHalf) : M;
        cl->Dispatch((thr + 255) / 256, 1, 1); UavBar(cl);
    }
    // [enc-fast 2026-12-25] Load-time repack of conv weights into the ColMajor layout of conv2d_sm610_fp16_64x16_directb:
    //   packed[ocTile = oc/64][kTile][ocL = oc%64][k 0..15], k contiguous; 3x3: kTile = (ic0/16)*9 + ky*3 + kx; 1x1: kTile = ic0/16.
    //   Source layout [Cout][Cin][kh][kw]. FP16 sources are copied bit-exactly; FP32 sources (TAEF2) are converted with the same
    //   round-to-nearest-even conversion the baseline kernel applies when it loads them into SLM ((float16_t)asfloat(...)).
    static uint16_t EncFastF32ToF16(float f) {
        uint32_t x; memcpy(&x, &f, 4);
        uint32_t sign = (x >> 16) & 0x8000u;
        uint32_t e = (x >> 23) & 0xFFu;
        uint32_t m = x & 0x7FFFFFu;
        if (e == 0xFFu) return (uint16_t)(sign | 0x7C00u | (m ? (0x200u | (m >> 13)) : 0u));
        int32_t he = (int32_t)e - 127 + 15;
        if (he >= 31) return (uint16_t)(sign | 0x7C00u);
        if (he <= 0) {
            if (he < -10) return (uint16_t)sign;
            m |= 0x800000u;
            uint32_t shift = (uint32_t)(14 - he);          // 14..24
            uint32_t half = m >> shift;
            uint32_t rem = m & ((1u << shift) - 1u);
            uint32_t halfway = 1u << (shift - 1u);
            if (rem > halfway || (rem == halfway && (half & 1u))) half++;
            return (uint16_t)(sign | half);
        }
        uint32_t h = ((uint32_t)he << 10) | (m >> 13);
        uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    static void EncFastPack(const uint8_t* src, bool srcF32, uint32_t Cin, uint32_t Cout, uint32_t kh, std::vector<uint16_t>& out) {
        const uint32_t taps = kh * kh;
        const uint32_t ocTiles = (Cout + 63u) / 64u;
        const uint32_t kTiles = (Cin / 16u) * taps;
        out.assign((size_t)ocTiles * kTiles * 64u * 16u, 0u);
        for (uint32_t oc = 0; oc < Cout; oc++) {
            for (uint32_t ic = 0; ic < Cin; ic++) {
                const uint32_t kt0 = (ic / 16u) * taps, kk = ic % 16u;
                for (uint32_t t = 0; t < taps; t++) {
                    const size_t si = ((size_t)oc * Cin + ic) * taps + t;
                    uint16_t v;
                    if (srcF32) { float f; memcpy(&f, src + si * 4u, 4); v = EncFastF32ToF16(f); }
                    else memcpy(&v, src + si * 2u, 2);
                    const size_t di = (((size_t)(oc / 64u) * kTiles + kt0 + t) * 64u + (oc % 64u)) * 16u + kk;
                    out[di] = v;
                }
            }
        }
    }
    // FullVAE encoder conv shapes from the tensor name + vaeBaseCh (B): full_vae B=128 -> 128/256/512, vae_encoder_64 B=64 -> 64/128/256.
    static bool EncFastVaeShape(const std::string& n, uint32_t B, uint32_t& Cin, uint32_t& Cout, uint32_t& kh) {
        auto ends = [&](const char* suf) { size_t l = strlen(suf); return n.size() >= l && n.compare(n.size() - l, l, suf) == 0; };
        if (!ends(".weight")) return false;
        if (n == "quant_conv.weight") { Cin = 64u; Cout = 32u; kh = 1u; return true; }
        if (n == "encoder.conv_out.weight") { Cin = 4u * B; Cout = 64u; kh = 3u; return true; }
        if (n.find("encoder.mid_block.attentions.0.to_") != std::string::npos) { Cin = Cout = 4u * B; kh = 1u; return true; }
        const uint32_t c0 = B, c1 = 2u * B, c2 = 4u * B;
        int blk = -1, ri = -1;
        size_t p = n.find("encoder.down_blocks.");
        if (p == 0 && n.size() > 20) blk = n[20] - '0';
        const bool mid = n.find("encoder.mid_block.resnets.") == 0;
        size_t q = n.find(".resnets.");
        if (q != std::string::npos && q + 9 < n.size()) ri = n[q + 9] - '0';
        if (blk >= 0 && n.find(".downsamplers.0.conv.weight") != std::string::npos) {
            if (blk > 2) return false;
            Cin = Cout = (blk == 0) ? c0 : (blk == 1) ? c1 : c2; kh = 3u; return true;
        }
        if (ri < 0 || !(mid || (blk >= 0 && blk <= 3))) return false;
        uint32_t inC, outC;
        if (mid || blk == 3) { inC = outC = c2; }
        else if (blk == 0) { inC = outC = c0; }
        else if (blk == 1) { outC = c1; inC = (ri == 0) ? c0 : c1; }
        else { outC = c2; inC = (ri == 0) ? c1 : c2; }
        if (n.find(".conv_shortcut.weight") != std::string::npos) { Cin = inC; Cout = outC; kh = 1u; return Cin != Cout; }
        if (n.find(".conv1.weight") != std::string::npos) { Cin = inC; Cout = outC; kh = 3u; return true; }
        if (n.find(".conv2.weight") != std::string::npos) { Cin = Cout = outC; kh = 3u; return true; }
        return false;
    }
    // TAEF2 conv shapes (encoder + decoder) from the tensor name. decoder.19 (Cout=3) and encoder.0 (Cin=3) are not on the SM 6.10 path.
    static bool EncFastTaefShape(const std::string& n, uint32_t& Cin, uint32_t& Cout, uint32_t& kh) {
        if (n.compare(0, 5, "skip.") == 0 && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) { Cin = Cout = 64u; kh = 1u; return true; }
        if (n.compare(0, 8, "decoder.") != 0 && n.compare(0, 8, "encoder.") != 0) return false;
        if (n.size() < 7 || n.compare(n.size() - 7, 7, ".weight") != 0) return false;
        if (n.find(".pool.0.weight") != std::string::npos) { Cin = 64u; Cout = 256u; kh = 1u; return true; }
        if (n.find(".pool.3.weight") != std::string::npos) { Cin = 256u; Cout = 64u; kh = 1u; return true; }
        if (n.find(".conv.") != std::string::npos) { Cin = Cout = 64u; kh = 3u; return true; }
        if (n == "decoder.1.weight") { Cin = 32u; Cout = 64u; kh = 3u; return true; }
        if (n == "decoder.7.weight" || n == "decoder.12.weight" || n == "decoder.17.weight") { Cin = Cout = 64u; kh = 3u; return true; }
        if (n == "encoder.2.weight" || n == "encoder.6.weight" || n == "encoder.10.weight") { Cin = Cout = 64u; kh = 3u; return true; }
        if (n == "encoder.14.weight") { Cin = 64u; Cout = 32u; kh = 3u; return true; }
        return false;
    }

    void RunConv(ID3D12GraphicsCommandList* cl, uint32_t op, uint32_t Cin, uint32_t Cout, uint32_t Hin, uint32_t Win, uint32_t Hout, uint32_t Wout, uint32_t stride,
                 uint32_t srcBuf, uint32_t dstBuf, uint32_t skipBuf, uint32_t flags, uint32_t wOff, uint32_t bOff = 0, uint32_t gnW = 0, uint32_t gnB = 0) {
        uint32_t c[16] = { op, Cin, Cout, Hin, Win, Hout, Wout, stride, srcBuf, dstBuf, skipBuf, flags, wOff, bOff, gnW, gnB };
        auto efIt = (psoConvEncFast && !encFastOff.empty() && (stride == 1u || stride == 2u)) ? encFastOff.find(wOff) : encFastOff.end();
        if (efIt != encFastOff.end() && !forceCs62Conv && useSm610 && (op == 0 || op == 1) && (Cin % 16 == 0) && (Cout % 16 == 0)) {
            // [enc-fast] Intel FP16 64x16 direct-B: stride-1 tile 32x8 (same grid as baseline), stride-2 tile 16x8
            c[12] = efIt->second;
            cl->SetPipelineState(psoConvEncFast.Get()); SetCB(cl, c);
            uint32_t tileWf = (stride == 1u) ? 32u : 16u;
            cl->Dispatch((Wout + tileWf - 1u) / tileWf, (Hout + 7u) / 8u, (Cout + 63u) / 64u);
        } else if (!forceCs62Conv && useSm610 && psoConvSm610 && (op == 0 || op == 1) && (Cin % 16 == 0) && (Cout % 16 == 0)) {
            cl->SetPipelineState(psoConvSm610.Get()); SetCB(cl, c);
            uint32_t tileW = (stride == 1u) ? 32u : 8u;
            cl->Dispatch((Wout + tileW - 1u) / tileW, (Hout + 7u) / 8u, (Cout + 63u) / 64u);
        } else if (!forceCs62Conv && useSm610 && psoConvC64 && op == 0 && stride == 1 && Cin == 64 && Cout == 64 && (Wout % 8 == 0) && ((flags & 16u) == 0) && ((flags & 64u) == 0)) {
            cl->SetPipelineState(psoConvC64.Get()); SetCB(cl, c);
            cl->Dispatch(Wout / 8, (Hout + 7) / 8, 1);
        } else {
            cl->SetPipelineState(psoConv.Get()); SetCB(cl, c);
            if ((op == 4 || op == 5) && ((Hin * Win) % 8u == 0u)) {
                uint32_t nGrp = (op == 4) ? 4u : 32u;
                uint32_t P = (op == 4) ? 32u : 16u;
                uint32_t c1[16] = { 6u, Cin, Cout, Hin, Win, Hout, Wout, nGrp, srcBuf, dstBuf, skipBuf, flags, P, OFF_ASCALE, gnW, gnB };
                SetCB(cl, c1);
                cl->Dispatch(P, nGrp, 1);
                UavBar(cl);
                uint32_t c2[16] = { 7u, Cin, Cout, Hin, Win, Hout, Wout, nGrp, srcBuf, dstBuf, skipBuf, flags, P, OFF_ASCALE, gnW, gnB };
                SetCB(cl, c2);
                cl->Dispatch(((Hin * Win) / 8u + 255u) / 256u, Cin, 1);
            } else if (op == 4) cl->Dispatch(4, 1, 1);
            else if (op == 5) cl->Dispatch(32, 1, 1);
            else cl->Dispatch(((Wout / 2) + 15) / 16, (Hout + 15) / 16, Cout);
        }
        UavBar(cl);
    }

    void RunGn32Stats(ID3D12GraphicsCommandList* cl, uint32_t Cin, uint32_t Hin, uint32_t Win, uint32_t srcBuf, uint32_t gnW, uint32_t gnB) {
        const uint32_t nGrp = 32u, P = 16u;
        cl->SetPipelineState(psoConv.Get());
        uint32_t c1[16] = { 6u, Cin, Cin, Hin, Win, Hin, Win, nGrp, srcBuf, 0, 0, 0, P, OFF_ASCALE, gnW, gnB };
        SetCB(cl, c1);
        cl->Dispatch(P, nGrp, 1);
        UavBar(cl);
        uint32_t c2[16] = { 8u, Cin, Cin, Hin, Win, Hin, Win, nGrp, srcBuf, 0, 0, 0, P, OFF_ASCALE, gnW, gnB };
        SetCB(cl, c2);
        cl->Dispatch(nGrp, 1, 1);
        UavBar(cl);
    }

    void RunVaeResnet(ID3D12GraphicsCommandList* cl, const std::string& pfx, uint32_t Cin, uint32_t Cout, uint32_t H_, uint32_t W_, uint32_t& cur) {
        uint32_t t1 = (cur + 1u) % 3u, t2 = (cur + 2u) % 3u;
        const bool useFuse = (getenv("OPENNR_DIFFUSER_NO_ENCFUSE") == nullptr) && !forceCs62Conv && useSm610 && (((H_ * W_) % 8u) == 0u);
        if (useFuse) {
            const uint32_t gnStatsOff = OFF_ASCALE + 4096u;
            // 1+2. Fused GN32 + SiLU into conv1 3x3 (reads cur -> writes t2)
            RunGn32Stats(cl, Cin, H_, W_, cur, vae.at(pfx + ".norm1.weight"), vae.at(pfx + ".norm1.bias"));
            RunConv(cl, 0, Cin, Cout, H_, W_, H_, W_, 1, cur, t2, 0, 1u | 16u | 64u | 128u, vae.at(pfx + ".conv1.weight"), vae.at(pfx + ".conv1.bias"), gnStatsOff);
            // 3+4. Fused GN32 + SiLU into conv2 3x3 + shortcut/residual
            RunGn32Stats(cl, Cout, H_, W_, t2, vae.at(pfx + ".norm2.weight"), vae.at(pfx + ".norm2.bias"));
            if (Cin != Cout) {
                RunConv(cl, 1, Cin, Cout, H_, W_, H_, W_, 1, cur, t1, 0, 1u | 16u, vae.at(pfx + ".conv_shortcut.weight"), vae.at(pfx + ".conv_shortcut.bias"));
                RunConv(cl, 0, Cout, Cout, H_, W_, H_, W_, 1, t2, cur, t1, 1u | 2u | 16u | 64u | 128u, vae.at(pfx + ".conv2.weight"), vae.at(pfx + ".conv2.bias"), gnStatsOff);
            } else {
                RunConv(cl, 0, Cout, Cout, H_, W_, H_, W_, 1, t2, t1, cur, 1u | 2u | 16u | 64u | 128u, vae.at(pfx + ".conv2.weight"), vae.at(pfx + ".conv2.bias"), gnStatsOff);
                cur = t1;
            }
            return;
        }
        // 1. GN32 + SiLU
        RunConv(cl, 5, Cin, Cin, H_, W_, H_, W_, 1, cur, t1, 0, (2u << 2), 0, 0, vae.at(pfx + ".norm1.weight"), vae.at(pfx + ".norm1.bias"));
        // 2. conv1 3x3 (FP16 W + bias)
        RunConv(cl, 0, Cin, Cout, H_, W_, H_, W_, 1, t1, t2, 0, 1u | 16u, vae.at(pfx + ".conv1.weight"), vae.at(pfx + ".conv1.bias"));
        // 3. GN32 + SiLU
        RunConv(cl, 5, Cout, Cout, H_, W_, H_, W_, 1, t2, t1, 0, (2u << 2), 0, 0, vae.at(pfx + ".norm2.weight"), vae.at(pfx + ".norm2.bias"));
        // 4. conv2 3x3 + shortcut/residual
        if (Cin != Cout) {
            RunConv(cl, 1, Cin, Cout, H_, W_, H_, W_, 1, cur, t2, 0, 1u | 16u, vae.at(pfx + ".conv_shortcut.weight"), vae.at(pfx + ".conv_shortcut.bias"));
            RunConv(cl, 0, Cout, Cout, H_, W_, H_, W_, 1, t1, cur, t2, 1u | 2u | 16u, vae.at(pfx + ".conv2.weight"), vae.at(pfx + ".conv2.bias"));
        } else {
            RunConv(cl, 0, Cout, Cout, H_, W_, H_, W_, 1, t1, t2, cur, 1u | 2u | 16u, vae.at(pfx + ".conv2.weight"), vae.at(pfx + ".conv2.bias"));
            cur = t2;
        }
    }

    void RecordFullVaeEncoder(ID3D12GraphicsCommandList* c) {
        const uint32_t h0 = Hp, w0_ = W, h1 = Hp/2, w1_ = W/2, h2 = Hp/4, w2_ = W/4, h3 = Hp/8, w3_ = W/8;
        const uint32_t c0 = vaeBaseCh, c1 = vaeBaseCh * 2u, c2 = vaeBaseCh * 4u, c3 = vaeBaseCh * 4u;
        // conv_in: 3 -> c0 (3x3, s=1, FP16 W + bias)
        RunConv(c, 0, 3, c0, h0, w0_, h0, w0_, 1, 0, 1, 0, 1u | 16u, vae.at("encoder.conv_in.weight"), vae.at("encoder.conv_in.bias"));
        uint32_t cur = 1;
        // down_blocks.0 (c0, h0 x w0)
        RunVaeResnet(c, "encoder.down_blocks.0.resnets.0", c0, c0, h0, w0_, cur);
        RunVaeResnet(c, "encoder.down_blocks.0.resnets.1", c0, c0, h0, w0_, cur);
        { uint32_t nxt = (cur + 1u) % 3u; RunConv(c, 0, c0, c0, h0, w0_, h1, w1_, 2, cur, nxt, 0, 1u | 16u | 32u, vae.at("encoder.down_blocks.0.downsamplers.0.conv.weight"), vae.at("encoder.down_blocks.0.downsamplers.0.conv.bias")); cur = nxt; }
        // down_blocks.1 (c0 -> c1, h1 x w1)
        RunVaeResnet(c, "encoder.down_blocks.1.resnets.0", c0, c1, h1, w1_, cur);
        RunVaeResnet(c, "encoder.down_blocks.1.resnets.1", c1, c1, h1, w1_, cur);
        { uint32_t nxt = (cur + 1u) % 3u; RunConv(c, 0, c1, c1, h1, w1_, h2, w2_, 2, cur, nxt, 0, 1u | 16u | 32u, vae.at("encoder.down_blocks.1.downsamplers.0.conv.weight"), vae.at("encoder.down_blocks.1.downsamplers.0.conv.bias")); cur = nxt; }
        // down_blocks.2 (c1 -> c2, h2 x w2)
        RunVaeResnet(c, "encoder.down_blocks.2.resnets.0", c1, c2, h2, w2_, cur);
        RunVaeResnet(c, "encoder.down_blocks.2.resnets.1", c2, c2, h2, w2_, cur);
        { uint32_t nxt = (cur + 1u) % 3u; RunConv(c, 0, c2, c2, h2, w2_, h3, w3_, 2, cur, nxt, 0, 1u | 16u | 32u, vae.at("encoder.down_blocks.2.downsamplers.0.conv.weight"), vae.at("encoder.down_blocks.2.downsamplers.0.conv.bias")); cur = nxt; }
        // down_blocks.3 (c3, h3 x w3, no downsample)
        RunVaeResnet(c, "encoder.down_blocks.3.resnets.0", c3, c3, h3, w3_, cur);
        RunVaeResnet(c, "encoder.down_blocks.3.resnets.1", c3, c3, h3, w3_, cur);
        // mid_block.resnets.0
        RunVaeResnet(c, "encoder.mid_block.resnets.0", c3, c3, h3, w3_, cur);
        // mid_block.attentions.0 (single-head self-attention at h3 x w3, D=c3)
        if (cur != 0u) { CopyUavToUav(c, b[0].Get(), 0, b[cur].Get(), 0, (uint64_t)c3 * h3 * w3_ * 2ull); cur = 0u; }
        RunConv(c, 5, c3, c3, h3, w3_, h3, w3_, 1, 0, 4, 0, 0, 0, 0, vae.at("encoder.mid_block.attentions.0.group_norm.weight"), vae.at("encoder.mid_block.attentions.0.group_norm.bias"));
        RunConv(c, 1, c3, c3, h3, w3_, h3, w3_, 1, 4, 1, 0, 1u | 16u, vae.at("encoder.mid_block.attentions.0.to_q.weight"), vae.at("encoder.mid_block.attentions.0.to_q.bias"));
        RunConv(c, 1, c3, c3, h3, w3_, h3, w3_, 1, 4, 2, 0, 1u | 16u, vae.at("encoder.mid_block.attentions.0.to_k.weight"), vae.at("encoder.mid_block.attentions.0.to_k.bias"));
        RunConv(c, 1, c3, c3, h3, w3_, h3, w3_, 1, 4, 3, 0, 1u | 16u, vae.at("encoder.mid_block.attentions.0.to_v.weight"), vae.at("encoder.mid_block.attentions.0.to_v.bias"));
        {
            uint32_t N = h3 * w3_;
            uint32_t ca[16] = { N, c3, 1u, 2u, 3u, 4u, 0,0, 0,0,0,0, 0,0,0,0 };
            if (!forceCs62Conv && useSm610 && psoVaeAttnSm610) {
                c->SetPipelineState(psoVaeAttnSm610.Get()); SetCB(c, ca);
                c->Dispatch((N + vaeAttnBQ - 1u) / vaeAttnBQ, 1, 1); UavBar(c);
            } else {
                c->SetPipelineState(psoVaeAttn.Get()); SetCB(c, ca);
                c->Dispatch((N + 15u) / 16u, 1, 1); UavBar(c);
            }
        }
        RunConv(c, 1, c3, c3, h3, w3_, h3, w3_, 1, 4, 1, 0, 1u | 2u | 16u, vae.at("encoder.mid_block.attentions.0.to_out.0.weight"), vae.at("encoder.mid_block.attentions.0.to_out.0.bias"));
        cur = 1u;
        // mid_block.resnets.1
        RunVaeResnet(c, "encoder.mid_block.resnets.1", c3, c3, h3, w3_, cur);
        // conv_norm_out (GN32 + SiLU) -> conv_out (c3->64 3x3) -> quant_conv[:32] (64->32 1x1) -> B0
        uint32_t t1 = (cur + 1u) % 3u, t2 = (cur + 2u) % 3u;
        if ((getenv("OPENNR_DIFFUSER_NO_ENCFUSE") == nullptr) && !forceCs62Conv && useSm610 && (((h3 * w3_) % 8u) == 0u)) {
            RunGn32Stats(c, c3, h3, w3_, cur, vae.at("encoder.conv_norm_out.weight"), vae.at("encoder.conv_norm_out.bias"));
            RunConv(c, 0, c3, 64, h3, w3_, h3, w3_, 1, cur, t2, 0, 1u | 16u | 64u | 128u, vae.at("encoder.conv_out.weight"), vae.at("encoder.conv_out.bias"), OFF_ASCALE + 4096u);
        } else {
            RunConv(c, 5, c3, c3, h3, w3_, h3, w3_, 1, cur, t1, 0, (2u << 2), 0, 0, vae.at("encoder.conv_norm_out.weight"), vae.at("encoder.conv_norm_out.bias"));
            RunConv(c, 0, c3, 64, h3, w3_, h3, w3_, 1, t1, t2, 0, 1u | 16u, vae.at("encoder.conv_out.weight"), vae.at("encoder.conv_out.bias"));
        }
        if (t2 == 0u) {
            RunConv(c, 1, 64, 32, h3, w3_, h3, w3_, 1, 0, 1, 0, 1u | 16u, vae.at("quant_conv.weight"), vae.at("quant_conv.bias"));
            CopyUavToUav(c, b[0].Get(), 0, b[1].Get(), 0, 32ull * h3 * w3_ * 2ull);
        } else {
            RunConv(c, 1, 64, 32, h3, w3_, h3, w3_, 1, t2, 0, 0, 1u | 16u, vae.at("quant_conv.weight"), vae.at("quant_conv.bias"));
        }
    }

    // [taef-skip] Validate plan-declared gated skips and resolve their FP32 weights in wa.
    bool BindTaefSkips(std::string& err) {
        if (useFullVaeEnc) { err = "plan_diffuser.txt: taef_skip requires enc_type taef2"; return false; }
        for (size_t i = 0; i < taefSkips.size(); i++) {
            auto& sk = taefSkips[i];
            if (sk.encIdx == 1u && sk.decIdx == 17u) sk.div = 1u;
            else if (sk.encIdx == 5u && sk.decIdx == 12u) sk.div = 2u;
            else if (sk.encIdx == 9u && sk.decIdx == 7u) sk.div = 4u;
            else { err = "plan_diffuser.txt: unsupported taef_skip " + sk.name; return false; }
            if (sk.ch != 64u) { err = "plan_diffuser.txt: taef_skip " + sk.name + " needs 64 channels"; return false; }
            for (size_t j = 0; j < i; j++) if (taefSkips[j].encIdx == sk.encIdx) { err = "plan_diffuser.txt: duplicate taef_skip " + sk.name; return false; }
            const uint32_t wB = sk.ch * sk.ch * 4u, vB = sk.ch * 4u;
            auto get = [&](const char* suf, uint32_t bytes, uint32_t& out) -> bool {
                std::string n = "skip." + sk.name + "." + suf;
                auto it = taef.find(n);
                if (it == taef.end() || taefBytes[n] != bytes || (uint64_t)it->second + bytes > szWA) { err = "plan_diffuser.txt: missing or bad taef " + n; return false; }
                out = it->second; return true;
            };
            if (!get("gate_dec.weight", wB, sk.gateDecW) || !get("gate_dec.bias", vB, sk.gateBias) || !get("gate_enc.weight", wB, sk.gateEncW) ||
                !get("proj.weight", wB, sk.projW) || !get("proj.bias", vB, sk.projB) || !get("alpha", vB, sk.alpha)) return false;
        }
        return true;
    }

    // Save the encoder feature at encIdx (in cur) for the decoder.
    void SaveTaefSkip(ID3D12GraphicsCommandList* cl, uint32_t encIdx, uint32_t H_, uint32_t W_, uint32_t cur) {
        for (const auto& sk : taefSkips) if (sk.encIdx == encIdx)
            CopyUavToUav(cl, b[3].Get(), sk.storeOff, b[cur].Get(), 0, (uint64_t)sk.ch * H_ * W_ * 2ull);
    }

    // dec = dec + alpha * sigmoid(gate([dec, enc])) * proj(enc), in place on cur.
    void ApplyTaefSkip(ID3D12GraphicsCommandList* cl, uint32_t decIdx, uint32_t H_, uint32_t W_, uint32_t cur) {
        for (const auto& sk : taefSkips) {
            if (sk.decIdx != decIdx) continue;
            const uint32_t enc = 1u - cur, C = sk.ch, hw = H_ * W_;
            CopyUavToUav(cl, b[enc].Get(), 0, b[3].Get(), sk.storeOff, (uint64_t)C * hw * 2ull);
            RunConv(cl, 1, C, C, H_, W_, H_, W_, 1, cur, 2, 0, 1u, sk.gateDecW, sk.gateBias);
            RunConv(cl, 1, C, C, H_, W_, H_, W_, 1, enc, 3, 2, 2u, sk.gateEncW);
            RunConv(cl, 1, C, C, H_, W_, H_, W_, 1, enc, 2, 0, 1u, sk.projW, sk.projB);
            uint32_t c[16] = { cur, 3u, 2u, hw, sk.alpha, 0,0,0, 0,0,0,0, 0,0,0,0 };
            cl->SetPipelineState(psoTaefSkip.Get()); SetCB(cl, c);
            cl->Dispatch(((hw / 2u) + 255u) / 256u, C, 1);
            UavBar(cl);
        }
    }

    void RunTaefBlock(ID3D12GraphicsCommandList* cl, const std::string& pfx, uint32_t H_, uint32_t W_, bool hasPool, uint32_t& curBuf) {
        uint32_t alt = 1 - curBuf;
        if (hasPool) {
            RunConv(cl, 1, 64, 256, H_, W_, H_, W_, 1, curBuf, alt, 0, 0, taef.at(pfx + ".pool.0.weight"));
            RunConv(cl, 4, 256, 256, H_, W_, H_, W_, 1, alt, 2, 0, 0, 0, 0, taef.at(pfx + ".pool.1.weight"), taef.at(pfx + ".pool.1.bias"));
            RunConv(cl, 1, 256, 64, H_, W_, H_, W_, 1, 2, alt, curBuf, 2, taef.at(pfx + ".pool.3.weight"));
            curBuf = alt; alt = 1 - curBuf;
        }
        RunConv(cl, 0, 64, 64, H_, W_, H_, W_, 1, curBuf, alt, 0, 1 | (1<<2), taef.at(pfx + ".conv.0.weight"), taef.at(pfx + ".conv.0.bias"));
        RunConv(cl, 0, 64, 64, H_, W_, H_, W_, 1, alt, 2, 0, 1 | (1<<2), taef.at(pfx + ".conv.2.weight"), taef.at(pfx + ".conv.2.bias"));
        RunConv(cl, 0, 64, 64, H_, W_, H_, W_, 1, 2, alt, curBuf, 1 | 2 | (1<<2), taef.at(pfx + ".conv.4.weight"), taef.at(pfx + ".conv.4.bias"));
        curBuf = alt;
    }

    // [diffsync] copy rgb + gdepth (srcW x srcH) into private B4 IO area right away and wait so ring slot can be repacked.
    bool SnapshotInputs(ID3D12CommandQueue* q, ID3D12CommandAllocator* ca, ID3D12GraphicsCommandList* cl,
                        ID3D12Fence* fence, uint64_t& fv, HANDLE ev, ID3D12Resource* rgbSrc, ID3D12Resource* depSrc,
                        uint32_t srcW = 1920, uint32_t srcH = 1080,
                        ID3D12Resource* histMvSrc = nullptr, ID3D12Resource* hasSrc = nullptr, bool resetHist = false) {
        if (!useSm610) return false;
        if (resetHist) { hasPrevLat = false; forceHistReset = true; }
        if (rgbSrc || depSrc) {
            TransBuf(cl, b[4].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            if (rgbSrc) cl->CopyBufferRegion(b[4].Get(), OFF_RGB_IO, rgbSrc, 0, 3ull * srcH * srcW * 4ull);
            if (depSrc) cl->CopyBufferRegion(b[4].Get(), OFF_DEP_IO, depSrc, 0, 1ull * srcH * srcW * 4ull);
            TransBuf(cl, b[4].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        }
        histInputProvided = false;
        if (useHist && histMvSrc && hasSrc && histMvBuf && hasSrcBuf) {
            TransBuf(cl, histMvBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            TransBuf(cl, hasSrcBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            cl->CopyBufferRegion(histMvBuf.Get(), 0, histMvSrc, 0, 2ull * srcH * srcW * 4ull);
            cl->CopyBufferRegion(hasSrcBuf.Get(), 0, hasSrc, 0, 1ull * srcH * srcW * 4ull);
            TransBuf(cl, histMvBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            TransBuf(cl, hasSrcBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            histInputProvided = true;
        }
        if (FAILED(cl->Close())) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
        ID3D12CommandList* ls[] = { cl }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; bool ok = SUCCEEDED(q->Signal(fence, v));
        if (ok && fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); ok = WaitForSingleObject(ev, 10000) == WAIT_OBJECT_0; }
        ca->Reset(); cl->Reset(ca, nullptr);
        return ok;
    }

    void RecordDoubleBlock(ID3D12GraphicsCommandList* c, int i, uint32_t mImg, uint32_t mTxt) {
        const uint32_t VEC = DIM * 4u, imgByteOff = S_TXT * DIM * 2u;
        const uint32_t qImgOff = OFF_AQ + S_TXT * DIM, qsImgOff = OFF_ASCALE + S_TXT * 4u;
        std::string p = "d" + std::to_string(i) + ".";
        RunLnAdaln(c, S_TXT,     0, 0,          1, 0,          mTxt + 0*VEC, mTxt + 1*VEC, useW8A8?1u:0u, 0, OFF_AQ,  OFF_ASCALE);
        RunLnAdaln(c, S_IMG * 2, 0, imgByteOff, 1, imgByteOff, mImg + 0*VEC, mImg + 1*VEC, useW8A8?1u:0u, 0, qImgOff, qsImgOff);
        RunLinear(c, p + "qkv_txt", S_TXT, 1, 0, 4, OFF_A, 0, 0, useW8A8, OFF_AQ, OFF_ASCALE);
        RunElem(c, 2, S_TXT, 0, 4, 0, OFF_A, 0);
        for (uint32_t ch = 0; ch < S_IMG * 2; ch += 5504u) {
            uint32_t m = std::min<uint32_t>(5504u, S_IMG * 2 - ch);
            RunLinear(c, p + "qkv_img", m, 1, imgByteOff + ch * DIM * 2u, 4, OFF_A, 0, 0, useW8A8, qImgOff + ch * DIM, qsImgOff + ch * 4u);
            RunElem(c, 2, m, S_TXT + ch, 4, 0, OFF_A, 0);
        }
        RunQkRope(c, S_TXT, 0, 2, 0, aux.at(p + "norm_aq"));
        RunQkRope(c, S_IMG * 2, S_TXT, 2, imgByteOff, aux.at(p + "norm_q"));
        RunQkRope(c, S_TXT, 0, 3, 0, aux.at(p + "norm_ak"));
        RunQkRope(c, S_IMG * 2, S_TXT, 3, imgByteOff, aux.at(p + "norm_k"));
        RunFlashAttn(c);
        RunLinear(c, p + "out_txt", S_TXT, 4, OFF_A, 0, 0, 1, mTxt + 2*VEC);
        RunLinear(c, p + "out_img", S_IMG * 2, 4, OFF_A + imgByteOff, 0, imgByteOff, 1, mImg + 2*VEC);
        // Note: ffc_out overwrites B0[OFF_AQ], so fuse ffc_in and ff_in separately right before each!
        RunLnAdaln(c, S_TXT, 0, 0, 1, 0, mTxt + 3*VEC, mTxt + 4*VEC, useW8A8?1u:0u, 0, OFF_AQ, OFF_ASCALE);
        RunLinear(c, p + "ffc_in", S_TXT, 1, 0, 2, 0, 0, 0, useW8A8, OFF_AQ, OFF_ASCALE);
        RunElem(c, 0, S_TXT, 0, 2, 3, 0, 0);
        RunLinear(c, p + "ffc_out", S_TXT, 3, 0, 0, 0, 1, mTxt + 5*VEC);
        for (uint32_t ch = 0; ch < S_IMG * 2; ch += 5632u) {
            uint32_t m = std::min<uint32_t>(5632u, S_IMG * 2 - ch);
            RunLnAdaln(c, m, 0, imgByteOff + ch * DIM * 2u, 1, imgByteOff + ch * DIM * 2u, mImg + 3*VEC, mImg + 4*VEC, useW8A8?1u:0u, 0, OFF_AQ, OFF_ASCALE);
            RunLinear(c, p + "ff_in", m, 1, imgByteOff + ch * DIM * 2u, 2, 0, 0, 0, useW8A8, OFF_AQ, OFF_ASCALE);
            RunElem(c, 0, m, 0, 2, 3, 0, 0);
            RunLinear(c, p + "ff_out", m, 3, 0, 0, imgByteOff + ch * DIM * 2u, 1, mImg + 5*VEC);
        }
    }

    void RecordSingleBlock(ID3D12GraphicsCommandList* c, int i, uint32_t mSng) {
        const uint32_t VEC = DIM * 4u;
        std::string p = "s" + std::to_string(i) + ".";
        RunLnAdaln(c, S_TOT, 0, 0, 1, 0, mSng + 0*VEC, mSng + 1*VEC, useW8A8?1u:0u, 0, OFF_AQ, OFF_ASCALE);
        for (uint32_t ch = 0; ch < S_TOT; ch += 1792u) {
            uint32_t m = std::min<uint32_t>(1792u, S_TOT - ch);
            RunLinear(c, p + "qkv_mlp", m, 1, ch * DIM * 2u, 4, OFF_A, 0, 0, useW8A8, OFF_AQ + ch * DIM, OFF_ASCALE + ch * 4u);
            RunElem(c, 3, m, ch, 4, 1, OFF_A, OFF_B1_MLP + ch * mlpHidden * 2u);
        }
        RunQkRope(c, S_TOT, 0, 2, 0, aux.at(p + "norm_q"));
        RunQkRope(c, S_TOT, 0, 3, 0, aux.at(p + "norm_k"));
        RunFlashAttn(c);
        for (uint32_t ch = 0; ch < S_TOT; ch += 8448u) {
            uint32_t m = std::min<uint32_t>(8448u, S_TOT - ch);
            RunElem(c, 1, m, ch, 4, 2, OFF_A, 0, 1, OFF_B1_MLP + ch * mlpHidden * 2u);
            RunLinear(c, p + "to_out", m, 2, 0, 0, ch * DIM * 2u, 1, mSng + 2*VEC);
        }
    }

    void RecordEncoderAndInput(ID3D12GraphicsCommandList* c, ID3D12Resource* rgbSrc, ID3D12Resource* depSrc, uint32_t srcW, uint32_t srcH) {
        const uint32_t h0 = Hp, w0_ = W, h1 = Hp/2, w1_ = W/2, h2 = Hp/4, w2_ = W/4, h3 = Hp/8, w3_ = W/8;
        if (rgbSrc || depSrc) {
            TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            if (rgbSrc) c->CopyBufferRegion(b[4].Get(), OFF_RGB_IO, rgbSrc, 0, 3ull * srcH * srcW * 4ull);
            if (depSrc) c->CopyBufferRegion(b[4].Get(), OFF_DEP_IO, depSrc, 0, 1ull * srcH * srcW * 4ull);
            TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        uint32_t c0[16] = { useFullVaeEnc ? 3u : 0u, W, H, Hp, OFF_RGB_IO, 0, 0, 0, srcW, srcH, padTop, contentW, 0,0,0,0 };
        c->SetPipelineState(psoPrePost.Get()); SetCB(c, c0);
        c->Dispatch(((W/2)+15)/16, (Hp+15)/16, 1); UavBar(c);

        if (useFullVaeEnc) {
            RecordFullVaeEncoder(c);
        } else {
            RunConv(c, 0, 3, 64, h0, w0_, h0, w0_, 1, 0, 1, 0, 1, taef.at("encoder.0.weight"), taef.at("encoder.0.bias"));
            uint32_t cur = 1; RunTaefBlock(c, "encoder.1", h0, w0_, false, cur);
            SaveTaefSkip(c, 1u, h0, w0_, cur);
            uint32_t nxt = 1 - cur; RunConv(c, 0, 64, 64, h0, w0_, h1, w1_, 2, cur, nxt, 0, 0, taef.at("encoder.2.weight")); cur = nxt;
            RunTaefBlock(c, "encoder.3", h1, w1_, false, cur); RunTaefBlock(c, "encoder.4", h1, w1_, false, cur); RunTaefBlock(c, "encoder.5", h1, w1_, false, cur);
            SaveTaefSkip(c, 5u, h1, w1_, cur);
            nxt = 1 - cur; RunConv(c, 0, 64, 64, h1, w1_, h2, w2_, 2, cur, nxt, 0, 0, taef.at("encoder.6.weight")); cur = nxt;
            RunTaefBlock(c, "encoder.7", h2, w2_, false, cur); RunTaefBlock(c, "encoder.8", h2, w2_, false, cur); RunTaefBlock(c, "encoder.9", h2, w2_, false, cur);
            SaveTaefSkip(c, 9u, h2, w2_, cur);
            nxt = 1 - cur; RunConv(c, 0, 64, 64, h2, w2_, h3, w3_, 2, cur, nxt, 0, 0, taef.at("encoder.10.weight")); cur = nxt;
            RunTaefBlock(c, "encoder.11", h3, w3_, true, cur); RunTaefBlock(c, "encoder.12", h3, w3_, true, cur); RunTaefBlock(c, "encoder.13", h3, w3_, true, cur);
            if (cur == 0) { RunConv(c, 0, 64, 32, h3, w3_, h3, w3_, 1, 0, 1, 0, 1, taef.at("encoder.14.weight"), taef.at("encoder.14.bias")); CopyUavToUav(c, b[0].Get(), 0, b[1].Get(), 0, 32u*h3*w3_*2u); }
            else { RunConv(c, 0, 64, 32, h3, w3_, h3, w3_, 1, 1, 0, 0, 1, taef.at("encoder.14.weight"), taef.at("encoder.14.bias")); }
        }
        uint32_t cp[16] = { 2, latH, latW, 0, aux.at("bn_m"), aux.at("bn_s"), (useFullVaeEnc && refBnNorm) ? 1u : 0u, 0,0,0,0,0,0,0,0,0 };
        c->SetPipelineState(psoDitIo.Get()); SetCB(c, cp); c->Dispatch((128u * S_IMG + 255u) / 256u, 1, 1); UavBar(c);

        // DepthAdapter (optional: skipped when useDepthAdapter == false or ad is empty)
        const bool runAd = useDepthAdapter && !ad.empty();
        if (runAd) {
            uint32_t cd[16] = { 1, W, H, Hp, OFF_DEP_IO, 0, 0, 0, srcW, srcH, padTop, contentW, 0,0,0,0 };
            c->SetPipelineState(psoPrePost.Get()); SetCB(c, cd); c->Dispatch(((W/2)+15)/16, (Hp+15)/16, 1); UavBar(c);
            RunConv(c, 0, 4,  32, h0, w0_, h1, w1_, 2, 1, 0, 0, 1|(2<<2), ad.at("body.0.weight"), ad.at("body.0.bias"));
            RunConv(c, 0, 32, 32, h1, w1_, h1, w1_, 1, 0, 1, 0, 1|(2<<2), ad.at("body.2.weight"), ad.at("body.2.bias"));
            RunConv(c, 0, 32, 64, h1, w1_, h2, w2_, 2, 1, 0, 0, 1|(2<<2), ad.at("body.4.weight"), ad.at("body.4.bias"));
            RunConv(c, 0, 64, 64, h2, w2_, h2, w2_, 1, 0, 1, 0, 1|(2<<2), ad.at("body.6.weight"), ad.at("body.6.bias"));
            RunConv(c, 0, 64, 96, h2, w2_, h3, w3_, 2, 1, 0, 0, 1|(2<<2), ad.at("body.8.weight"), ad.at("body.8.bias"));
            RunConv(c, 0, 96, 96, h3, w3_, h3, w3_, 1, 0, 1, 0, 1|(2<<2), ad.at("body.10.weight"), ad.at("body.10.bias"));
            RunConv(c, 0, 96, 128,h3, w3_, latH, latW, 2, 1, 0, 0, 1|(2<<2), ad.at("body.12.weight"), ad.at("body.12.bias"));
            RunConv(c, 0, 128,128,latH, latW, latH, latW, 1, 0, 1, 0, 1|(2<<2), ad.at("body.14.weight"), ad.at("body.14.bias"));
            RunConv(c, 1, 128,128,latH, latW, latH, latW, 1, 1, 0, 0, 1, ad.at("out.weight"), ad.at("out.bias"));
            CopyUavToUav(c, b[4].Get(), OFF_ADAPTER, b[0].Get(), 0, 128u * latH * latW * 2u);
        }
        uint32_t histEmbOff = 0u;
        if (useHist && psoHistWarp) {
            const bool canUsePrev = hasPrevLat && histInputProvided && !forceHistReset;
            const uint32_t W8 = latW * 2u, H8 = latH * 2u, nLat = W8 * H8;
            const uint32_t outAuxOff = 4u << 20;
            const uint32_t hasSrcOff = 2u * srcH * srcW * 4u;
            if (canUsePrev) {
                // Stage histMv+hasSrc into B0 (dead before dit_io mode 0) and prevLat into B1[0..]
                TransBuf(c, b[0].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                TransBuf(c, histMvBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                TransBuf(c, hasSrcBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                c->CopyBufferRegion(b[0].Get(), 0, histMvBuf.Get(), 0, 2ull * srcH * srcW * 4ull);
                c->CopyBufferRegion(b[0].Get(), hasSrcOff, hasSrcBuf.Get(), 0, 1ull * srcH * srcW * 4ull);
                TransBuf(c, histMvBuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                TransBuf(c, hasSrcBuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                TransBuf(c, b[0].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                TransBuf(c, b[1].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                TransBuf(c, prevLatBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                c->CopyBufferRegion(b[1].Get(), 0, prevLatBuf.Get(), 0, 32ull * nLat * 2ull);
                TransBuf(c, prevLatBuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                TransBuf(c, b[1].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            c->SetPipelineState(psoHistWarp.Get());
            uint32_t hw2[16] = { 2u, latH, latW, outAuxOff, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
            SetCB(c, hw2); c->Dispatch(1, 1, 1); UavBar(c);
            if (canUsePrev) {
                uint32_t hw0[16] = { 0u, latH, latW, outAuxOff, hasSrcOff, srcW, srcH, W, H, Hp, padTop, contentW, 0,0,0,0 };
                SetCB(c, hw0); c->Dispatch((nLat + 255u) / 256u, 1, 1); UavBar(c);
            }
            uint32_t hw1[16] = { 1u, latH, latW, outAuxOff, canUsePrev ? 1u : 0u, 0,0,0, 0,0,0,0, 0,0,0,0 };
            SetCB(c, hw1); c->Dispatch((128u * S_IMG + 255u) / 256u, 1, 1); UavBar(c);
            histEmbOff = aux.at("x_embedder_hist");
        }
        RunElem(c, 4, (S_TXT * DIM) / 2, 0, 0, 0, aux.at("txt_init"), 0);
        uint32_t ce[16] = { 0, latH, latW, OFF_ADAPTER, 0, aux.at("x_embedder"), aux.at("noise_seed0"), runAd ? 0u : 1u, histEmbOff,0,0,0,0,0,0,0 };
        c->SetPipelineState(psoDitIo.Get()); SetCB(c, ce); c->Dispatch((S_IMG * 2u + 15u) / 16u, 1, 1); UavBar(c);
    }

    void RecordDecoderAndOutput(ID3D12GraphicsCommandList* c, ID3D12Resource* outDst, bool outputAsDelta, uint32_t srcW, uint32_t srcH) {
        const uint32_t VEC = DIM * 4u;
        const uint32_t h0 = Hp, w0_ = W, h1 = Hp/2, w1_ = W/2, h2 = Hp/4, w2_ = W/4, h3 = Hp/8, w3_ = W/8;
        uint32_t mOut = aux.at("mod_out");
        uint32_t co[16] = { 1, latH, latW, mOut, mOut + VEC, aux.at("proj_out"), aux.at("noise_seed0"), aux.at("bn_m"), aux.at("bn_s"), taefDecNorm ? 1u : 0u, 0,0,0,0,0,0 };
        c->SetPipelineState(psoDitIo.Get()); SetCB(c, co); c->Dispatch((S_IMG + 7u) / 8u, 1, 1); UavBar(c);
        if (useHist && prevLatBuf) {
            const uint64_t latBytes = 32ull * (uint64_t)(latH * 2u) * (uint64_t)(latW * 2u) * 2ull;
            TransBuf(c, b[1].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            TransBuf(c, prevLatBuf.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            c->CopyBufferRegion(prevLatBuf.Get(), 0, b[1].Get(), 0, latBytes);
            TransBuf(c, prevLatBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            TransBuf(c, b[1].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            hasPrevLat = true;
            forceHistReset = false;
        }
        RunConv(c, 2, 32, 32, h3, w3_, h3, w3_, 1, 1, 0, 0, 0, 0);
        RunConv(c, 0, 32, 64, h3, w3_, h3, w3_, 1, 0, 1, 0, 1|(1<<2), taef.at("decoder.1.weight"), taef.at("decoder.1.bias"));
        uint32_t cur = 1;
        RunTaefBlock(c, "decoder.3", h3, w3_, true, cur); RunTaefBlock(c, "decoder.4", h3, w3_, true, cur); RunTaefBlock(c, "decoder.5", h3, w3_, true, cur);
        uint32_t nxt = 1 - cur; RunConv(c, 3, 64, 64, h3, w3_, h2, w2_, 1, cur, nxt, 0, 0, 0); cur = nxt; nxt = 1 - cur;
        RunConv(c, 0, 64, 64, h2, w2_, h2, w2_, 1, cur, nxt, 0, 0, taef.at("decoder.7.weight")); cur = nxt;
        ApplyTaefSkip(c, 7u, h2, w2_, cur);
        RunTaefBlock(c, "decoder.8", h2, w2_, false, cur); RunTaefBlock(c, "decoder.9", h2, w2_, false, cur); RunTaefBlock(c, "decoder.10", h2, w2_, false, cur);
        nxt = 1 - cur; RunConv(c, 3, 64, 64, h2, w2_, h1, w1_, 1, cur, nxt, 0, 0, 0); cur = nxt; nxt = 1 - cur;
        RunConv(c, 0, 64, 64, h1, w1_, h1, w1_, 1, cur, nxt, 0, 0, taef.at("decoder.12.weight")); cur = nxt;
        ApplyTaefSkip(c, 12u, h1, w1_, cur);
        RunTaefBlock(c, "decoder.13", h1, w1_, false, cur); RunTaefBlock(c, "decoder.14", h1, w1_, false, cur); RunTaefBlock(c, "decoder.15", h1, w1_, false, cur);
        nxt = 1 - cur; RunConv(c, 3, 64, 64, h1, w1_, h0, w0_, 1, cur, nxt, 0, 0, 0); cur = nxt; nxt = 1 - cur;
        RunConv(c, 0, 64, 64, h0, w0_, h0, w0_, 1, cur, nxt, 0, 0, taef.at("decoder.17.weight")); cur = nxt;
        ApplyTaefSkip(c, 17u, h0, w0_, cur);
        RunTaefBlock(c, "decoder.18", h0, w0_, false, cur);
        if (cur == 0) { RunConv(c, 0, 64, 3, h0, w0_, h0, w0_, 1, 0, 1, 0, 1, taef.at("decoder.19.weight"), taef.at("decoder.19.bias")); CopyUavToUav(c, b[0].Get(), 0, b[1].Get(), 0, 3u*h0*w0_*2u); }
        else { RunConv(c, 0, 64, 3, h0, w0_, h0, w0_, 1, 1, 0, 0, 1, taef.at("decoder.19.weight"), taef.at("decoder.19.bias")); }
        uint32_t cf[16] = { 2, W, H, Hp, 0, OFF_OUT_IO, OFF_RGB_IO, outputAsDelta ? 1u : 0u, srcW, srcH, padTop, contentW, 0,0,0,0 };
        c->SetPipelineState(psoPrePost.Get()); SetCB(c, cf);
        c->Dispatch((((srcW + 1u) / 2u) + 15u) / 16u, (srcH + 15u) / 16u, 1); UavBar(c);
        if (outDst) { TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); c->CopyBufferRegion(outDst, 0, b[4].Get(), OFF_OUT_IO, 3ull * srcH * srcW * 4ull); TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); }
    }

    // TDR-safe ASYNC chunked execution: 4 command lists (~0.9-1.1s max per packet at 1080p, 0.1-0.3s at 720p/540p)
    // submitted back-to-back with ZERO inter-stage CPU fence stalls (only 1 WaitForSingleObject at the end).
    bool RunChunkedAsync(ID3D12CommandQueue* q, ID3D12Fence* fence, uint64_t& fv, HANDLE ev,
                         ID3D12Resource* rgbSrc, ID3D12Resource* depSrc, ID3D12Resource* outDst,
                         ID3D12Fence* fIn, uint64_t waitIn, ID3D12Fence* fOut, uint64_t sigOut,
                         bool outputAsDelta, double& totalGpuMs, ID3D12QueryHeap* qh, ID3D12Resource* tsBuf, uint64_t tsFreq,
                         uint32_t srcW = 1920, uint32_t srcH = 1080) {
        if (!useSm610) return false;
        totalGpuMs = 0.0;
        uint32_t mImg = aux.at("mod_img"), mTxt = aux.at("mod_txt"), mSng = aux.at("mod_sng");
        auto beginCl = [&](int idx) -> ID3D12GraphicsCommandList* {
            asyncCa[idx]->Reset();
            asyncCl[idx]->Reset(asyncCa[idx].Get(), nullptr);
            ID3D12GraphicsCommandList* c = asyncCl[idx].Get();
            ID3D12DescriptorHeap* hs[] = { heap.Get() };
            c->SetDescriptorHeaps(1, hs);
            c->SetComputeRootSignature(rs.Get());
            c->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
            if (qh && idx == 0) c->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            return c;
        };

        int dSplit = nDouble / 2;
        int s1 = nSingle / 4, s2 = nSingle / 2, s3 = (nSingle * 3) / 4;
        { auto* c = beginCl(0); RecordEncoderAndInput(c, rgbSrc, depSrc, srcW, srcH); for (int i = 0; i < dSplit; i++) RecordDoubleBlock(c, i, mImg, mTxt); c->Close(); }
        { auto* c = beginCl(1); for (int i = dSplit; i < nDouble; i++) RecordDoubleBlock(c, i, mImg, mTxt); c->Close(); }
        { auto* c = beginCl(2); for (int i = 0; i < s1; i++) RecordSingleBlock(c, i, mSng); c->Close(); }
        { auto* c = beginCl(3); for (int i = s1; i < s2; i++) RecordSingleBlock(c, i, mSng); c->Close(); }
        { auto* c = beginCl(4); for (int i = s2; i < s3; i++) RecordSingleBlock(c, i, mSng); c->Close(); }
        { auto* c = beginCl(5); for (int i = s3; i < nSingle; i++) RecordSingleBlock(c, i, mSng); RecordDecoderAndOutput(c, outDst, outputAsDelta, srcW, srcH);
          if (qh) { c->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1); c->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsBuf, 0); }
          c->Close(); }

        if (fIn && FAILED(q->Wait(fIn, waitIn))) return false;
        for (int i = 0; i < 6; i++) {
            ID3D12CommandList* ls[] = { asyncCl[i].Get() };
            q->ExecuteCommandLists(1, ls);
        }
        if (fOut && FAILED(q->Signal(fOut, sigOut))) return false;
        uint64_t v = ++fv;
        if (FAILED(q->Signal(fence, v))) return false;
        if (fence->GetCompletedValue() < v) {
            fence->SetEventOnCompletion(v, ev);
            if (WaitForSingleObject(ev, 60000) != WAIT_OBJECT_0) return false;
        }
        static const bool s_profPasses = []() { char b[8]{}; return GetEnvironmentVariableA("OPENNR_PROFILE_PASSES", b, sizeof(b)) > 0 && b[0] == '1'; }();
        if (s_profPasses && qh && tsBuf && tsFreq) {
            UINT64* ts = nullptr; D3D12_RANGE r{ 0, 16 };
            if (SUCCEEDED(tsBuf->Map(0, &r, (void**)&ts))) {
                double ms = (double)(ts[1] - ts[0]) * 1000.0 / (double)tsFreq;
                D3D12_RANGE w{ 0, 0 }; tsBuf->Unmap(0, &w);
                char msg[256]; snprintf(msg, sizeof(msg), "[OPENNR_PROFILE_PASSES] %ux%u nD=%d nS=%d gpuTotal=%.2f ms (w8=%s attn=%s conv=%s)\n",
                    W, H, nDouble, nSingle, ms, selectedLinCso.c_str(), selectedAttnI8Cso.c_str(), selectedConvCso.c_str());
                OutputDebugStringA(msg);
            }
        }
        if (qh && tsBuf && tsFreq) {
            UINT64* ts = nullptr; D3D12_RANGE r{ 0, 16 };
            if (SUCCEEDED(tsBuf->Map(0, &r, (void**)&ts))) {
                totalGpuMs = (double)(ts[1] - ts[0]) * 1000.0 / (double)tsFreq;
                D3D12_RANGE w{ 0, 0 }; tsBuf->Unmap(0, &w);
            }
        }
        return true;
    }

    // TDR-safe 16-stage chunked fallback for slower cs_6_2 GPUs (1 block per submit)
    bool RunChunked(ID3D12CommandQueue* q, ID3D12CommandAllocator* ca, ID3D12GraphicsCommandList* cl,
                    ID3D12Fence* fence, uint64_t& fv, HANDLE ev,
                    ID3D12Resource* rgbSrc, ID3D12Resource* depSrc, ID3D12Resource* outDst,
                    ID3D12Fence* fIn, uint64_t waitIn, ID3D12Fence* fOut, uint64_t sigOut,
                    bool outputAsDelta, double& totalGpuMs, ID3D12QueryHeap* qh, ID3D12Resource* tsBuf, uint64_t tsFreq,
                    uint32_t srcW = 1920, uint32_t srcH = 1080) {
        if (!useSm610) return false;
        if (useSm610) {
            return RunChunkedAsync(q, fence, fv, ev, rgbSrc, depSrc, outDst, fIn, waitIn, fOut, sigOut,
                                   outputAsDelta, totalGpuMs, qh, tsBuf, tsFreq, srcW, srcH);
        }
        totalGpuMs = 0.0;
        uint32_t mImg = aux.at("mod_img"), mTxt = aux.at("mod_txt"), mSng = aux.at("mod_sng");
        auto submitStage = [&](bool firstStage, bool lastStage) -> bool {
            if (qh) { cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1); cl->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsBuf, 0); }
            if (FAILED(cl->Close())) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
            if (firstStage && fIn && FAILED(q->Wait(fIn, waitIn))) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
            ID3D12CommandList* ls[] = { cl }; q->ExecuteCommandLists(1, ls);
            if (lastStage && fOut && FAILED(q->Signal(fOut, sigOut))) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
            uint64_t v = ++fv;
            if (FAILED(q->Signal(fence, v))) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
            if (fence->GetCompletedValue() < v) {
                fence->SetEventOnCompletion(v, ev);
                if (WaitForSingleObject(ev, 60000) != WAIT_OBJECT_0) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
            }
            if (qh && tsBuf && tsFreq) {
                UINT64* ts = nullptr; D3D12_RANGE r{ 0, 16 };
                if (SUCCEEDED(tsBuf->Map(0, &r, (void**)&ts))) {
                    totalGpuMs += (double)(ts[1] - ts[0]) * 1000.0 / (double)tsFreq;
                    D3D12_RANGE w{ 0, 0 }; tsBuf->Unmap(0, &w);
                }
            }
            ca->Reset(); cl->Reset(ca, nullptr);
            return true;
        };
        auto bindHeaps = [&]() {
            ID3D12DescriptorHeap* hs[] = { heap.Get() };
            cl->SetDescriptorHeaps(1, hs);
            cl->SetComputeRootSignature(rs.Get());
            cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
            if (qh) cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        };
        bindHeaps(); RecordEncoderAndInput(cl, rgbSrc, depSrc, srcW, srcH); if (!submitStage(true, false)) return false;
        for (int i = 0; i < nDouble; i++) { bindHeaps(); RecordDoubleBlock(cl, i, mImg, mTxt); if (!submitStage(false, false)) return false; }
        for (int i = 0; i < nSingle; i++) { bindHeaps(); RecordSingleBlock(cl, i, mSng); if (!submitStage(false, false)) return false; }
        bindHeaps(); RecordDecoderAndOutput(cl, outDst, outputAsDelta, srcW, srcH); if (!submitStage(false, true)) return false;
        return true;
    }
};

