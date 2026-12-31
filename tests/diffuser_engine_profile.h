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
#include <map>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <cstdlib>

// ===== [profiler] opt-in per-dispatch D3D12 timestamp hooks (tests/diffuser_profile.cpp) =====
// When g_diffProf.on is false every hook is a no-op, so the recorded command stream is unchanged.
struct DiffProfRec {
    std::string stage, block, kernel, name;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0; // kernel-specific shape fields
    UINT gx = 0, gy = 0, gz = 0;
    UINT q0 = 0;
};
struct DiffProfState {
    bool on = false;
    ID3D12QueryHeap* heap = nullptr;
    UINT next = 0, cap = 0;
    std::string stage, block, convName;
    std::vector<DiffProfRec> recs;
    std::vector<std::pair<std::string, UINT>> marks; // (label, query index)
};
static DiffProfState g_diffProf;
static void DiffProfMark(ID3D12GraphicsCommandList* cl, const std::string& label) {
    if (!g_diffProf.on || !g_diffProf.heap || g_diffProf.next >= g_diffProf.cap) return;
    cl->EndQuery(g_diffProf.heap, D3D12_QUERY_TYPE_TIMESTAMP, g_diffProf.next);
    g_diffProf.marks.push_back({ label, g_diffProf.next++ });
}
static void DiffProfDispatch(ID3D12GraphicsCommandList* cl, UINT x, UINT y, UINT z, DiffProfRec r) {
    if (!g_diffProf.on || !g_diffProf.heap || g_diffProf.next + 1 >= g_diffProf.cap) { cl->Dispatch(x, y, z); return; }
    r.stage = g_diffProf.stage; r.block = g_diffProf.block; r.gx = x; r.gy = y; r.gz = z;
    r.q0 = g_diffProf.next;
    cl->EndQuery(g_diffProf.heap, D3D12_QUERY_TYPE_TIMESTAMP, g_diffProf.next++);
    cl->Dispatch(x, y, z);
    cl->EndQuery(g_diffProf.heap, D3D12_QUERY_TYPE_TIMESTAMP, g_diffProf.next++);
    g_diffProf.recs.push_back(r);
}
static DiffProfRec DPRec(const char* kernel, const std::string& name, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0,
                         uint32_t d = 0, uint32_t e = 0, uint32_t f = 0, uint32_t g = 0, uint32_t h = 0) {
    DiffProfRec r; r.kernel = kernel; r.name = name; r.a = a; r.b = b; r.c = c; r.d = d; r.e = e; r.f = f; r.g = g; r.h = h; return r;
}
// ===== end profiler hooks =====
struct DiffuserLin { uint32_t buf, wOff, sOff, N, K; uint32_t gsOff = 0; };

struct DiffuserEngine {
    using ComPtrRes = Microsoft::WRL::ComPtr<ID3D12Resource>;
    std::string pkgDir;
    bool useSm610 = false;
    bool useW8A8 = false;
    bool useW4A8 = false;
    uint32_t w4GroupSize = 64u;
    uint32_t flashBQ = 64;
    uint32_t cs62Tile = 32;
    int curResMode = -1; // -1=uninitialized, 0=1080p, 1=720p, 2=540p, 3=1024x576 (offline parity)
    uint32_t W = 1920, H = 1080, Hp = 1088, padTop = 4, latH = 68, latW = 120;
    uint32_t S_TXT = 512, S_IMG = 8160, S_TOT = 16832, DIM = 3072, HEADS = 24;
    int nDouble = 4, nSingle = 10;
    bool useFullVaeEnc = false;
    bool forceCs62Conv = false;

    uint64_t szW0 = 0, szW1 = 0, szWA = 0;
    std::map<std::string, uint32_t> aux, ad, taef, vae;
    std::map<std::string, DiffuserLin> lin;

    // .kstyle hot-swap styles (styles/*.kstyle = raw 512x3072 FP16 = 3,145,728 B)
    std::vector<std::string> styleNames;
    std::vector<std::string> stylePaths;
    int curStyleIdx = 0;

    // Host copies of 1080p RoPE & noise_seed0 for instant 2D slicing on resolution switch (21 MB host RAM)
    std::vector<float> origRopeCos, origRopeSin, origNoise;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> rs;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoLin, psoLn, psoQk, psoAttn, psoElem, psoDitIo, psoConv, psoConvC64, psoConvSm610, psoVaeAttn, psoVaeAttnSm610, psoPrePost;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoQuant, psoRepack, psoRepackW4, psoAttn128, psoQuantQkv, psoAttn128I8;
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
        return szW0 + szW1 + szWA + scr;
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
        for (const auto& kv : found) if (kv.first == "default") { outNames.push_back(kv.first); if (outPaths) outPaths->push_back(kv.second); }
        for (const auto& kv : found) if (kv.first != "default") { outNames.push_back(kv.first); if (outPaths) outPaths->push_back(kv.second); }
    }

    void ComputeScratchLayout(uint32_t nW, uint32_t nHp, uint32_t nSTot, uint64_t outSz[5]) {
        auto align1M = [](uint64_t x) { return ((x + (1ull << 20) - 1ull) & ~((1ull << 20) - 1ull)); };
        uint32_t nImg2 = (nSTot > S_TXT) ? (nSTot - S_TXT) : 0u;
        uint64_t vaeSz    = align1M((useFullVaeEnc ? 128ull : 64ull) * (uint64_t)nHp * (uint64_t)nW * 2ull);
        uint64_t tokSz    = align1M((uint64_t)nSTot * DIM * 2ull);
        uint64_t aqSz     = align1M(std::max<uint64_t>((uint64_t)nSTot * DIM, (uint64_t)std::min<uint32_t>(nSTot, 8448u) * 12288ull));
        uint64_t mlpSz    = align1M((uint64_t)nSTot * 9216ull * 2ull);
        uint64_t ffInSz   = align1M((uint64_t)std::min<uint32_t>(nImg2, 5632u) * 18432ull * 2ull);
        uint64_t toOutIn  = align1M((uint64_t)std::min<uint32_t>(nSTot, 8448u) * 12288ull * 2ull);
        uint64_t ffSwiglu = align1M((uint64_t)std::min<uint32_t>(nImg2, 5632u) * 9216ull * 2ull);
        uint64_t qkvImgSz = align1M((uint64_t)std::min<uint32_t>(nImg2, 5504u) * 9216ull * 2ull);
        uint64_t qkvMlpSz = align1M((uint64_t)std::min<uint32_t>(nSTot, 1792u) * 27648ull * 2ull);   // s*.qkv_mlp writes [m, 27648] fp16 (Q|K|V|MLP) at B4[OFF_A]; 18432 let it run into B4 RGB/depth IO -> corrupt delta (green bar/noise) since 7ce00a9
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
    }

    bool AllocScratchForDims(ID3D12Device* dev, uint32_t nW, uint32_t nHp, uint32_t nSTot, bool updateHeap) {
        uint64_t req[5] = {};
        ComputeScratchLayout(nW, nHp, nSTot, req);
        bool same = true;
        for (int i = 0; i < 5; i++) if (!b[i] || bSzAlloc[i] != req[i]) same = false;
        if (same) return true;
        for (int i = 0; i < 5; i++) { b[i].Reset(); bSzAlloc[i] = 0; }
        for (int i = 0; i < 5; i++) {
            if (!MkBuf(dev, req[i], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, b[i])) return false;
            bSzAlloc[i] = req[i];
        }
        if (updateHeap && heap) {
            UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            auto ch = heap->GetCPUDescriptorHandleForHeapStart();
            ch.ptr += 3ull * inc; // skip 3 SRVs (w0, w1, wa)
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
              ID3D12Fence* fence, uint64_t& fv, HANDLE ev, const std::string& dir, bool wantSm610, std::string& err) {
        pkgDir = dir; if (!pkgDir.empty() && pkgDir.back() != '\\' && pkgDir.back() != '/') pkgDir += "\\";
        useSm610 = wantSm610;
        useW8A8 = false;
        curResMode = -1;
        W = 1920; H = 1080; Hp = 1088; padTop = 4; latH = 68; latW = 120; S_IMG = 8160; S_TOT = 16832;

        aux.clear(); ad.clear(); taef.clear(); vae.clear(); lin.clear();
        nDouble = 4; nSingle = 10; useFullVaeEnc = false;
        std::ifstream pf(pkgDir + "plan_diffuser.txt");
        if (!pf) { err = "plan_diffuser.txt not found in " + pkgDir; return false; }
        std::string line;
        while (std::getline(pf, line)) {
            std::istringstream ss(line); std::string tag; ss >> tag;
            if (tag == "sizes") ss >> szW0 >> szW1 >> szWA;
            else if (tag == "arch") ss >> nDouble >> nSingle;
            else if (tag == "enc_type") { std::string et; ss >> et; useFullVaeEnc = (et == "full_vae"); }
            else if (tag == "aux") { std::string n; uint32_t o, s; ss >> n >> o >> s; aux[n] = o; }
            else if (tag == "ad")  { std::string n; uint32_t o, s; ss >> n >> o >> s; ad[n] = o; }
            else if (tag == "vae") { std::string n; uint32_t o, s; ss >> n >> o >> s; vae[n] = o; }
            else if (tag == "taef"){ std::string n; uint32_t o, s; ss >> n >> o >> s; taef[n] = o; }
            else if (tag == "lin") { std::string n; DiffuserLin L{}; ss >> n >> L.buf >> L.wOff >> L.sOff >> L.N >> L.K; lin[n] = L; }
        }
        if (!szW0 || !szW1 || !szWA || lin.empty()) { err = "plan_diffuser.txt incomplete"; return false; }
        // [5d10s 2026-12-24] Block counts come from the plan's "arch <D> <S>" line (default 4D+10S when absent).
        // Check that every block the runtime will record (d0..dD-1, s0..sS-1) exists and that the plan holds no block
        // beyond that count, so a mismatched plan fails at load instead of throwing from lin.at()/aux.at() mid-frame.
        {
            if (nDouble < 1 || nSingle < 1 || nDouble > 64 || nSingle > 64) {
                err = "plan_diffuser.txt: bad arch " + std::to_string(nDouble) + " " + std::to_string(nSingle); return false;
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
            for (int i = 0; i < nDouble; i++) for (const char* r : dReq) {
                std::string n = "d" + std::to_string(i) + "." + r;
                if (!lin.count(n)) { err = "plan_diffuser.txt: missing lin " + n; return false; }
            }
            for (int i = 0; i < nDouble; i++) for (const char* r : { "norm_q", "norm_k", "norm_aq", "norm_ak" }) {
                std::string n = "d" + std::to_string(i) + "." + r;
                if (!aux.count(n)) { err = "plan_diffuser.txt: missing aux " + n; return false; }
            }
            for (int i = 0; i < nSingle; i++) {
                std::string p = "s" + std::to_string(i) + ".";
                if (!lin.count(p + "qkv_mlp")) { err = "plan_diffuser.txt: missing lin " + p + "qkv_mlp"; return false; }
                if (!lin.count(p + "to_out")) { err = "plan_diffuser.txt: missing lin " + p + "to_out"; return false; }
                if (!aux.count(p + "norm_q") || !aux.count(p + "norm_k")) { err = "plan_diffuser.txt: missing aux " + p + "norm_q/k"; return false; }
            }
        }

        D3D12_DESCRIPTOR_RANGE rg[2] = {};
        rg[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; rg[0].NumDescriptors = 3; rg[0].BaseShaderRegister = 0; rg[0].OffsetInDescriptorsFromTableStart = 0;
        rg[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; rg[1].NumDescriptors = 5; rg[1].BaseShaderRegister = 0; rg[1].OffsetInDescriptorsFromTableStart = 3;
        D3D12_ROOT_PARAMETER rp[2] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
        Microsoft::WRL::ComPtr<ID3DBlob> sig, eb;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &eb)) ||
            FAILED(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)))) {
            err = "CreateRootSignature failed"; return false;
        }

        auto mkPsoFile = [&](const std::string& fullPath, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
            std::vector<uint8_t> bl;
            if (!ReadFileBin(fullPath, bl)) return false;
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get();
            pd.CS.pShaderBytecode = bl.data(); pd.CS.BytecodeLength = bl.size();
            return SUCCEEDED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&outPso)));
        };
        auto mkPso = [&](const std::string& sub, const char* name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
            return mkPsoFile(pkgDir + sub + name, outPso);
        };
        std::string sub = useSm610 ? "cso\\" : "cso_cs62\\";
        if (!mkPso(sub, "linear.cso", psoLin)) {
            if (useSm610) {
                useSm610 = false; sub = "cso_cs62\\";
                if (!mkPso(sub, "linear.cso", psoLin)) { err = "linear.cso failed on both SM610 and cs62"; return false; }
            } else { err = "linear.cso (cs62) failed"; return false; }
        }
        if (!mkPso(sub, "ln_adaln.cso", psoLn) || !mkPso(sub, "qknorm_rope.cso", psoQk) ||
            !mkPso(sub, "flash_attn.cso", psoAttn) || !mkPso(sub, "elem_ops.cso", psoElem) ||
            !mkPso(sub, "dit_io.cso", psoDitIo) || !mkPso(sub, "conv2d.cso", psoConv) || (useSm610 && !mkPso(sub, "conv2d_c64.cso", psoConvC64)) ||
            !mkPso(sub, "io_prepost.cso", psoPrePost)) {
            err = "failed to create one of the diffuser PSOs"; return false;
        }

        // Load optimized SM 6.10 shaders if present in pkgDir\cso\ (with per-GPU vendor selection & cs_6_2 64x64 fallback)
        flashBQ = useSm610 ? 64u : 16u;
        cs62Tile = 32u;
        if (useSm610) {
            UINT vendorId = 0x8086;
            SIZE_T dedVram = 12ull << 30;
            {
                LUID luid = dev->GetAdapterLuid();
                Microsoft::WRL::ComPtr<IDXGIFactory4> fac4;
                Microsoft::WRL::ComPtr<IDXGIAdapter1> ad1;
                if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac4))) &&
                    SUCCEEDED(fac4->EnumAdapterByLuid(luid, IID_PPV_ARGS(&ad1)))) {
                    DXGI_ADAPTER_DESC1 d{}; if (SUCCEEDED(ad1->GetDesc1(&d))) { vendorId = d.VendorId; dedVram = d.DedicatedVideoMemory; }
                }
            }
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pAttnOpt, pAttn128;
            if (mkPso("cso\\", "flash_attn_opt12.cso", pAttnOpt)) {
                psoAttn = pAttnOpt;
                flashBQ = 256u;
            }
            const char* fa128Name = (vendorId == 0x10DE) ? "flash_attn_bq128_nvidia.cso" :
                                    (vendorId == 0x1002) ? "flash_attn_bq128_amd.cso" : "flash_attn_bq128.cso";
            if (mkPso("cso\\", fa128Name, pAttn128) || mkPso("cso\\", "flash_attn_bq128.cso", pAttn128)) {
                psoAttn128 = pAttn128;
            }
            if (getenv("OPENNR_DIFFUSER_NO_I8KV") == nullptr) {
                const char* faI8Name = (vendorId == 0x10DE) ? "flash_attn_bq128_i8_nvidia.cso" :
                                       (vendorId == 0x1002) ? "flash_attn_bq128_i8_amd.cso" : "flash_attn_bq128_i8.cso";
                Microsoft::WRL::ComPtr<ID3D12PipelineState> pQQ, pAttnI8;
                if (mkPso("cso\\", "quant_qkv.cso", pQQ) &&
                    (mkPso("cso\\", faI8Name, pAttnI8) || mkPso("cso\\", "flash_attn_bq128_i8.cso", pAttnI8))) {
                    psoQuantQkv = pQQ;
                    psoAttn128I8 = pAttnI8;
                }
            }
            const char* convName = (vendorId == 0x10DE) ? "conv2d_sm610_nvidia.cso" :
                                   (vendorId == 0x1002) ? "conv2d_sm610_amd.cso" : "conv2d_sm610.cso";
            mkPso("cso\\", convName, psoConvSm610) || mkPso("cso\\", "conv2d_sm610.cso", psoConvSm610);
            if (useFullVaeEnc) {
                const char* vaName = (vendorId == 0x10DE) ? "vae_mid_attn_sm610_nvidia.cso" :
                                     (vendorId == 0x1002) ? "vae_mid_attn_sm610_amd.cso" : "vae_mid_attn_sm610.cso";
                mkPso("cso\\", vaName, psoVaeAttnSm610) || mkPso("cso\\", "vae_mid_attn_sm610.cso", psoVaeAttnSm610);
            }
            bool allowW4 = (getenv("OPENNR_DIFFUSER_NO_W4A8") == nullptr) && ((getenv("OPENNR_DIFFUSER_W4A8") != nullptr) || (dedVram <= (8ull << 30)));
            const char* lin4Name = (vendorId == 0x10DE) ? "linear_w4a8_nvidia.cso" :
                                   (vendorId == 0x1002) ? "linear_w4a8_amd.cso" : "linear_w4a8.cso";
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pLin4, pQ4, pRep4;
            if (allowW4 &&
                (mkPso("cso\\", lin4Name, pLin4) || mkPso("cso\\", "linear_w4a8.cso", pLin4)) &&
                mkPso("cso\\", "quant_a.cso", pQ4) &&
                mkPso("cso\\", "repack_w4.cso", pRep4)) {
                psoLin = pLin4; psoQuant = pQ4; psoRepackW4 = pRep4;
                useW4A8 = true; useW8A8 = true;
            } else {
                const char* linName = (vendorId == 0x10DE) ? "linear_w8a8_nvidia.cso" :
                                      (vendorId == 0x1002) ? "linear_w8a8_amd.cso" : "linear_w8a8_final.cso";
                Microsoft::WRL::ComPtr<ID3D12PipelineState> pLin8, pQ, pRep;
                if ((mkPso("cso\\", linName, pLin8) || mkPso("cso\\", "linear_w8a8_final.cso", pLin8)) &&
                    mkPso("cso\\", "quant_a.cso", pQ) &&
                    mkPso("cso\\", "repack_w.cso", pRep)) {
                    psoLin = pLin8; psoQuant = pQ; psoRepack = pRep;
                    useW8A8 = true;
                }
            }
        } else {
            bool allowW4 = (getenv("OPENNR_DIFFUSER_NO_W4A8") == nullptr) && (getenv("OPENNR_DIFFUSER_W4A8") != nullptr);
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pLin4cs, pQ4, pRep4, pLin64;
            if (allowW4 &&
                mkPso("cso_cs62\\", "linear_w4a8_cs62.cso", pLin4cs) &&
                mkPso("cso\\", "quant_a.cso", pQ4) &&
                mkPso("cso\\", "repack_w4.cso", pRep4)) {
                psoLin = pLin4cs; psoQuant = pQ4; psoRepackW4 = pRep4;
                useW4A8 = true; useW8A8 = true; cs62Tile = 64u;
            } else if (mkPso("cso_cs62\\", "linear_64x64.cso", pLin64)) {
                psoLin = pLin64;
                cs62Tile = 64u;
            }
        }

        if (useFullVaeEnc && !mkPso(sub, "vae_mid_attn.cso", psoVaeAttn)) {
            err = "vae_mid_attn.cso failed"; return false;
        }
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
        uint64_t aW0 = align256(szW0), aW1 = align256(szW1), aWA = align256(szWA);
        if (!MkBuf(dev, aW0, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, w0) ||
            !MkBuf(dev, aW1, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, w1) ||
            !MkBuf(dev, aWA, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, wa)) {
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
            cl->ResourceBarrier(3, tr);
        } else {
            TransBuf(cl, wa.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }

        D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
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
        addSrv(w0.Get(), aW0); addSrv(w1.Get(), aW1); addSrv(wa.Get(), aWA);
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
                cl->Dispatch((L.K + 7u) / 8u, (L.N + 127u) / 128u, 1);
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
    bool SetStyle(int idx, ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca,
                  ID3D12GraphicsCommandList* cl, ID3D12Fence* fence, uint64_t& fv, HANDLE ev) {
        if (stylePaths.empty()) return true;
        idx = std::clamp(idx, 0, (int)stylePaths.size() - 1);
        if (idx == curStyleIdx) return true;
        std::vector<uint8_t> raw;
        const size_t expected = (size_t)S_TXT * DIM * 2u;
        if (!ReadFileBin(stylePaths[idx], raw) || raw.size() != expected) return false;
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
        return true;
    }

    bool SetResolution(int mode, ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca,
                       ID3D12GraphicsCommandList* cl, ID3D12Fence* fence, uint64_t& fv, HANDLE ev) {
        mode = std::clamp(mode, 0, 3);
        if (mode == curResMode) return true;
        if (origRopeCos.empty() || origRopeSin.empty() || origNoise.empty()) return false;

        uint32_t nW = 1920, nH = 1080, nHp = 1088, nPadTop = 4, nLatH = 68, nLatW = 120;
        if (mode == 1)      { nW = 1280; nH = 720; nHp = 720; nPadTop = 0; nLatH = 45; nLatW = 80; }
        else if (mode == 2) { nW = 960;  nH = 540; nHp = 544; nPadTop = 2; nLatH = 34; nLatW = 60; }
        else if (mode == 3) { nW = 1024; nH = 576; nHp = 576; nPadTop = 0; nLatH = 36; nLatW = 64; }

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

        if (!AllocScratchForDims(dev, nW, nHp, nSTot, true)) return false;
        W = nW; H = nH; Hp = nHp; padTop = nPadTop; latH = nLatH; latW = nLatW; S_IMG = nSImg; S_TOT = nSTot;
        curResMode = mode;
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
                DiffProfDispatch(cl, M, 1, 1, DPRec("quant_a", name, M, L.K));
                UavBar(cl);
            }
            uint32_t c[16] = { M, L.N, L.K, 0, dstBuf, L.buf, qOff, dstOff, L.wOff, L.sOff, mode, gateOff, L.K, L.N, sOffA, useW4A8 ? L.gsOff : 0u };
            cl->SetPipelineState(psoLin.Get()); SetCB(cl, c);
            uint32_t tSz = useSm610 ? 128u : cs62Tile;
            DiffProfDispatch(cl, (L.N + tSz - 1u) / tSz, (M + tSz - 1u) / tSz, 1, DPRec(useW4A8 ? "linear_w4a8" : "linear_w8a8", name, M, L.N, L.K, mode));
            UavBar(cl);
            return;
        }
        uint32_t c[16] = { M, L.N, L.K, srcBuf, dstBuf, L.buf, srcOff, dstOff, L.wOff, L.sOff, mode, gateOff, L.K, L.N, 0, 0 };
        cl->SetPipelineState(psoLin.Get()); SetCB(cl, c);
        uint32_t tileN = useSm610 ? 128u : cs62Tile;
        uint32_t tileM = useSm610 ? 128u : cs62Tile;
        DiffProfDispatch(cl, (L.N + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1, DPRec("linear_fp16", name, M, L.N, L.K, mode));
        UavBar(cl);
    }
    void RunLnAdaln(ID3D12GraphicsCommandList* cl, uint32_t M, uint32_t srcBuf, uint32_t srcOff, uint32_t dstBuf, uint32_t dstOff, uint32_t shiftOff, uint32_t scaleOff,
                    uint32_t qMode = 0, uint32_t qDstBuf = 0, uint32_t qDstOff = 0, uint32_t qScaleOff = 0) {
        uint32_t c[16] = { M, DIM, srcBuf, dstBuf, srcOff, dstOff, shiftOff, scaleOff, qMode, qDstBuf, qDstOff, qScaleOff, 0,0,0,0 };
        cl->SetPipelineState(psoLn.Get()); SetCB(cl, c);
        DiffProfDispatch(cl, M, 1, 1, DPRec(qMode ? "ln_adaln_quant" : "ln_adaln", "", M, DIM, qMode)); UavBar(cl);
    }
    void RunQkRope(ID3D12GraphicsCommandList* cl, uint32_t S, uint32_t tokOff, uint32_t bufIdx, uint32_t bufOff, uint32_t normOff) {
        uint32_t c[16] = { S, HEADS, tokOff, bufIdx, bufOff, normOff, aux.at("rope_cos"), aux.at("rope_sin"), 0,0,0,0,0,0,0,0 };
        cl->SetPipelineState(psoQk.Get()); SetCB(cl, c);
        DiffProfDispatch(cl, S, HEADS, 1, DPRec("qknorm_rope", "", S, HEADS, DIM / HEADS)); UavBar(cl);
    }
    void RunFlashAttn(ID3D12GraphicsCommandList* cl) {
        if (useSm610 && psoAttn128I8 && psoQuantQkv && S_TOT <= 5632u) {
            uint32_t qkvI8Sz = ((S_TOT * HEADS * 128u) + 255u) & ~255u;
            uint32_t scSz    = ((S_TOT * HEADS * 4u)   + 255u) & ~255u;
            uint32_t qOff = OFF_AQ;
            uint32_t kOff = qOff + qkvI8Sz;
            uint32_t vOff = kOff + qkvI8Sz;
            uint32_t qScOff = vOff + qkvI8Sz;
            uint32_t kScOff = qScOff + scSz;
            uint32_t vScOff = kScOff + scSz;
            uint32_t cq[16] = { S_TOT, HEADS, qOff, kOff, vOff, qScOff, kScOff, vScOff, 0,0,0,0,0,0,0,0 };
            cl->SetPipelineState(psoQuantQkv.Get()); SetCB(cl, cq);
            DiffProfDispatch(cl, S_TOT, HEADS, 3, DPRec("quant_qkv", "", S_TOT, HEADS, DIM / HEADS)); UavBar(cl);
            uint32_t ca[16] = { S_TOT, HEADS, qOff, kOff, vOff, 4u, OFF_A, qScOff, kScOff, vScOff, 0,0,0,0,0,0 };
            cl->SetPipelineState(psoAttn128I8.Get()); SetCB(cl, ca);
            DiffProfDispatch(cl, (S_TOT + 127u) / 128u, HEADS, 1, DPRec("flash_attn_bq128_i8", "", S_TOT, HEADS, DIM / HEADS)); UavBar(cl);
            return;
        }
        uint32_t c[16] = { S_TOT, HEADS, 2, 3, 4, 4, 0, 0, 0, OFF_A, 0,0,0,0,0,0 };
        if (useSm610 && psoAttn128 && S_TOT <= 5632u) {
            cl->SetPipelineState(psoAttn128.Get()); SetCB(cl, c);
            DiffProfDispatch(cl, (S_TOT + 127u) / 128u, HEADS, 1, DPRec("flash_attn_bq128", "", S_TOT, HEADS, DIM / HEADS)); UavBar(cl);
        } else {
            cl->SetPipelineState(psoAttn.Get()); SetCB(cl, c);
            DiffProfDispatch(cl, (S_TOT + flashBQ - 1) / flashBQ, HEADS, 1, DPRec("flash_attn_opt12", "", S_TOT, HEADS, DIM / HEADS)); UavBar(cl);
        }
    }
    void RunElem(ID3D12GraphicsCommandList* cl, uint32_t mode, uint32_t M, uint32_t tokOff, uint32_t srcBuf, uint32_t dstBuf, uint32_t srcOff, uint32_t dstOff, uint32_t auxBuf = 0, uint32_t auxOff = 0) {
        uint32_t c[16] = { mode, M, tokOff, srcBuf, dstBuf, srcOff, dstOff, auxBuf, auxOff, 0,0,0,0,0,0,0 };
        cl->SetPipelineState(psoElem.Get()); SetCB(cl, c);
        uint32_t thr = (mode == 0) ? M * 4608u : (mode == 1) ? M * 6144u : (mode == 2) ? M * 4608u : (mode == 3) ? M * 9216u : M;
        DiffProfDispatch(cl, (thr + 255) / 256, 1, 1, DPRec("elem_ops", "", mode, M)); UavBar(cl);
    }
    void RunConv(ID3D12GraphicsCommandList* cl, uint32_t op, uint32_t Cin, uint32_t Cout, uint32_t Hin, uint32_t Win, uint32_t Hout, uint32_t Wout, uint32_t stride,
                 uint32_t srcBuf, uint32_t dstBuf, uint32_t skipBuf, uint32_t flags, uint32_t wOff, uint32_t bOff = 0, uint32_t gnW = 0, uint32_t gnB = 0) {
        uint32_t c[16] = { op, Cin, Cout, Hin, Win, Hout, Wout, stride, srcBuf, dstBuf, skipBuf, flags, wOff, bOff, gnW, gnB };
        if (!forceCs62Conv && useSm610 && psoConvSm610 && (op == 0 || op == 1) && (Cin % 16 == 0) && (Cout % 16 == 0)) {
            cl->SetPipelineState(psoConvSm610.Get()); SetCB(cl, c);
            uint32_t tileW = (stride == 1u) ? 32u : 8u;
            DiffProfDispatch(cl, (Wout + tileW - 1u) / tileW, (Hout + 7u) / 8u, (Cout + 63u) / 64u, DPRec("conv2d_sm610", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
        } else if (!forceCs62Conv && useSm610 && psoConvC64 && op == 0 && stride == 1 && Cin == 64 && Cout == 64 && (Wout % 8 == 0) && ((flags & 16u) == 0)) {
            cl->SetPipelineState(psoConvC64.Get()); SetCB(cl, c);
            DiffProfDispatch(cl, Wout / 8, (Hout + 7) / 8, 1, DPRec("conv2d_c64", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
        } else {
            cl->SetPipelineState(psoConv.Get()); SetCB(cl, c);
            if ((op == 4 || op == 5) && ((Hin * Win) % 8u == 0u)) {
                uint32_t nGrp = (op == 4) ? 4u : 32u;
                uint32_t P = (op == 4) ? 32u : 16u;
                uint32_t c1[16] = { 6u, Cin, Cout, Hin, Win, Hout, Wout, nGrp, srcBuf, dstBuf, skipBuf, flags, P, OFF_ASCALE, gnW, gnB };
                SetCB(cl, c1);
                DiffProfDispatch(cl, P, nGrp, 1, DPRec("gn_stats", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
                UavBar(cl);
                uint32_t c2[16] = { 7u, Cin, Cout, Hin, Win, Hout, Wout, nGrp, srcBuf, dstBuf, skipBuf, flags, P, OFF_ASCALE, gnW, gnB };
                SetCB(cl, c2);
                DiffProfDispatch(cl, ((Hin * Win) / 8u + 255u) / 256u, Cin, 1, DPRec("gn_apply", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
            } else if (op == 4) DiffProfDispatch(cl, 4, 1, 1, DPRec("groupnorm", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
            else if (op == 5) DiffProfDispatch(cl, 32, 1, 1, DPRec("groupnorm", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
            else DiffProfDispatch(cl, ((Wout / 2) + 15) / 16, (Hout + 15) / 16, Cout, DPRec("conv2d_cs62", g_diffProf.convName, op, Cin, Cout, Hin, Win, Hout, Wout, flags));
        }
        UavBar(cl);
    }

    void RunVaeResnet(ID3D12GraphicsCommandList* cl, const std::string& pfx, uint32_t Cin, uint32_t Cout, uint32_t H_, uint32_t W_, uint32_t& cur) {
        uint32_t t1 = (cur + 1u) % 3u, t2 = (cur + 2u) % 3u;
        // 1. GN32 + SiLU
        g_diffProf.convName = pfx + ".norm1.weight";
        RunConv(cl, 5, Cin, Cin, H_, W_, H_, W_, 1, cur, t1, 0, (2u << 2), 0, 0, vae.at(pfx + ".norm1.weight"), vae.at(pfx + ".norm1.bias"));
        // 2. conv1 3x3 (FP16 W + bias)
        g_diffProf.convName = pfx + ".conv1.weight";
        RunConv(cl, 0, Cin, Cout, H_, W_, H_, W_, 1, t1, t2, 0, 1u | 16u, vae.at(pfx + ".conv1.weight"), vae.at(pfx + ".conv1.bias"));
        // 3. GN32 + SiLU
        g_diffProf.convName = pfx + ".norm2.weight";
        RunConv(cl, 5, Cout, Cout, H_, W_, H_, W_, 1, t2, t1, 0, (2u << 2), 0, 0, vae.at(pfx + ".norm2.weight"), vae.at(pfx + ".norm2.bias"));
        // 4. conv2 3x3 + shortcut/residual
        if (Cin != Cout) {
            g_diffProf.convName = pfx + ".conv_shortcut.weight";
            RunConv(cl, 1, Cin, Cout, H_, W_, H_, W_, 1, cur, t2, 0, 1u | 16u, vae.at(pfx + ".conv_shortcut.weight"), vae.at(pfx + ".conv_shortcut.bias"));
            g_diffProf.convName = pfx + ".conv2.weight";
            RunConv(cl, 0, Cout, Cout, H_, W_, H_, W_, 1, t1, cur, t2, 1u | 2u | 16u, vae.at(pfx + ".conv2.weight"), vae.at(pfx + ".conv2.bias"));
        } else {
            g_diffProf.convName = pfx + ".conv2.weight";
            RunConv(cl, 0, Cout, Cout, H_, W_, H_, W_, 1, t1, t2, cur, 1u | 2u | 16u, vae.at(pfx + ".conv2.weight"), vae.at(pfx + ".conv2.bias"));
            cur = t2;
        }
    }

    void RecordFullVaeEncoder(ID3D12GraphicsCommandList* c) {
        const uint32_t h0 = Hp, w0_ = W, h1 = Hp/2, w1_ = W/2, h2 = Hp/4, w2_ = W/4, h3 = Hp/8, w3_ = W/8;
        // conv_in: 3 -> 128 (3x3, s=1, FP16 W + bias)
        g_diffProf.convName = "encoder.conv_in.weight";
        RunConv(c, 0, 3, 128, h0, w0_, h0, w0_, 1, 0, 1, 0, 1u | 16u, vae.at("encoder.conv_in.weight"), vae.at("encoder.conv_in.bias"));
        uint32_t cur = 1;
        // down_blocks.0 (128, h0 x w0)
        RunVaeResnet(c, "encoder.down_blocks.0.resnets.0", 128, 128, h0, w0_, cur);
        RunVaeResnet(c, "encoder.down_blocks.0.resnets.1", 128, 128, h0, w0_, cur);
        g_diffProf.convName = "encoder.down_blocks.0.downsamplers.0.conv.weight";
        { uint32_t nxt = (cur + 1u) % 3u; RunConv(c, 0, 128, 128, h0, w0_, h1, w1_, 2, cur, nxt, 0, 1u | 16u | 32u, vae.at("encoder.down_blocks.0.downsamplers.0.conv.weight"), vae.at("encoder.down_blocks.0.downsamplers.0.conv.bias")); cur = nxt; }
        // down_blocks.1 (128 -> 256, h1 x w1)
        RunVaeResnet(c, "encoder.down_blocks.1.resnets.0", 128, 256, h1, w1_, cur);
        RunVaeResnet(c, "encoder.down_blocks.1.resnets.1", 256, 256, h1, w1_, cur);
        g_diffProf.convName = "encoder.down_blocks.1.downsamplers.0.conv.weight";
        { uint32_t nxt = (cur + 1u) % 3u; RunConv(c, 0, 256, 256, h1, w1_, h2, w2_, 2, cur, nxt, 0, 1u | 16u | 32u, vae.at("encoder.down_blocks.1.downsamplers.0.conv.weight"), vae.at("encoder.down_blocks.1.downsamplers.0.conv.bias")); cur = nxt; }
        // down_blocks.2 (256 -> 512, h2 x w2)
        RunVaeResnet(c, "encoder.down_blocks.2.resnets.0", 256, 512, h2, w2_, cur);
        RunVaeResnet(c, "encoder.down_blocks.2.resnets.1", 512, 512, h2, w2_, cur);
        g_diffProf.convName = "encoder.down_blocks.2.downsamplers.0.conv.weight";
        { uint32_t nxt = (cur + 1u) % 3u; RunConv(c, 0, 512, 512, h2, w2_, h3, w3_, 2, cur, nxt, 0, 1u | 16u | 32u, vae.at("encoder.down_blocks.2.downsamplers.0.conv.weight"), vae.at("encoder.down_blocks.2.downsamplers.0.conv.bias")); cur = nxt; }
        // down_blocks.3 (512, h3 x w3, no downsample)
        RunVaeResnet(c, "encoder.down_blocks.3.resnets.0", 512, 512, h3, w3_, cur);
        RunVaeResnet(c, "encoder.down_blocks.3.resnets.1", 512, 512, h3, w3_, cur);
        // mid_block.resnets.0
        RunVaeResnet(c, "encoder.mid_block.resnets.0", 512, 512, h3, w3_, cur);
        // mid_block.attentions.0 (single-head self-attention at h3 x w3, D=512)
        if (cur != 0u) { CopyUavToUav(c, b[0].Get(), 0, b[cur].Get(), 0, 512ull * h3 * w3_ * 2ull); cur = 0u; }
        g_diffProf.convName = "encoder.mid_block.attentions.0.group_norm.weight";
        RunConv(c, 5, 512, 512, h3, w3_, h3, w3_, 1, 0, 4, 0, 0, 0, 0, vae.at("encoder.mid_block.attentions.0.group_norm.weight"), vae.at("encoder.mid_block.attentions.0.group_norm.bias"));
        g_diffProf.convName = "encoder.mid_block.attentions.0.to_q.weight";
        RunConv(c, 1, 512, 512, h3, w3_, h3, w3_, 1, 4, 1, 0, 1u | 16u, vae.at("encoder.mid_block.attentions.0.to_q.weight"), vae.at("encoder.mid_block.attentions.0.to_q.bias"));
        g_diffProf.convName = "encoder.mid_block.attentions.0.to_k.weight";
        RunConv(c, 1, 512, 512, h3, w3_, h3, w3_, 1, 4, 2, 0, 1u | 16u, vae.at("encoder.mid_block.attentions.0.to_k.weight"), vae.at("encoder.mid_block.attentions.0.to_k.bias"));
        g_diffProf.convName = "encoder.mid_block.attentions.0.to_v.weight";
        RunConv(c, 1, 512, 512, h3, w3_, h3, w3_, 1, 4, 3, 0, 1u | 16u, vae.at("encoder.mid_block.attentions.0.to_v.weight"), vae.at("encoder.mid_block.attentions.0.to_v.bias"));
        {
            uint32_t N = h3 * w3_;
            uint32_t ca[16] = { N, 512u, 1u, 2u, 3u, 4u, 0,0, 0,0,0,0, 0,0,0,0 };
            if (!forceCs62Conv && useSm610 && psoVaeAttnSm610) {
                c->SetPipelineState(psoVaeAttnSm610.Get()); SetCB(c, ca);
                DiffProfDispatch(c, (N + 31u) / 32u, 1, 1, DPRec("vae_mid_attn_sm610", "encoder.mid_block.attentions.0", N, 512)); UavBar(c);
            } else {
                c->SetPipelineState(psoVaeAttn.Get()); SetCB(c, ca);
                DiffProfDispatch(c, (N + 15u) / 16u, 1, 1, DPRec("vae_mid_attn", "encoder.mid_block.attentions.0", N, 512)); UavBar(c);
            }
        }
        g_diffProf.convName = "encoder.mid_block.attentions.0.to_out.0.weight";
        RunConv(c, 1, 512, 512, h3, w3_, h3, w3_, 1, 4, 1, 0, 1u | 2u | 16u, vae.at("encoder.mid_block.attentions.0.to_out.0.weight"), vae.at("encoder.mid_block.attentions.0.to_out.0.bias"));
        cur = 1u;
        // mid_block.resnets.1
        RunVaeResnet(c, "encoder.mid_block.resnets.1", 512, 512, h3, w3_, cur);
        // conv_norm_out (GN32 + SiLU) -> conv_out (512->64 3x3) -> quant_conv[:32] (64->32 1x1) -> B0
        uint32_t t1 = (cur + 1u) % 3u, t2 = (cur + 2u) % 3u;
        g_diffProf.convName = "encoder.conv_norm_out.weight";
        RunConv(c, 5, 512, 512, h3, w3_, h3, w3_, 1, cur, t1, 0, (2u << 2), 0, 0, vae.at("encoder.conv_norm_out.weight"), vae.at("encoder.conv_norm_out.bias"));
        g_diffProf.convName = "encoder.conv_out.weight";
        RunConv(c, 0, 512, 64,  h3, w3_, h3, w3_, 1, t1, t2, 0, 1u | 16u, vae.at("encoder.conv_out.weight"), vae.at("encoder.conv_out.bias"));
        if (t2 == 0u) {
            g_diffProf.convName = "quant_conv.weight";
            RunConv(c, 1, 64, 32, h3, w3_, h3, w3_, 1, 0, 1, 0, 1u | 16u, vae.at("quant_conv.weight"), vae.at("quant_conv.bias"));
            CopyUavToUav(c, b[0].Get(), 0, b[1].Get(), 0, 32ull * h3 * w3_ * 2ull);
        } else {
            g_diffProf.convName = "quant_conv.weight";
            RunConv(c, 1, 64, 32, h3, w3_, h3, w3_, 1, t2, 0, 0, 1u | 16u, vae.at("quant_conv.weight"), vae.at("quant_conv.bias"));
        }
    }

    void RunTaefBlock(ID3D12GraphicsCommandList* cl, const std::string& pfx, uint32_t H_, uint32_t W_, bool hasPool, uint32_t& curBuf) {
        uint32_t alt = 1 - curBuf;
        if (hasPool) {
            g_diffProf.convName = pfx + ".pool.0.weight";
            RunConv(cl, 1, 64, 256, H_, W_, H_, W_, 1, curBuf, alt, 0, 0, taef.at(pfx + ".pool.0.weight"));
            g_diffProf.convName = pfx + ".pool.1.weight";
            RunConv(cl, 4, 256, 256, H_, W_, H_, W_, 1, alt, 2, 0, 0, 0, 0, taef.at(pfx + ".pool.1.weight"), taef.at(pfx + ".pool.1.bias"));
            g_diffProf.convName = pfx + ".pool.3.weight";
            RunConv(cl, 1, 256, 64, H_, W_, H_, W_, 1, 2, alt, curBuf, 2, taef.at(pfx + ".pool.3.weight"));
            curBuf = alt; alt = 1 - curBuf;
        }
        g_diffProf.convName = pfx + ".conv.0.weight";
        RunConv(cl, 0, 64, 64, H_, W_, H_, W_, 1, curBuf, alt, 0, 1 | (1<<2), taef.at(pfx + ".conv.0.weight"), taef.at(pfx + ".conv.0.bias"));
        g_diffProf.convName = pfx + ".conv.2.weight";
        RunConv(cl, 0, 64, 64, H_, W_, H_, W_, 1, alt, 2, 0, 1 | (1<<2), taef.at(pfx + ".conv.2.weight"), taef.at(pfx + ".conv.2.bias"));
        g_diffProf.convName = pfx + ".conv.4.weight";
        RunConv(cl, 0, 64, 64, H_, W_, H_, W_, 1, 2, alt, curBuf, 1 | 2 | (1<<2), taef.at(pfx + ".conv.4.weight"), taef.at(pfx + ".conv.4.bias"));
        curBuf = alt;
    }

    // [diffsync] copy rgb + gdepth (srcW x srcH) into private B4 IO area right away and wait so ring slot can be repacked.
    bool SnapshotInputs(ID3D12CommandQueue* q, ID3D12CommandAllocator* ca, ID3D12GraphicsCommandList* cl,
                        ID3D12Fence* fence, uint64_t& fv, HANDLE ev, ID3D12Resource* rgbSrc, ID3D12Resource* depSrc,
                        uint32_t srcW = 1920, uint32_t srcH = 1080) {
        if (rgbSrc || depSrc) {
            TransBuf(cl, b[4].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            if (rgbSrc) cl->CopyBufferRegion(b[4].Get(), OFF_RGB_IO, rgbSrc, 0, 3ull * srcH * srcW * 4ull);
            if (depSrc) cl->CopyBufferRegion(b[4].Get(), OFF_DEP_IO, depSrc, 0, 1ull * srcH * srcW * 4ull);
            TransBuf(cl, b[4].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        }
        if (FAILED(cl->Close())) { ca->Reset(); cl->Reset(ca, nullptr); return false; }
        ID3D12CommandList* ls[] = { cl }; q->ExecuteCommandLists(1, ls);
        uint64_t v = ++fv; bool ok = SUCCEEDED(q->Signal(fence, v));
        if (ok && fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); ok = WaitForSingleObject(ev, 10000) == WAIT_OBJECT_0; }
        ca->Reset(); cl->Reset(ca, nullptr);
        return ok;
    }

    void RecordDoubleBlock(ID3D12GraphicsCommandList* c, int i, uint32_t mImg, uint32_t mTxt) {
        g_diffProf.stage = "DiT"; g_diffProf.block = "D" + std::to_string(i);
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
        g_diffProf.stage = "DiT"; g_diffProf.block = "S" + std::to_string(i);
        const uint32_t VEC = DIM * 4u;
        std::string p = "s" + std::to_string(i) + ".";
        RunLnAdaln(c, S_TOT, 0, 0, 1, 0, mSng + 0*VEC, mSng + 1*VEC, useW8A8?1u:0u, 0, OFF_AQ, OFF_ASCALE);
        for (uint32_t ch = 0; ch < S_TOT; ch += 1792u) {
            uint32_t m = std::min<uint32_t>(1792u, S_TOT - ch);
            RunLinear(c, p + "qkv_mlp", m, 1, ch * DIM * 2u, 4, OFF_A, 0, 0, useW8A8, OFF_AQ + ch * DIM, OFF_ASCALE + ch * 4u);
            RunElem(c, 3, m, ch, 4, 1, OFF_A, OFF_B1_MLP + ch * 9216u * 2u);
        }
        RunQkRope(c, S_TOT, 0, 2, 0, aux.at(p + "norm_q"));
        RunQkRope(c, S_TOT, 0, 3, 0, aux.at(p + "norm_k"));
        RunFlashAttn(c);
        for (uint32_t ch = 0; ch < S_TOT; ch += 8448u) {
            uint32_t m = std::min<uint32_t>(8448u, S_TOT - ch);
            RunElem(c, 1, m, ch, 4, 2, OFF_A, 0, 1, OFF_B1_MLP + ch * 9216u * 2u);
            RunLinear(c, p + "to_out", m, 2, 0, 0, ch * DIM * 2u, 1, mSng + 2*VEC);
        }
    }

    void RecordEncoderAndInput(ID3D12GraphicsCommandList* c, ID3D12Resource* rgbSrc, ID3D12Resource* depSrc, uint32_t srcW, uint32_t srcH) {
        g_diffProf.stage = "FullVAE_Enc"; g_diffProf.block = "enc";
        const uint32_t h0 = Hp, w0_ = W, h1 = Hp/2, w1_ = W/2, h2 = Hp/4, w2_ = W/4, h3 = Hp/8, w3_ = W/8;
        if (rgbSrc || depSrc) {
            TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            if (rgbSrc) c->CopyBufferRegion(b[4].Get(), OFF_RGB_IO, rgbSrc, 0, 3ull * srcH * srcW * 4ull);
            if (depSrc) c->CopyBufferRegion(b[4].Get(), OFF_DEP_IO, depSrc, 0, 1ull * srcH * srcW * 4ull);
            TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        uint32_t c0[16] = { useFullVaeEnc ? 3u : 0u, W, H, Hp, OFF_RGB_IO, 0, 0, 0, srcW, srcH, padTop, 0, 0,0,0,0 };
        c->SetPipelineState(psoPrePost.Get()); SetCB(c, c0);
        DiffProfDispatch(c, ((W/2)+15)/16, (Hp+15)/16, 1, DPRec("prepost_rgb_in", "", W, H)); UavBar(c);

        if (useFullVaeEnc) {
            RecordFullVaeEncoder(c);
        } else {
            g_diffProf.convName = "encoder.0.weight";
            RunConv(c, 0, 3, 64, h0, w0_, h0, w0_, 1, 0, 1, 0, 1, taef.at("encoder.0.weight"), taef.at("encoder.0.bias"));
            uint32_t cur = 1; RunTaefBlock(c, "encoder.1", h0, w0_, false, cur);
            g_diffProf.convName = "encoder.2.weight";
            uint32_t nxt = 1 - cur; RunConv(c, 0, 64, 64, h0, w0_, h1, w1_, 2, cur, nxt, 0, 0, taef.at("encoder.2.weight")); cur = nxt;
            RunTaefBlock(c, "encoder.3", h1, w1_, false, cur); RunTaefBlock(c, "encoder.4", h1, w1_, false, cur); RunTaefBlock(c, "encoder.5", h1, w1_, false, cur);
            g_diffProf.convName = "encoder.6.weight";
            nxt = 1 - cur; RunConv(c, 0, 64, 64, h1, w1_, h2, w2_, 2, cur, nxt, 0, 0, taef.at("encoder.6.weight")); cur = nxt;
            RunTaefBlock(c, "encoder.7", h2, w2_, false, cur); RunTaefBlock(c, "encoder.8", h2, w2_, false, cur); RunTaefBlock(c, "encoder.9", h2, w2_, false, cur);
            g_diffProf.convName = "encoder.10.weight";
            nxt = 1 - cur; RunConv(c, 0, 64, 64, h2, w2_, h3, w3_, 2, cur, nxt, 0, 0, taef.at("encoder.10.weight")); cur = nxt;
            RunTaefBlock(c, "encoder.11", h3, w3_, true, cur); RunTaefBlock(c, "encoder.12", h3, w3_, true, cur); RunTaefBlock(c, "encoder.13", h3, w3_, true, cur);
            g_diffProf.convName = "encoder.14.weight";
            if (cur == 0) { RunConv(c, 0, 64, 32, h3, w3_, h3, w3_, 1, 0, 1, 0, 1, taef.at("encoder.14.weight"), taef.at("encoder.14.bias")); CopyUavToUav(c, b[0].Get(), 0, b[1].Get(), 0, 32u*h3*w3_*2u); }
            else { RunConv(c, 0, 64, 32, h3, w3_, h3, w3_, 1, 1, 0, 0, 1, taef.at("encoder.14.weight"), taef.at("encoder.14.bias")); }
            g_diffProf.convName = "encoder.14.weight";
        }
        uint32_t cp[16] = { 2, latH, latW, 0, aux.at("bn_m"), aux.at("bn_s"), 0,0,0,0,0,0,0,0,0,0 };
        c->SetPipelineState(psoDitIo.Get()); SetCB(c, cp); DiffProfDispatch(c, (128u * S_IMG + 255u) / 256u, 1, 1, DPRec("dit_io_pack_latent", "", W, H)); UavBar(c);

        // DepthAdapter
        uint32_t cd[16] = { 1, W, H, Hp, OFF_DEP_IO, 0, 0, 0, srcW, srcH, padTop, 0, 0,0,0,0 };
        c->SetPipelineState(psoPrePost.Get()); SetCB(c, cd); DiffProfDispatch(c, ((W/2)+15)/16, (Hp+15)/16, 1, DPRec("prepost_depth_in", "", W, H)); UavBar(c);
        g_diffProf.convName = "body.0.weight";
        RunConv(c, 0, 4,  32, h0, w0_, h1, w1_, 2, 1, 0, 0, 1|(2<<2), ad.at("body.0.weight"), ad.at("body.0.bias"));
        g_diffProf.convName = "body.2.weight";
        RunConv(c, 0, 32, 32, h1, w1_, h1, w1_, 1, 0, 1, 0, 1|(2<<2), ad.at("body.2.weight"), ad.at("body.2.bias"));
        g_diffProf.convName = "body.4.weight";
        RunConv(c, 0, 32, 64, h1, w1_, h2, w2_, 2, 1, 0, 0, 1|(2<<2), ad.at("body.4.weight"), ad.at("body.4.bias"));
        g_diffProf.convName = "body.6.weight";
        RunConv(c, 0, 64, 64, h2, w2_, h2, w2_, 1, 0, 1, 0, 1|(2<<2), ad.at("body.6.weight"), ad.at("body.6.bias"));
        g_diffProf.convName = "body.8.weight";
        RunConv(c, 0, 64, 96, h2, w2_, h3, w3_, 2, 1, 0, 0, 1|(2<<2), ad.at("body.8.weight"), ad.at("body.8.bias"));
        g_diffProf.convName = "body.10.weight";
        RunConv(c, 0, 96, 96, h3, w3_, h3, w3_, 1, 0, 1, 0, 1|(2<<2), ad.at("body.10.weight"), ad.at("body.10.bias"));
        g_diffProf.convName = "body.12.weight";
        RunConv(c, 0, 96, 128,h3, w3_, latH, latW, 2, 1, 0, 0, 1|(2<<2), ad.at("body.12.weight"), ad.at("body.12.bias"));
        g_diffProf.convName = "body.14.weight";
        RunConv(c, 0, 128,128,latH, latW, latH, latW, 1, 0, 1, 0, 1|(2<<2), ad.at("body.14.weight"), ad.at("body.14.bias"));
        g_diffProf.convName = "out.weight";
        RunConv(c, 1, 128,128,latH, latW, latH, latW, 1, 1, 0, 0, 1, ad.at("out.weight"), ad.at("out.bias"));
        CopyUavToUav(c, b[4].Get(), OFF_ADAPTER, b[0].Get(), 0, 128u * latH * latW * 2u);
        RunElem(c, 4, (S_TXT * DIM) / 2, 0, 0, 0, aux.at("txt_init"), 0);
        uint32_t ce[16] = { 0, latH, latW, OFF_ADAPTER, 0, aux.at("x_embedder"), aux.at("noise_seed0"), 0, 0,0,0,0,0,0,0,0 };
        c->SetPipelineState(psoDitIo.Get()); SetCB(c, ce); DiffProfDispatch(c, (S_IMG * 2u + 15u) / 16u, 1, 1, DPRec("dit_io_embed_img", "", W, H)); UavBar(c);
    }

    void RecordDecoderAndOutput(ID3D12GraphicsCommandList* c, ID3D12Resource* outDst, bool outputAsDelta, uint32_t srcW, uint32_t srcH) {
        g_diffProf.stage = "TAEF2_Dec"; g_diffProf.block = "dec";
        const uint32_t VEC = DIM * 4u;
        const uint32_t h0 = Hp, w0_ = W, h1 = Hp/2, w1_ = W/2, h2 = Hp/4, w2_ = W/4, h3 = Hp/8, w3_ = W/8;
        uint32_t mOut = aux.at("mod_out");
        uint32_t co[16] = { 1, latH, latW, mOut, mOut + VEC, aux.at("proj_out"), aux.at("noise_seed0"), aux.at("bn_m"), aux.at("bn_s"), 0,0,0,0,0,0,0 };
        c->SetPipelineState(psoDitIo.Get()); SetCB(c, co); DiffProfDispatch(c, (S_IMG + 7u) / 8u, 1, 1, DPRec("dit_io_proj_out", "", W, H)); UavBar(c);
        g_diffProf.convName = std::string("op") + std::to_string(2);
        RunConv(c, 2, 32, 32, h3, w3_, h3, w3_, 1, 1, 0, 0, 0, 0);
        g_diffProf.convName = "decoder.1.weight";
        RunConv(c, 0, 32, 64, h3, w3_, h3, w3_, 1, 0, 1, 0, 1|(1<<2), taef.at("decoder.1.weight"), taef.at("decoder.1.bias"));
        uint32_t cur = 1;
        RunTaefBlock(c, "decoder.3", h3, w3_, true, cur); RunTaefBlock(c, "decoder.4", h3, w3_, true, cur); RunTaefBlock(c, "decoder.5", h3, w3_, true, cur);
        g_diffProf.convName = std::string("op") + std::to_string(3);
        uint32_t nxt = 1 - cur; RunConv(c, 3, 64, 64, h3, w3_, h2, w2_, 1, cur, nxt, 0, 0, 0); cur = nxt; nxt = 1 - cur;
        g_diffProf.convName = "decoder.7.weight";
        RunConv(c, 0, 64, 64, h2, w2_, h2, w2_, 1, cur, nxt, 0, 0, taef.at("decoder.7.weight")); cur = nxt;
        RunTaefBlock(c, "decoder.8", h2, w2_, false, cur); RunTaefBlock(c, "decoder.9", h2, w2_, false, cur); RunTaefBlock(c, "decoder.10", h2, w2_, false, cur);
        g_diffProf.convName = std::string("op") + std::to_string(3);
        nxt = 1 - cur; RunConv(c, 3, 64, 64, h2, w2_, h1, w1_, 1, cur, nxt, 0, 0, 0); cur = nxt; nxt = 1 - cur;
        g_diffProf.convName = "decoder.12.weight";
        RunConv(c, 0, 64, 64, h1, w1_, h1, w1_, 1, cur, nxt, 0, 0, taef.at("decoder.12.weight")); cur = nxt;
        RunTaefBlock(c, "decoder.13", h1, w1_, false, cur); RunTaefBlock(c, "decoder.14", h1, w1_, false, cur); RunTaefBlock(c, "decoder.15", h1, w1_, false, cur);
        g_diffProf.convName = std::string("op") + std::to_string(3);
        nxt = 1 - cur; RunConv(c, 3, 64, 64, h1, w1_, h0, w0_, 1, cur, nxt, 0, 0, 0); cur = nxt; nxt = 1 - cur;
        g_diffProf.convName = "decoder.17.weight";
        RunConv(c, 0, 64, 64, h0, w0_, h0, w0_, 1, cur, nxt, 0, 0, taef.at("decoder.17.weight")); cur = nxt;
        RunTaefBlock(c, "decoder.18", h0, w0_, false, cur);
        g_diffProf.convName = "decoder.19.weight";
        if (cur == 0) { RunConv(c, 0, 64, 3, h0, w0_, h0, w0_, 1, 0, 1, 0, 1, taef.at("decoder.19.weight"), taef.at("decoder.19.bias")); CopyUavToUav(c, b[0].Get(), 0, b[1].Get(), 0, 3u*h0*w0_*2u); }
        else { RunConv(c, 0, 64, 3, h0, w0_, h0, w0_, 1, 1, 0, 0, 1, taef.at("decoder.19.weight"), taef.at("decoder.19.bias")); }
        g_diffProf.convName = "decoder.19.weight";
        uint32_t cf[16] = { 2, W, H, Hp, 0, OFF_OUT_IO, OFF_RGB_IO, outputAsDelta ? 1u : 0u, srcW, srcH, padTop, 0, 0,0,0,0 };
        c->SetPipelineState(psoPrePost.Get()); SetCB(c, cf);
        DiffProfDispatch(c, (((srcW + 1u) / 2u) + 15u) / 16u, (srcH + 15u) / 16u, 1, DPRec("prepost_out", "", W, H)); UavBar(c);
        if (outDst) { TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); c->CopyBufferRegion(outDst, 0, b[4].Get(), OFF_OUT_IO, 3ull * srcH * srcW * 4ull); TransBuf(c, b[4].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); }
    }

    // TDR-safe ASYNC chunked execution: 4 command lists (~0.9-1.1s max per packet at 1080p, 0.1-0.3s at 720p/540p)
    // submitted back-to-back with ZERO inter-stage CPU fence stalls (only 1 WaitForSingleObject at the end).
    bool RunChunkedAsync(ID3D12CommandQueue* q, ID3D12Fence* fence, uint64_t& fv, HANDLE ev,
                         ID3D12Resource* rgbSrc, ID3D12Resource* depSrc, ID3D12Resource* outDst,
                         ID3D12Fence* fIn, uint64_t waitIn, ID3D12Fence* fOut, uint64_t sigOut,
                         bool outputAsDelta, double& totalGpuMs, ID3D12QueryHeap* qh, ID3D12Resource* tsBuf, uint64_t tsFreq,
                         uint32_t srcW = 1920, uint32_t srcH = 1080) {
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

