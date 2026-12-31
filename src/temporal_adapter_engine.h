// OpenNR TemporalRGBAdapter Pure DX12 Engine (SM 6.10 LinAlg Matrix + cs_6_2 fallback)
// Resolution-independent (works on all plugin presets: 540p, 576p, 720p, 1080p).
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
#include <algorithm>

struct TemporalAdapterEngine {
    using ComPtrRes = Microsoft::WRL::ComPtr<ID3D12Resource>;
    bool useSm610 = false;
    bool isSlim = false;
    uint32_t maxW = 1920, maxH = 1080;
    uint64_t szW = 0;
    std::map<std::string, uint32_t> off;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> rs;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoPack, psoGnStats, psoGnApply, psoUpConcat, psoShuffle, psoConv, psoConvHalo;
    ComPtrRes wBuf;
    ComPtrRes b[5]; // B0..B3 NHWC FP16 scratch + stats, B4 FP32 NCHW IO (15ch in + 3ch out)

    static bool ReadBin(const std::string& p, std::vector<uint8_t>& out) {
        FILE* f = nullptr; if (fopen_s(&f, p.c_str(), "rb") || !f) return false;
        _fseeki64(f, 0, SEEK_END); long long s = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
        out.resize((size_t)s); bool ok = fread(out.data(), 1, (size_t)s, f) == (size_t)s; fclose(f); return ok;
    }
    static bool MkBuf(ID3D12Device* dev, uint64_t sz, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtrRes& o) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht;
        D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
        return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &r, st, nullptr, IID_PPV_ARGS(&o)));
    }
    void UavBar(ID3D12GraphicsCommandList* cl) {
        D3D12_RESOURCE_BARRIER u{}; u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cl->ResourceBarrier(1, &u);
    }
    void SetCB(ID3D12GraphicsCommandList* cl, const uint32_t c[16]) {
        cl->SetComputeRoot32BitConstants(0, 16, c, 0);
    }

    bool Load(ID3D12Device* dev, ID3D12CommandQueue* q, ID3D12CommandAllocator* ca, ID3D12GraphicsCommandList* cl,
              ID3D12Fence* fence, uint64_t& fv, HANDLE ev, const std::string& weightPrefix, const std::string& csoDir,
              bool wantSm610, uint32_t vendorId, std::string& err) {
        useSm610 = wantSm610;
        std::ifstream f(weightPrefix + ".plan.txt");
        if (!f) { err = "missing plan: " + weightPrefix + ".plan.txt"; return false; }
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line); std::string k; ss >> k;
            if (k == "size") ss >> szW;
            else { uint32_t o, b_; ss >> o >> b_; off[k] = o; }
        }
        if (!szW || off.empty()) { err = "incomplete plan"; return false; }
        isSlim = (off.count("enc1.conv1.weight") > 0);

        // Root sig: 16 root constants + 1 SRV (t0) + 5 UAVs (u0..u4)
        D3D12_DESCRIPTOR_RANGE rg[2] = {};
        rg[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 };
        rg[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 5, 0, 0, 1 };
        D3D12_ROOT_PARAMETER rp[2] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 16 };
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable = { 2, rg };
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 2; rsd.pParameters = rp;
        Microsoft::WRL::ComPtr<ID3DBlob> sig, eb;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &eb)) ||
            FAILED(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)))) {
            err = "CreateRootSignature failed"; return false;
        }

        auto mkPso = [&](const std::string& name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
            std::vector<uint8_t> bl;
            if (!ReadBin(csoDir + "\\" + name, bl)) return false;
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get();
            pd.CS.pShaderBytecode = bl.data(); pd.CS.BytecodeLength = bl.size();
            return SUCCEEDED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&outPso)));
        };

        if (!mkPso("PackUnshuffleCS.cso", psoPack) || !mkPso("GnStatsCS.cso", psoGnStats) ||
            !mkPso("GnApplyCS.cso", psoGnApply) || !mkPso("UpConcatCS.cso", psoUpConcat) ||
            !mkPso("ShuffleBlendCS.cso", psoShuffle)) {
            err = "failed loading ops CSOs"; return false;
        }

        if (useSm610) {
            const char* convName = (vendorId == 0x10DE) ? "conv_sm610_nvidia.cso" :
                                   (vendorId == 0x1002) ? "conv_sm610_amd.cso" : "conv_sm610_intel.cso";
            const char* haloName = (vendorId == 0x10DE) ? "conv_halo_sm610_nvidia.cso" :
                                   (vendorId == 0x1002) ? "conv_halo_sm610_amd.cso" : "conv_halo_sm610_intel.cso";
            mkPso(haloName, psoConvHalo);
            if (!mkPso(convName, psoConv)) {
                useSm610 = false;
                if (!mkPso("conv_cs62.cso", psoConv)) { err = "conv_cs62 failed"; return false; }
            }
        } else {
            if (!mkPso("conv_cs62.cso", psoConv)) { err = "conv_cs62 failed"; return false; }
        }

        auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
        uint64_t aW = align256(szW);
        // Max scratch sizes for up to 1080p (H/2*W/2 = 518,400 px * 128 ch * 2B = 132 MB)
        const uint64_t bSz[5] = {
            136ull << 20, // B0: up to 128ch @ H/2 x W/2
             72ull << 20, // B1: up to 64ch @ H/2 x W/2 (also holds e1 skip)
             72ull << 20, // B2: scratch / bot
             72ull << 20, // B3: scratch / stats at end
            152ull << 20  // B4: FP32 IO (15ch in + 3ch out @ up to 1080p)
        };
        if (!MkBuf(dev, aW, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, wBuf)) return false;
        for (int i = 0; i < 5; i++) {
            if (!MkBuf(dev, bSz[i], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, b[i])) return false;
        }

        // Upload weights
        std::vector<uint8_t> wData;
        if (!ReadBin(weightPrefix + ".bin", wData)) { err = "missing weights bin"; return false; }
        ComPtrRes up;
        if (!MkBuf(dev, aW, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up)) return false;
        void* p = nullptr; D3D12_RANGE rr{0,0}; up->Map(0, &rr, &p);
        memcpy(p, wData.data(), wData.size());
        up->Unmap(0, nullptr);
        cl->CopyBufferRegion(wBuf.Get(), 0, up.Get(), 0, wData.size());
        D3D12_RESOURCE_BARRIER tr{}; tr.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tr.Transition = { wBuf.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        cl->ResourceBarrier(1, &tr);
        cl->Close();
        ID3D12CommandList* l[] = { cl }; q->ExecuteCommandLists(1, l);
        uint64_t v = ++fv; q->Signal(fence, v);
        if (fence->GetCompletedValue() < v) { fence->SetEventOnCompletion(v, ev); WaitForSingleObject(ev, 30000); }
        ca->Reset(); cl->Reset(ca, nullptr);

        // Descriptor heap
        D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 6, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
        if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return false;
        UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        auto ch = heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_SHADER_RESOURCE_VIEW_DESC s{}; s.Format = DXGI_FORMAT_R32_TYPELESS; s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; s.Buffer.NumElements = (UINT)(aW / 4); s.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        dev->CreateShaderResourceView(wBuf.Get(), &s, ch); ch.ptr += inc;
        for (int i = 0; i < 5; i++) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            u.Buffer.NumElements = (UINT)(bSz[i] / 4); u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            dev->CreateUnorderedAccessView(b[i].Get(), nullptr, &u, ch); ch.ptr += inc;
        }
        return true;
    }

    static constexpr uint32_t STATS_OFF = 70u * 1024u * 1024u; // inside B3

    void RunConv(ID3D12GraphicsCommandList* cl, uint32_t Cin, uint32_t Cout, uint32_t Hin, uint32_t Win,
                 uint32_t Hout, uint32_t Wout, uint32_t stride, uint32_t kSize,
                 uint32_t srcBuf, uint32_t dstBuf, uint32_t skipBuf, uint32_t flags, const std::string& pfx) {
        uint32_t c[16] = { Cin, Cout, Hin, Win, Hout, Wout, stride, kSize, srcBuf, dstBuf, skipBuf, flags,
                           off.at(pfx + ".weight"), off.at(pfx + ".bias"), 0, 0 };
        if (useSm610 && psoConvHalo && stride == 1 && kSize == 3) {
            cl->SetPipelineState(psoConvHalo.Get()); SetCB(cl, c);
            cl->Dispatch((Wout + 15u) / 16u, (Hout + 7u) / 8u, (Cout + 63u) / 64u);
        } else {
            cl->SetPipelineState(psoConv.Get()); SetCB(cl, c);
            uint32_t bm = useSm610 ? 64u : 32u, bn = useSm610 ? 64u : 32u;
            cl->Dispatch((Hout * Wout + bm - 1) / bm, (Cout + bn - 1) / bn, 1);
        }
        UavBar(cl);
    }

    void RunGnSiLU(ID3D12GraphicsCommandList* cl, uint32_t H, uint32_t W_, uint32_t C,
                   uint32_t srcBuf, uint32_t dstBuf, const std::string& pfx) {
        uint32_t npix = H * W_;
        uint32_t cs[16] = { npix, C, srcBuf, 3, STATS_OFF, 0,0,0, 0,0,0,0, 0,0,0,0 };
        cl->SetPipelineState(psoGnStats.Get()); SetCB(cl, cs);
        cl->Dispatch(8, 16, 1); UavBar(cl);

        uint32_t ca[16] = { npix, C, srcBuf, dstBuf, 3, STATS_OFF, off.at(pfx + ".weight"), off.at(pfx + ".bias"), 0,0,0,0, 0,0,0,0 };
        cl->SetPipelineState(psoGnApply.Get()); SetCB(cl, ca);
        cl->Dispatch((npix + 255u) / 256u, 1, 1); UavBar(cl);
    }

    void RunResBlock(ID3D12GraphicsCommandList* cl, uint32_t H, uint32_t W_, uint32_t C,
                     uint32_t inOutBuf, uint32_t tmpA, uint32_t tmpB, const std::string& pfx) {
        RunGnSiLU(cl, H, W_, C, inOutBuf, tmpA, pfx + ".net.0");
        RunConv(cl, C, C, H, W_, H, W_, 1, 3, tmpA, tmpB, 0, 1, pfx + ".net.2");
        RunGnSiLU(cl, H, W_, C, tmpB, tmpA, pfx + ".net.3");
        RunConv(cl, C, C, H, W_, H, W_, 1, 3, tmpA, tmpB, inOutBuf, 1 | 2, pfx + ".net.5");
        // Result is in tmpB; caller tracks buffer index!
    }

    // Record full TemporalRGBAdapter forward pass for ANY (H, W) with H%2==0, W%2==0.
    // Inputs in B4[0..15*H*W*4), output written to B4[outOffBytes..outOffBytes+3*H*W*4).
    void RecordForward(ID3D12GraphicsCommandList* cl, uint32_t H, uint32_t W_, uint32_t outOffBytes) {
        ID3D12DescriptorHeap* hs[] = { heap.Get() };
        cl->SetDescriptorHeaps(1, hs);
        cl->SetComputeRootSignature(rs.Get());
        cl->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());

        uint32_t H2 = H / 2, W2 = W_ / 2;
        uint32_t H4 = (H2 + 1) / 2, W4 = (W2 + 1) / 2; // stride=2, pad=1, k=3 -> ceil(H2/2)

        // 1. PackUnshuffle(2): B4 -> B0 (80ch @ H2 x W2)
        uint32_t cp[16] = { H, W_, 0, 0, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
        cl->SetPipelineState(psoPack.Get()); SetCB(cl, cp);
        cl->Dispatch((W2 + 15u) / 16u, (H2 + 15u) / 16u, 1); UavBar(cl);

        if (isSlim) {
            // Slim 0.14M Zero-GroupNorm path (c_mid=32, c_bot=48): 10 fused convs + UpConcat + ShuffleBlend!
            // 2. stem: B0(80) -> B2(32) + SiLU
            RunConv(cl, 80, 32, H2, W2, H2, W2, 1, 3, 0, 2, 0, 1 | 4, "stem");
            // 3. enc1 SlimResBlock(32): B2 -> B0 (+SiLU) -> B1 (+Add B2) [e1 preserved in B1!]
            RunConv(cl, 32, 32, H2, W2, H2, W2, 1, 3, 2, 0, 0, 1 | 4, "enc1.conv1");
            RunConv(cl, 32, 32, H2, W2, H2, W2, 1, 3, 0, 1, 2, 1 | 2, "enc1.conv2");
            // 4. down: B1(32 @ H2xW2) -> B2(48 @ H4xW4, stride=2) + SiLU
            RunConv(cl, 32, 48, H2, W2, H4, W4, 2, 3, 1, 2, 0, 1 | 4, "down");
            // 5. bot SlimResBlock(48): B2 -> B0 (+SiLU) -> B3 (+Add B2)
            RunConv(cl, 48, 48, H4, W4, H4, W4, 1, 3, 2, 0, 0, 1 | 4, "bot.conv1");
            RunConv(cl, 48, 48, H4, W4, H4, W4, 1, 3, 0, 3, 2, 1 | 2, "bot.conv2");
            // 6. up_proj (1x1): B3(48 @ H4xW4) -> B2(32 @ H4xW4)
            RunConv(cl, 48, 32, H4, W4, H4, W4, 1, 1, 3, 2, 0, 1, "up_proj");
            // 7. Bilinear upsample B2(32 @ H4xW4) + concat e1(B1, 32 @ H2xW2) -> B0(64 @ H2xW2)
            uint32_t cu[16] = { H4, W4, H2, W2, 2, 1, 0, 32, 0,0,0,0, 0,0,0,0 };
            cl->SetPipelineState(psoUpConcat.Get()); SetCB(cl, cu);
            cl->Dispatch((W2 + 15u) / 16u, (H2 + 15u) / 16u, 1); UavBar(cl);
            // 8. fuse: B0(64) -> B2(32) + SiLU
            RunConv(cl, 64, 32, H2, W2, H2, W2, 1, 3, 0, 2, 0, 1 | 4, "fuse");
            // 9. dec1 SlimResBlock(32): B2 -> B0 (+SiLU) -> B1 (+Add B2)
            RunConv(cl, 32, 32, H2, W2, H2, W2, 1, 3, 2, 0, 0, 1 | 4, "dec1.conv1");
            RunConv(cl, 32, 32, H2, W2, H2, W2, 1, 3, 0, 1, 2, 1 | 2, "dec1.conv2");
            // 10. head: B1(32) -> B0(16)
            RunConv(cl, 32, 16, H2, W2, H2, W2, 1, 3, 1, 0, 0, 1, "head");
            // 11. PixelShuffle(2) + blend: B0(16 @ H2xW2) -> B4[outOffBytes]
            uint32_t csb[16] = { H, W_, 0, outOffBytes, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
            cl->SetPipelineState(psoShuffle.Get()); SetCB(cl, csb);
            cl->Dispatch((W_ + 15u) / 16u, (H + 15u) / 16u, 1); UavBar(cl);
            return;
        }

        // 2. stem: B0(80) -> B2(64) + SiLU
        RunConv(cl, 80, 64, H2, W2, H2, W2, 1, 3, 0, 2, 0, 1 | 4, "stem.0");

        // 3. enc1 ResBlock(64): B2 -> B1 (e1 preserved in B1!)
        RunResBlock(cl, H2, W2, 64, 2, 0, 1, "enc1");

        // 4. down: B1(64 @ H2xW2) -> B2(112 @ H4xW4, stride=2)
        RunConv(cl, 64, 112, H2, W2, H4, W4, 2, 3, 1, 2, 0, 1, "down");

        // 5. bot.0 ResBlock(112): B2 -> B0, bot.1 ResBlock(112): B0 -> B2
        RunResBlock(cl, H4, W4, 112, 2, 3, 0, "bot.0");
        RunResBlock(cl, H4, W4, 112, 0, 3, 2, "bot.1");

        // 6. up_proj (1x1): B2(112 @ H4xW4) -> B3(64 @ H4xW4)
        RunConv(cl, 112, 64, H4, W4, H4, W4, 1, 1, 2, 3, 0, 1, "up_proj");

        // 7. Bilinear upsample B3(64 @ H4xW4) + concat e1(B1, 64 @ H2xW2) -> B0(128 @ H2xW2)
        uint32_t cu[16] = { H4, W4, H2, W2, 3, 1, 0, 0, 0,0,0,0, 0,0,0,0 };
        cl->SetPipelineState(psoUpConcat.Get()); SetCB(cl, cu);
        cl->Dispatch((W2 + 15u) / 16u, (H2 + 15u) / 16u, 1); UavBar(cl);

        // 8. fuse: B0(128) -> B2(64) + SiLU
        RunConv(cl, 128, 64, H2, W2, H2, W2, 1, 3, 0, 2, 0, 1 | 4, "fuse.0");

        // 9. dec1 ResBlock(64): B2 -> B1
        RunResBlock(cl, H2, W2, 64, 2, 0, 1, "dec1");

        // 10. head: B1(64) -> B0(16)
        RunConv(cl, 64, 16, H2, W2, H2, W2, 1, 3, 1, 0, 0, 1, "head");

        // 11. PixelShuffle(2) + blend: B0(16 @ H2xW2) -> B4[outOffBytes] (3 @ HxW FP32)
        uint32_t csb[16] = { H, W_, 0, outOffBytes, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
        cl->SetPipelineState(psoShuffle.Get()); SetCB(cl, csb);
        cl->Dispatch((W_ + 15u) / 16u, (H + 15u) / 16u, 1); UavBar(cl);
    }
};
