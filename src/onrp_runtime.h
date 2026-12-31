// onrp_runtime.h - OpenNR HLSL backend runtime (D3D12). Loads an .onrp program (compiled by tools/onnx2onrp.py from an
// OpenNR ONNX) and records it as plain compute dispatches into a caller-provided command list (lag 0: same command
// list, same queue, same frame as the game's upscaler input). Shared by the plugin and harness/onrp_bench.cpp.
#pragma once
#include <d3d12.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>

namespace onrp {
using Microsoft::WRL::ComPtr;

enum IoKind : uint32_t { IO_IN = 0, IO_OUT = 1, IO_PARAM = 2 };
struct Io { std::string name; uint32_t kind = 0, slot = 0, rank = 0; int32_t dims[6] = {}; uint32_t numel = 0; };
struct Op { uint32_t shader, gx, gy, gz, flags; };
static constexpr uint32_t kMaxExt = 8, kRing = 64, kDescPerSet = 4 + kMaxExt;   // u0 arena R16, u1 arena R32, u2..u9 ext R32, u10 arena raw, u11 arena R16 window 2
static constexpr UINT64 kViewLim = 1ull << 27;   // max elements per buffer view

#pragma pack(push, 1)
struct FileHdr {
    char magic[4]; uint32_t version, nOps, nShaders, nIn, nOut; uint64_t arenaBytes, weightsBytes;
    uint32_t nParams, offIo, offSh, offOps, offW, offMeta, metaLen;
};
struct FileIo { char name[32]; uint32_t kind, slot, rank; int32_t dims[6]; uint32_t numel; };
#pragma pack(pop)

struct Program {
    std::vector<uint8_t> file;
    FileHdr h{};
    std::vector<Io> io;
    std::vector<Op> ops;
    std::vector<std::pair<const void*, size_t>> shaders;
    const uint8_t* weights = nullptr;
    std::string meta;
    bool Load(const wchar_t* path, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open .onrp"; return false; }
        file.assign(std::istreambuf_iterator<char>(f), {});
        if (file.size() < sizeof(FileHdr)) { err = "short file"; return false; }
        memcpy(&h, file.data(), sizeof h);
        if (memcmp(h.magic, "ONRP", 4) || h.version != 1) { err = "bad magic/version"; return false; }
        auto in = [&](uint64_t off, uint64_t n) { return off + n <= file.size(); };
        const uint32_t nio = h.nIn + h.nOut + h.nParams;
        if (!in(h.offIo, uint64_t(nio) * sizeof(FileIo)) || !in(h.offSh, uint64_t(h.nShaders) * 8) || !in(h.offOps, uint64_t(h.nOps) * sizeof(Op))
            || !in(h.offW, h.weightsBytes) || !in(h.offMeta, h.metaLen)) { err = "truncated"; return false; }
        for (uint32_t i = 0; i < nio; i++) {
            FileIo fi; memcpy(&fi, file.data() + h.offIo + i * sizeof(FileIo), sizeof fi);
            Io x; fi.name[31] = 0; x.name = fi.name; x.kind = fi.kind; x.slot = fi.slot; x.rank = fi.rank; memcpy(x.dims, fi.dims, sizeof x.dims); x.numel = fi.numel;
            if ((x.kind != IO_PARAM && x.slot >= kMaxExt) || (x.kind == IO_PARAM && x.slot + x.numel > 4)) { err = "bad io slot"; return false; }
            io.push_back(x);
        }
        for (uint32_t i = 0; i < h.nShaders; i++) {
            uint32_t o, s; memcpy(&o, file.data() + h.offSh + 8 * i, 4); memcpy(&s, file.data() + h.offSh + 8 * i + 4, 4);
            if (!in(o, s)) { err = "bad shader"; return false; }
            shaders.push_back({ file.data() + o, s });
        }
        ops.resize(h.nOps); memcpy(ops.data(), file.data() + h.offOps, h.nOps * sizeof(Op));
        for (auto& o : ops) if (o.shader >= h.nShaders || !o.gx || !o.gy || !o.gz || o.gx > 65535 || o.gy > 65535 || o.gz > 65535) { err = "bad op"; return false; }
        weights = file.data() + h.offW;
        meta.assign((const char*)file.data() + h.offMeta, h.metaLen);
        return true;
    }
    const Io* Find(const char* name, uint32_t kind) const {
        for (auto& x : io) if (x.kind == kind && x.name == name) return &x;
        return nullptr;
    }
};

struct Runner {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12RootSignature> rs;
    std::vector<ComPtr<ID3D12PipelineState>> pso;
    ComPtr<ID3D12Resource> arena, upload;
    ComPtr<ID3D12DescriptorHeap> heap; UINT incr = 0;
    const Program* p = nullptr;
    bool uploaded = false; uint64_t recorded = 0;

    static bool TypedR16Ok(ID3D12Device* d) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{ DXGI_FORMAT_R16_FLOAT };
        return SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs))
            && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD) && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
    }

    bool Init(ID3D12Device* d, const Program& prog, std::string& err) {
        dev = d; p = &prog;
        if (!TypedR16Ok(d)) { err = "R16_FLOAT typed UAV load not supported"; return false; }
        bool needs16 = false; for (auto& o : prog.ops) needs16 |= (o.flags & 2) != 0;
        if (needs16) {
            D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
            if (FAILED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4)) || !o4.Native16BitShaderOpsSupported) {
                err = "program uses native 16-bit shader ops, not supported by this device"; return false;
            }
        }
        D3D12_DESCRIPTOR_RANGE rg{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kDescPerSet, 0, 0, 0 };
        D3D12_ROOT_PARAMETER rp[2]{};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants.Num32BitValues = 4; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[1].DescriptorTable.NumDescriptorRanges = 1; rp[1].DescriptorTable.pDescriptorRanges = &rg;
        rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd{ 2, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        ComPtr<ID3DBlob> blob, eb;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &eb))
            || FAILED(d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs)))) { err = "root signature"; return false; }
        pso.resize(prog.shaders.size());
        for (size_t i = 0; i < prog.shaders.size(); i++) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{}; pd.pRootSignature = rs.Get();
            pd.CS = { prog.shaders[i].first, prog.shaders[i].second };
            HRESULT hr = d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso[i]));
            if (FAILED(hr)) { char b[96]; snprintf(b, sizeof b, "PSO %zu failed 0x%08lx", i, (unsigned long)hr); err = b; return false; }
        }
        auto buf = [&](D3D12_HEAP_TYPE ht, UINT64 bytes, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ComPtr<ID3D12Resource>& out) {
            D3D12_HEAP_PROPERTIES hp{ ht };
            D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, fl };
            return SUCCEEDED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&out)));
        };
        const UINT64 ab = (prog.h.arenaBytes + 255) & ~255ull;
        if (!buf(D3D12_HEAP_TYPE_DEFAULT, ab, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, arena)) { err = "arena alloc"; return false; }
        if (prog.h.weightsBytes) {
            if (!buf(D3D12_HEAP_TYPE_UPLOAD, prog.h.weightsBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, upload)) { err = "upload alloc"; return false; }
            void* mp = nullptr; D3D12_RANGE r0{ 0, 0 };
            if (FAILED(upload->Map(0, &r0, &mp))) { err = "upload map"; return false; }
            memcpy(mp, prog.weights, (size_t)prog.h.weightsBytes); upload->Unmap(0, nullptr);
        }
        D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kRing * kDescPerSet, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
        if (FAILED(d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) { err = "descriptor heap"; return false; }
        incr = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        return true;
    }

    UINT64 ArenaBytes() const { return p ? p->h.arenaBytes : 0; }

    // ext[slot] = buffer resource for that external slot (inputs read, outputs written; fp32 elements, NCHW, numel from the program).
    // The buffers must allow UAV and be in COMMON or UNORDERED_ACCESS state. Outputs are left in UNORDERED_ACCESS (a global UAV
    // barrier is recorded at the end); transition them yourself if a later pass reads them as SRV.
    void Record(ID3D12GraphicsCommandList* cl, ID3D12Resource* const ext[kMaxExt], const float params[4]) {
        const UINT set = UINT(recorded++ % kRing) * kDescPerSet;
        auto cpu = heap->GetCPUDescriptorHandleForHeapStart(); cpu.ptr += SIZE_T(set) * incr;
        auto gpu = heap->GetGPUDescriptorHandleForHeapStart(); gpu.ptr += UINT64(set) * incr;
        auto uav = [&](ID3D12Resource* r, DXGI_FORMAT f, UINT64 n, UINT i, UINT64 first = 0) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = f; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            u.Buffer.FirstElement = first; u.Buffer.NumElements = (UINT)(n < kViewLim ? n : kViewLim);
            if (f == DXGI_FORMAT_R32_TYPELESS) u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            auto h = cpu; h.ptr += SIZE_T(i) * incr; dev->CreateUnorderedAccessView(r, nullptr, &u, h);
        };
        uav(arena.Get(), DXGI_FORMAT_R16_FLOAT, p->h.arenaBytes / 2, 0);
        uav(arena.Get(), DXGI_FORMAT_R32_FLOAT, p->h.arenaBytes / 4, 1);
        for (UINT i = 0; i < kMaxExt; i++) {
            UINT64 n = 1; ID3D12Resource* r = ext ? ext[i] : nullptr;
            for (auto& x : p->io) if (x.kind != IO_PARAM && x.slot == i) n = x.numel;
            uav(r, DXGI_FORMAT_R32_FLOAT, r ? n : 1, 2 + i);
        }
        uav(arena.Get(), DXGI_FORMAT_R32_TYPELESS, (p->h.weightsBytes + 3) / 4 ? (p->h.weightsBytes + 3) / 4 : 1, 2 + kMaxExt);
        {   // second R16 window: covers the top of an arena larger than one view (same rule as the compiler)
            const UINT64 n16 = p->h.arenaBytes / 2, w1 = n16 > kViewLim ? n16 - kViewLim : 0;
            uav(arena.Get(), DXGI_FORMAT_R16_FLOAT, n16 - w1, 3 + kMaxExt, w1);
        }
        if (!uploaded && upload) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition.pResource = arena.Get();
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            cl->ResourceBarrier(1, &b);
            cl->CopyBufferRegion(arena.Get(), 0, upload.Get(), 0, p->h.weightsBytes);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            cl->ResourceBarrier(1, &b);
            uploaded = true;
        }
        ID3D12DescriptorHeap* hs[] = { heap.Get() };
        cl->SetDescriptorHeaps(1, hs);
        cl->SetComputeRootSignature(rs.Get());
        cl->SetComputeRootDescriptorTable(1, gpu);
        float prm[4] = { 0, 0, 0, 0 }; if (params) memcpy(prm, params, sizeof prm);
        cl->SetComputeRoot32BitConstants(0, 4, prm, 0);
        D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = nullptr;
        cl->ResourceBarrier(1, &ub);   // inputs written by earlier passes in this command list
        UINT cur = ~0u;
        for (size_t i = 0; i < p->ops.size(); i++) {
            const Op& o = p->ops[i];
            if ((o.flags & 1) && i) cl->ResourceBarrier(1, &ub);
            if (o.shader != cur) { cl->SetPipelineState(pso[o.shader].Get()); cur = o.shader; }
            cl->Dispatch(o.gx, o.gy, o.gz);
        }
        cl->ResourceBarrier(1, &ub);
    }
    // per-op timing helper for the bench: records op i only (caller handles barriers / timestamps)
    void RecordOp(ID3D12GraphicsCommandList* cl, size_t i) {
        const Op& o = p->ops[i]; cl->SetPipelineState(pso[o.shader].Get()); cl->Dispatch(o.gx, o.gy, o.gz);
    }
};
}   // namespace onrp
