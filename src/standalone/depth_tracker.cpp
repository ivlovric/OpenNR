#include "depth_tracker.h"
#include "depth_snapshot_policy.h"
#include "plugin_host.h"
#include "detours.h"

#include <algorithm>

namespace onr_sa {

DepthTracker& DepthTracker::Get() {
    static DepthTracker* inst = new DepthTracker(); return *inst;
}

typedef void (STDMETHODCALLTYPE* PFN_DX11_OMSetRenderTargets)(
    ID3D11DeviceContext*, UINT, ID3D11RenderTargetView* const*, ID3D11DepthStencilView*);
typedef void (STDMETHODCALLTYPE* PFN_DX11_OMSetRenderTargetsAndUAVs)(
    ID3D11DeviceContext*, UINT, ID3D11RenderTargetView* const*, ID3D11DepthStencilView*,
    UINT, UINT, ID3D11UnorderedAccessView* const*, const UINT*);
typedef void (STDMETHODCALLTYPE* PFN_DX11_DrawIndexed)(ID3D11DeviceContext*, UINT, UINT, INT);
typedef void (STDMETHODCALLTYPE* PFN_DX11_Draw)(ID3D11DeviceContext*, UINT, UINT);
typedef void (STDMETHODCALLTYPE* PFN_DX11_DrawIndexedInstanced)(ID3D11DeviceContext*, UINT, UINT, UINT, INT, UINT);
typedef void (STDMETHODCALLTYPE* PFN_DX11_DrawInstanced)(ID3D11DeviceContext*, UINT, UINT, UINT, UINT);
typedef void (STDMETHODCALLTYPE* PFN_DX11_ClearDSV)(ID3D11DeviceContext*, ID3D11DepthStencilView*, UINT, FLOAT, UINT8);

static PFN_DX11_OMSetRenderTargets        o_dx11_OMSetRT = nullptr;
static PFN_DX11_OMSetRenderTargetsAndUAVs o_dx11_OMSetRTUAV = nullptr;
static PFN_DX11_DrawIndexed               o_dx11_DrawIndexed = nullptr;
static PFN_DX11_Draw                      o_dx11_Draw = nullptr;
static PFN_DX11_DrawIndexedInstanced      o_dx11_DrawIndexedInst = nullptr;
static PFN_DX11_DrawInstanced             o_dx11_DrawInst = nullptr;
static PFN_DX11_ClearDSV                  o_dx11_ClearDSV = nullptr;

static void STDMETHODCALLTYPE hk_dx11_OMSetRT(ID3D11DeviceContext* ctx, UINT n, ID3D11RenderTargetView* const* rtvs, ID3D11DepthStencilView* dsv) {
    DepthTracker::Get().OnDX11OMSetRenderTargets(ctx, dsv);
    o_dx11_OMSetRT(ctx, n, rtvs, dsv);
}

static void STDMETHODCALLTYPE hk_dx11_OMSetRTUAV(ID3D11DeviceContext* ctx, UINT n, ID3D11RenderTargetView* const* rtvs, ID3D11DepthStencilView* dsv,
                                                 UINT uavStart, UINT numUavs, ID3D11UnorderedAccessView* const* uavs, const UINT* counts) {
    DepthTracker::Get().OnDX11OMSetRenderTargets(ctx, dsv);
    o_dx11_OMSetRTUAV(ctx, n, rtvs, dsv, uavStart, numUavs, uavs, counts);
}

static void STDMETHODCALLTYPE hk_dx11_DrawIndexed(ID3D11DeviceContext* ctx, UINT idxCount, UINT startIdx, INT baseVtx) {
    DepthTracker::Get().OnDX11Draw(ctx, idxCount > 3 ? 1 : 0);
    o_dx11_DrawIndexed(ctx, idxCount, startIdx, baseVtx);
}

static void STDMETHODCALLTYPE hk_dx11_Draw(ID3D11DeviceContext* ctx, UINT vtxCount, UINT startVtx) {
    DepthTracker::Get().OnDX11Draw(ctx, vtxCount > 3 ? 1 : 0);
    o_dx11_Draw(ctx, vtxCount, startVtx);
}

static void STDMETHODCALLTYPE hk_dx11_DrawIndexedInst(ID3D11DeviceContext* ctx, UINT idxCount, UINT instCount, UINT startIdx, INT baseVtx, UINT startInst) {
    DepthTracker::Get().OnDX11Draw(ctx, (idxCount > 3 && instCount > 0) ? instCount : 0);
    o_dx11_DrawIndexedInst(ctx, idxCount, instCount, startIdx, baseVtx, startInst);
}

static void STDMETHODCALLTYPE hk_dx11_DrawInst(ID3D11DeviceContext* ctx, UINT vtxCount, UINT instCount, UINT startVtx, UINT startInst) {
    DepthTracker::Get().OnDX11Draw(ctx, (vtxCount > 3 && instCount > 0) ? instCount : 0);
    o_dx11_DrawInst(ctx, vtxCount, instCount, startVtx, startInst);
}

static void STDMETHODCALLTYPE hk_dx11_ClearDSV(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv, UINT flags, FLOAT depth, UINT8 stencil) {
    if (flags & D3D11_CLEAR_DEPTH) {
        DepthTracker::Get().OnDX11ClearDepthStencilView(ctx, dsv);
    }
    o_dx11_ClearDSV(ctx, dsv, flags, depth, stencil);
}

void DepthTracker::InstallDX11ContextHooks(ID3D11DeviceContext* ctx) {
    std::lock_guard<std::mutex> lk(m_mx11);
    if (m_dx11Hooked || !ctx) return;
    void** vt = *(void***)ctx;
    o_dx11_DrawIndexed    = (PFN_DX11_DrawIndexed)vt[12];
    o_dx11_Draw           = (PFN_DX11_Draw)vt[13];
    o_dx11_DrawIndexedInst= (PFN_DX11_DrawIndexedInstanced)vt[20];
    o_dx11_DrawInst       = (PFN_DX11_DrawInstanced)vt[21];
    o_dx11_OMSetRT        = (PFN_DX11_OMSetRenderTargets)vt[33];
    o_dx11_OMSetRTUAV     = (PFN_DX11_OMSetRenderTargetsAndUAVs)vt[34];
    o_dx11_ClearDSV       = (PFN_DX11_ClearDSV)vt[53];

    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());
    DetourAttach(&(PVOID&)o_dx11_DrawIndexed, hk_dx11_DrawIndexed);
    DetourAttach(&(PVOID&)o_dx11_Draw, hk_dx11_Draw);
    DetourAttach(&(PVOID&)o_dx11_DrawIndexedInst, hk_dx11_DrawIndexedInst);
    DetourAttach(&(PVOID&)o_dx11_DrawInst, hk_dx11_DrawInst);
    DetourAttach(&(PVOID&)o_dx11_OMSetRT, hk_dx11_OMSetRT);
    DetourAttach(&(PVOID&)o_dx11_OMSetRTUAV, hk_dx11_OMSetRTUAV);
    DetourAttach(&(PVOID&)o_dx11_ClearDSV, hk_dx11_ClearDSV);
    LONG r = DetourTransactionCommit();
    m_dx11Hooked = (r == NO_ERROR);
    Log("DX11 DepthTracker hooks installed: %s (err=%ld)", m_dx11Hooked ? "OK" : "FAIL", r);
}

void DepthTracker::OnDX11OMSetRenderTargets(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv) {
    if (!ctx || ctx->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE) return;
    if (!dsv) {
        std::lock_guard<std::mutex> lk(m_mx11);
        m_dx11BoundTex = nullptr;
        return;
    }
    ComPtr<ID3D11Resource> res;
    dsv->GetResource(&res);
    ComPtr<ID3D11Texture2D> tex;
    if (!res || FAILED(res.As(&tex)) || !tex) return;

    D3D11_TEXTURE2D_DESC desc{};
    tex->GetDesc(&desc);
    if (desc.SampleDesc.Count > 1) { m_dx11MsaaBinds.fetch_add(1); return; }

    std::lock_guard<std::mutex> lk(m_mx11);
    m_dx11BoundTex = tex.Get();
    for (auto& e : m_dx11Entries) {
        if (e.tex == tex.Get()) {
            e.liveRef = tex;
            return;
        }
    }
    DX11Entry e{};
    e.tex = tex.Get();
    e.liveRef = tex;
    e.width = desc.Width;
    e.height = desc.Height;
    e.format = desc.Format;
    e.mipLevels = desc.MipLevels;
    e.arraySize = desc.ArraySize;
    e.samples = desc.SampleDesc.Count;
    m_dx11Entries.push_back(std::move(e));
}

void DepthTracker::OnDX11Draw(ID3D11DeviceContext* ctx, uint32_t drawWeight) {
    if (ctx && drawWeight && ctx->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE) m_dx11DeferredDraws.fetch_add(1);
    if (!drawWeight || !ctx || ctx->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE) return;
    std::lock_guard<std::mutex> lk(m_mx11);
    if (!m_dx11BoundTex) return;
    for (auto& e : m_dx11Entries) {
        if (e.tex == m_dx11BoundTex) {
            e.draws += drawWeight;
            e.drawsSinceClear += drawWeight;
            return;
        }
    }
}

void DepthTracker::OnDX11ClearDepthStencilView(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv) {
    if (!dsv || !ctx) return;
    if (ctx->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE) { m_dx11DeferredClears.fetch_add(1); return; }
    if (!PluginHost::Get().Config().copyDepthBeforeClear) return;

    ComPtr<ID3D11Resource> res;
    dsv->GetResource(&res);
    ComPtr<ID3D11Texture2D> tex;
    if (!res || FAILED(res.As(&tex)) || !tex) return;
    D3D11_TEXTURE2D_DESC desc{};
    tex->GetDesc(&desc);

    ComPtr<ID3D11Texture2D> snapDst;
    {
        std::lock_guard<std::mutex> lk(m_mx11);
        for (auto& e : m_dx11Entries) {
            if (e.tex == tex.Get()) {
                e.clears++;
                // [prey-depth 2026-12-30] was: e.draws >= 10 && e.draws >= e.drawsAtSnapshot, with e.draws cumulative
                // over the frame, so a second clear with no draws in between (>= is true when equal) copied the
                // already-cleared texture (zeros with reversed-Z) over the good snapshot.
                const uint32_t segDraws = e.drawsSinceClear;
                e.drawsSinceClear = 0;
                if (DepthSnapshotShouldReplace(segDraws, e.snapshotSegmentDraws, e.snapshotValid)) {
                    if (e.preClearSnapshot && (e.snapMipLevels != desc.MipLevels || e.snapArraySize != desc.ArraySize))
                        e.preClearSnapshot.Reset();
                    if (!e.preClearSnapshot) {
                        ComPtr<ID3D11Device> dev;
                        ctx->GetDevice(&dev);
                        D3D11_TEXTURE2D_DESC td{};
                        tex->GetDesc(&td);
                        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
                        td.CPUAccessFlags = 0;
                        td.MiscFlags = 0;
                        // Same mip/array counts as the source, otherwise CopyResource rejects the copy and the
                        // snapshot would stay empty.
                        td.MipLevels = desc.MipLevels;
                        td.ArraySize = desc.ArraySize;
                        td.Format = MakeTypelessDepthFormat(td.Format);
                        if (dev) dev->CreateTexture2D(&td, nullptr, &e.preClearSnapshot);
                    }
                    if (e.preClearSnapshot) {
                        e.snapMipLevels = desc.MipLevels;
                        e.snapArraySize = desc.ArraySize;
                        e.drawsAtSnapshot = e.draws;
                        e.snapshotSegmentDraws = segDraws;
                        e.snapshotValid = true;
                        e.snapshotsTaken++;
                        snapDst = e.preClearSnapshot;
                    }
                } else if (e.snapshotValid) {
                    e.snapshotsKept++;
                }
                break;
            }
        }
    }
    if (snapDst) {
        ctx->CopyResource(snapDst.Get(), tex.Get());
    }
}


// [depth-content 2026-12-30] CPU readback of a small grid of depth samples (min/max), so the log shows whether a
// candidate's live texture or snapshot holds real depth or is constant. Staging copies are legal while the
// texture is bound as a DSV. Returns false if the texture cannot be read.
static bool ReadDepthContent(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex, float& mn, float& mx, uint32_t& bindFlags) {
    if (!dev || !ctx || !tex) return false;
    D3D11_TEXTURE2D_DESC d{};
    tex->GetDesc(&d);
    bindFlags = d.BindFlags;
    if (d.SampleDesc.Count > 1 || d.Width == 0 || d.Height == 0) return false;
    if ((uint64_t)d.Width * d.Height > 4096ull * 4096ull) return false;
    D3D11_TEXTURE2D_DESC sd = d;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    sd.MiscFlags = 0;
    sd.MipLevels = 1;
    sd.ArraySize = 1;
    ComPtr<ID3D11Texture2D> stg;
    if (FAILED(dev->CreateTexture2D(&sd, nullptr, &stg))) return false;
    ctx->CopySubresourceRegion(stg.Get(), 0, 0, 0, 0, tex, 0, nullptr);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(stg.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    mn = 3.4e38f; mx = -3.4e38f;
    const UINT gx = 64, gy = 36;
    for (UINT iy = 0; iy < gy; ++iy) {
        UINT y = (UINT)(((uint64_t)iy * (d.Height - 1)) / (gy - 1));
        const uint8_t* row = (const uint8_t*)m.pData + (size_t)y * m.RowPitch;
        for (UINT ix = 0; ix < gx; ++ix) {
            UINT x = (UINT)(((uint64_t)ix * (d.Width - 1)) / (gx - 1));
            float v = 0.0f;
            switch (d.Format) {
            case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32_FLOAT:
            case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
                v = ((const float*)row)[d.Format == DXGI_FORMAT_R32G8X24_TYPELESS || d.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT || d.Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS ? x * 2 : x];
                break;
            case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
                v = (float)(((const uint32_t*)row)[x] & 0xFFFFFFu) / 16777215.0f;
                break;
            case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_UNORM:
                v = (float)((const uint16_t*)row)[x] / 65535.0f;
                break;
            default:
                ctx->Unmap(stg.Get(), 0);
                return false;
            }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    ctx->Unmap(stg.Get(), 0);
    return true;
}

ID3D11Texture2D* DepthTracker::ResolveDX11DepthForFrame(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                                                        uint32_t bbW, uint32_t bbH,
                                                        std::vector<DepthCandidateInfo>& outCandidates,
                                                        int& outSelectedIdx) {
    std::lock_guard<std::mutex> lk(m_mx11);
    outCandidates.clear();
    outSelectedIdx = -1;

    const auto& cfg = PluginHost::Get().Config();
    int bestIdx = -1;
    uint64_t bestScore = 0;

    for (size_t i = 0; i < m_dx11Entries.size(); ++i) {
        const auto& e = m_dx11Entries[i];
        if (!e.liveRef && !e.preClearSnapshot) continue;
        bool exactMatch = (e.width == bbW && e.height == bbH);
        bool aspectMatch = (bbH > 0 && e.height > 0) &&
            std::abs((float)e.width / (float)e.height - (float)bbW / (float)bbH) < 0.05f &&
            e.width >= bbW / 2 && e.height >= bbH / 2;

        if (!cfg.allowNonViewportDepth && !exactMatch && !aspectMatch) continue;

        DepthCandidateInfo info{};
        info.index = (uint32_t)i;
        info.width = e.width;
        info.height = e.height;
        info.format = e.format;
        info.draws = e.draws;
        info.clears = e.clears;
        info.fromPreClearSnapshot = (e.preClearSnapshot != nullptr && e.drawsAtSnapshot > 0);
        outCandidates.push_back(info);

        uint64_t score = (uint64_t)e.draws + (exactMatch ? 1000000ULL : 0ULL) + (uint64_t)e.width * e.height / 1000ULL;
        if (e.draws > 0 && score > bestScore) {
            bestScore = score;
            bestIdx = (int)i;
        }
    }

    // Rate-limited content check (every 120 frames): min/max of the live texture and of the snapshot.
    ++m_dx11ContentFrame;
    if (dev && ctx && (m_dx11ContentFrame % 120) == 1) {
        for (auto& c : outCandidates) {
            if (c.index >= m_dx11Entries.size()) continue;
            auto& e = m_dx11Entries[c.index];
            float mn = 0, mx = 0; uint32_t bf = 0;
            if (e.liveRef && ReadDepthContent(dev, ctx, e.liveRef.Get(), mn, mx, bf)) {
                e.liveMin = mn; e.liveMax = mx; e.bindFlags = bf;
                e.liveContent = (mx - mn) > 1e-7f ? 1 : 0;
            }
            if (e.preClearSnapshot && e.drawsAtSnapshot > 0 && ReadDepthContent(dev, ctx, e.preClearSnapshot.Get(), mn, mx, bf)) {
                e.snapMin = mn; e.snapMax = mx;
            }
        }
        m_dx11ContentFresh = true;
    }

    const bool manual = cfg.manualDepthIndex >= 0 && cfg.manualDepthIndex < (int)m_dx11Entries.size();
    int chosen = manual ? cfg.manualDepthIndex : bestIdx;
    // Auto: if the score winner is known to be constant and another full-size candidate is known to have
    // real depth content, prefer that one (Prey: #0 1920x1080 R24G8 has the best score but is empty).
    m_dx11AutoSwitched = false;
    if (!manual && chosen >= 0 && chosen < (int)m_dx11Entries.size() && m_dx11Entries[chosen].liveContent == 0) {
        int alt = -1; uint64_t altScore = 0;
        for (const auto& c : outCandidates) {
            if ((int)c.index == chosen || c.index >= m_dx11Entries.size()) continue;
            const auto& e = m_dx11Entries[c.index];
            if (e.liveContent != 1 || c.draws == 0) continue;
            if (!(e.width == bbW && e.height == bbH)) continue;
            uint64_t score = (uint64_t)c.draws;
            if (alt < 0 || score > altScore) { alt = (int)c.index; altScore = score; }
        }
        if (alt >= 0) {
            if (alt != m_dx11AutoLastAlt) Log("DX11 depth auto: #%d is constant, using #%d which has depth content", chosen, alt);
            m_dx11AutoLastAlt = alt;
            chosen = alt;
            m_dx11AutoSwitched = true;
        }
    }

    ID3D11Texture2D* result = nullptr;
    if (chosen >= 0 && chosen < (int)m_dx11Entries.size()) {
        auto& e = m_dx11Entries[chosen];
        result = (e.preClearSnapshot && e.drawsAtSnapshot > 0) ? e.preClearSnapshot.Get() : e.liveRef.Get();
        outSelectedIdx = chosen;
        for (auto& c : outCandidates) {
            if ((int)c.index == chosen) c.selected = true;
        }
    }

    LogDX11DepthCandidates(outCandidates, chosen, cfg.manualDepthIndex, bbW, bbH);

    for (auto& e : m_dx11Entries) {
        e.draws = 0;
        e.drawsAtSnapshot = 0;
        e.clears = 0;
        e.drawsSinceClear = 0;
        e.snapshotSegmentDraws = 0;
        e.snapshotValid = false;
        e.snapshotsTaken = 0;
        e.snapshotsKept = 0;
        e.liveRef.Reset();
    }
    if (m_dx11Entries.size() > 64) m_dx11Entries.clear();
    m_dx11BoundTex = nullptr;
    return result;
}

void DepthTracker::LogDX11DepthCandidates(const std::vector<DepthCandidateInfo>& cands, int chosen, int manualIndex,
                                          uint32_t bbW, uint32_t bbH) {
    // Rate limited: on a change of the selection (index, mode, candidate set) and otherwise every 600 frames.
    ++m_dx11LogFrame;
    uint64_t sig = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
    mix((uint64_t)(chosen + 1));
    mix((uint64_t)(manualIndex + 1));
    for (const auto& c : cands) { mix(c.index); mix(c.width); mix(c.height); mix((uint64_t)c.format); mix(c.fromPreClearSnapshot ? 1 : 0); }
    const bool changed = !m_dx11LogInit || sig != m_dx11LogSig;
    if (!changed && (m_dx11LogFrame % 600) != 0) return;
    m_dx11LogInit = true;
    m_dx11LogSig = sig;
    const bool manual = manualIndex >= 0 && manualIndex < (int)m_dx11Entries.size();
    Log("DX11 depth select frame %llu (%s): selected #%d mode=%s manualDepthIndex=%d backbuffer %ux%u candidates %zu | ignored deferred draws %u deferred clears %u msaa binds %u",
        (unsigned long long)m_dx11LogFrame, changed ? "changed" : "periodic", chosen, manual ? "manual" : "auto",
        manualIndex, bbW, bbH, cands.size(),
        m_dx11DeferredDraws.load(), m_dx11DeferredClears.load(), m_dx11MsaaBinds.load());
    for (const auto& c : cands) {
        const DX11Entry* e = (c.index < m_dx11Entries.size()) ? &m_dx11Entries[c.index] : nullptr;
        const bool snapUsed = e && chosen == (int)c.index && e->preClearSnapshot && e->drawsAtSnapshot > 0;
        Log("DX11 depth cand #%u: %ux%u fmt=%u mips=%u array=%u draws=%u clears=%u snapshot=%s snapSegmentDraws=%u snapshots=%u keptOnClear=%u bind=0x%x live=%s[%.6f..%.6f] snapContent=[%.6f..%.6f]%s%s",
            c.index, c.width, c.height, (unsigned)c.format,
            e ? e->mipLevels : 0u, e ? e->arraySize : 0u, c.draws, c.clears,
            c.fromPreClearSnapshot ? "yes" : "no",
            e ? e->snapshotSegmentDraws : 0u, e ? e->snapshotsTaken : 0u, e ? e->snapshotsKept : 0u,
            e ? e->bindFlags : 0u,
            e ? (e->liveContent == 1 ? "varied" : (e->liveContent == 0 ? "constant" : "unknown")) : "unknown",
            e ? e->liveMin : 0.0f, e ? e->liveMax : 0.0f, e ? e->snapMin : 0.0f, e ? e->snapMax : 0.0f,
            c.selected ? " [selected]" : "", snapUsed ? " [snapshot used]" : (c.selected ? " [live texture used]" : ""));
    }
}

typedef void (STDMETHODCALLTYPE* PFN_DX12_CreateDSV)(
    ID3D12Device*, ID3D12Resource*, const D3D12_DEPTH_STENCIL_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
typedef void (STDMETHODCALLTYPE* PFN_DX12_OMSetRT)(
    ID3D12GraphicsCommandList*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*);
typedef void (STDMETHODCALLTYPE* PFN_DX12_DrawInstanced)(ID3D12GraphicsCommandList*, UINT, UINT, UINT, UINT);
typedef void (STDMETHODCALLTYPE* PFN_DX12_DrawIndexedInstanced)(ID3D12GraphicsCommandList*, UINT, UINT, UINT, INT, UINT);
typedef void (STDMETHODCALLTYPE* PFN_DX12_ClearDSV)(
    ID3D12GraphicsCommandList*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, FLOAT, UINT8, UINT, const D3D12_RECT*);

static PFN_DX12_CreateDSV            o_dx12_CreateDSV = nullptr;
static PFN_DX12_OMSetRT              o_dx12_OMSetRT = nullptr;
static PFN_DX12_DrawInstanced        o_dx12_DrawInst = nullptr;
static PFN_DX12_DrawIndexedInstanced o_dx12_DrawIdxInst = nullptr;
static PFN_DX12_ClearDSV             o_dx12_ClearDSV = nullptr;

static void STDMETHODCALLTYPE hk_dx12_CreateDSV(ID3D12Device* dev, ID3D12Resource* res, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    DepthTracker::Get().OnDX12CreateDSV(res, desc, handle);
    o_dx12_CreateDSV(dev, res, desc, handle);
}

static void STDMETHODCALLTYPE hk_dx12_OMSetRT(ID3D12GraphicsCommandList* cl, UINT n, const D3D12_CPU_DESCRIPTOR_HANDLE* rts, BOOL single, const D3D12_CPU_DESCRIPTOR_HANDLE* dsv) {
    DepthTracker::Get().OnDX12OMSetRenderTargets(cl, dsv);
    o_dx12_OMSetRT(cl, n, rts, single, dsv);
}

static void STDMETHODCALLTYPE hk_dx12_DrawInst(ID3D12GraphicsCommandList* cl, UINT vtx, UINT inst, UINT sv, UINT si) {
    DepthTracker::Get().OnDX12Draw(cl, (vtx > 3 && inst > 0) ? inst : 0);
    o_dx12_DrawInst(cl, vtx, inst, sv, si);
}

static void STDMETHODCALLTYPE hk_dx12_DrawIdxInst(ID3D12GraphicsCommandList* cl, UINT idx, UINT inst, UINT si, INT bv, UINT sinst) {
    DepthTracker::Get().OnDX12Draw(cl, (idx > 3 && inst > 0) ? inst : 0);
    o_dx12_DrawIdxInst(cl, idx, inst, si, bv, sinst);
}

static void STDMETHODCALLTYPE hk_dx12_ClearDSV(ID3D12GraphicsCommandList* cl, D3D12_CPU_DESCRIPTOR_HANDLE dsv, D3D12_CLEAR_FLAGS flags, FLOAT depth, UINT8 stencil, UINT nRects, const D3D12_RECT* rects) {
    if (flags & D3D12_CLEAR_FLAG_DEPTH) {
        DepthTracker::Get().OnDX12ClearDSV(cl, dsv);
    }
    o_dx12_ClearDSV(cl, dsv, flags, depth, stencil, nRects, rects);
}

void DepthTracker::InstallDX12DeviceHooks(ID3D12Device* dev) {
    std::lock_guard<std::mutex> lk(m_mx12);
    if (m_dx12DevHooked || !dev) return;
    void** vt = *(void***)dev;
    o_dx12_CreateDSV = (PFN_DX12_CreateDSV)vt[21];
    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());
    DetourAttach(&(PVOID&)o_dx12_CreateDSV, hk_dx12_CreateDSV);
    LONG r = DetourTransactionCommit();
    m_dx12DevHooked = (r == NO_ERROR);
    Log("DX12 Device CreateDSV hook installed: %s (err=%ld)", m_dx12DevHooked ? "OK" : "FAIL", r);
}

void DepthTracker::InstallDX12CommandListHooks(ID3D12GraphicsCommandList* cl) {
    std::lock_guard<std::mutex> lk(m_mx12);
    if (m_dx12ClHooked || !cl) return;
    void** vt = *(void***)cl;
    o_dx12_DrawInst    = (PFN_DX12_DrawInstanced)vt[12];
    o_dx12_DrawIdxInst = (PFN_DX12_DrawIndexedInstanced)vt[13];
    o_dx12_OMSetRT     = (PFN_DX12_OMSetRT)vt[46];
    o_dx12_ClearDSV    = (PFN_DX12_ClearDSV)vt[47];

    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());
    DetourAttach(&(PVOID&)o_dx12_DrawInst, hk_dx12_DrawInst);
    DetourAttach(&(PVOID&)o_dx12_DrawIdxInst, hk_dx12_DrawIdxInst);
    DetourAttach(&(PVOID&)o_dx12_OMSetRT, hk_dx12_OMSetRT);
    DetourAttach(&(PVOID&)o_dx12_ClearDSV, hk_dx12_ClearDSV);
    LONG r = DetourTransactionCommit();
    m_dx12ClHooked = (r == NO_ERROR);
    Log("DX12 CommandList DepthTracker hooks installed: %s (err=%ld)", m_dx12ClHooked ? "OK" : "FAIL", r);
}

void DepthTracker::OnDX12CreateDSV(ID3D12Resource* res, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    if (!res) return;
    D3D12_RESOURCE_DESC rd = res->GetDesc();
    if (rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || rd.SampleDesc.Count > 1) return;
    DX12DsvInfo info{};
    info.res = res;
    info.width = (uint32_t)rd.Width;
    info.height = rd.Height;
    info.format = (desc && desc->Format != DXGI_FORMAT_UNKNOWN) ? desc->Format : rd.Format;

    std::lock_guard<std::mutex> lk(m_mx12);
    for (auto& kv : m_dx12DsvMap) {
        if (kv.first == handle.ptr) { kv.second = info; return; }
    }
    if (m_dx12DsvMap.size() > 2048) m_dx12DsvMap.erase(m_dx12DsvMap.begin());
    m_dx12DsvMap.emplace_back(handle.ptr, info);
}

void DepthTracker::OnDX12OMSetRenderTargets(ID3D12GraphicsCommandList*, const D3D12_CPU_DESCRIPTOR_HANDLE* dsv) {
    std::lock_guard<std::mutex> lk(m_mx12);
    if (!dsv) { m_dx12BoundRes = nullptr; return; }
    for (const auto& kv : m_dx12DsvMap) {
        if (kv.first == dsv->ptr) {
            m_dx12BoundRes = kv.second.res;
            for (auto& e : m_dx12Entries) {
                if (e.res == kv.second.res) return;
            }
            DX12Entry e{};
            e.res = kv.second.res;
            e.width = kv.second.width;
            e.height = kv.second.height;
            e.format = kv.second.format;
            m_dx12Entries.push_back(e);
            return;
        }
    }
}

void DepthTracker::OnDX12Draw(ID3D12GraphicsCommandList*, uint32_t drawWeight) {
    if (!drawWeight) return;
    std::lock_guard<std::mutex> lk(m_mx12);
    if (!m_dx12BoundRes) return;
    for (auto& e : m_dx12Entries) {
        if (e.res == m_dx12BoundRes) { e.draws += drawWeight; return; }
    }
}

void DepthTracker::OnDX12ClearDSV(ID3D12GraphicsCommandList*, D3D12_CPU_DESCRIPTOR_HANDLE dsv) {
    std::lock_guard<std::mutex> lk(m_mx12);
    for (const auto& kv : m_dx12DsvMap) {
        if (kv.first == dsv.ptr) {
            for (auto& e : m_dx12Entries) {
                if (e.res == kv.second.res) { e.clears++; return; }
            }
            return;
        }
    }
}

ID3D12Resource* DepthTracker::ResolveDX12DepthForFrame(uint32_t bbW, uint32_t bbH,
                                                      std::vector<DepthCandidateInfo>& outCandidates,
                                                      int& outSelectedIdx) {
    std::lock_guard<std::mutex> lk(m_mx12);
    outCandidates.clear();
    outSelectedIdx = -1;

    const auto& cfg = PluginHost::Get().Config();
    int bestIdx = -1;
    uint64_t bestScore = 0;

    for (size_t i = 0; i < m_dx12Entries.size(); ++i) {
        const auto& e = m_dx12Entries[i];
        bool exactMatch = (e.width == bbW && e.height == bbH);
        bool aspectMatch = (bbH > 0 && e.height > 0) &&
            std::abs((float)e.width / (float)e.height - (float)bbW / (float)bbH) < 0.05f &&
            e.width >= bbW / 2 && e.height >= bbH / 2;
        if (!cfg.allowNonViewportDepth && !exactMatch && !aspectMatch) continue;

        DepthCandidateInfo info{};
        info.index = (uint32_t)i;
        info.width = e.width;
        info.height = e.height;
        info.format = e.format;
        info.draws = e.draws;
        info.clears = e.clears;
        outCandidates.push_back(info);

        uint64_t score = (uint64_t)e.draws + (exactMatch ? 1000000ULL : 0ULL) + (uint64_t)e.width * e.height / 1000ULL;
        if (e.draws > 0 && score > bestScore) {
            bestScore = score;
            bestIdx = (int)i;
        }
    }

    int chosen = (cfg.manualDepthIndex >= 0 && cfg.manualDepthIndex < (int)m_dx12Entries.size())
                     ? cfg.manualDepthIndex
                     : bestIdx;
    ID3D12Resource* result = nullptr;
    if (chosen >= 0 && chosen < (int)m_dx12Entries.size()) {
        result = m_dx12Entries[chosen].res;
        outSelectedIdx = chosen;
        for (auto& c : outCandidates) {
            if ((int)c.index == chosen) c.selected = true;
        }
    }

    for (auto& e : m_dx12Entries) { e.draws = 0; e.clears = 0; }
    if (m_dx12Entries.size() > 64) m_dx12Entries.clear();
    m_dx12BoundRes = nullptr;
    return result;
}

void DepthTracker::ResetAll() {
    { std::lock_guard<std::mutex> lk(m_mx11); m_dx11Entries.clear(); m_dx11BoundTex = nullptr; }
    { std::lock_guard<std::mutex> lk(m_mx12); m_dx12Entries.clear(); m_dx12BoundRes = nullptr; }
}

} // namespace onr_sa
