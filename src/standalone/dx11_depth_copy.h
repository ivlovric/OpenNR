#pragma once
// [depth-dsv 2026-12-30] DX11 depth plane copy used by the Standalone DX11 bridge (CopyDepthPlaneToShared).
// Kept in a header so the WARP regression test runs the same code as the game.
#include <d3d11.h>
#include <d3d11_1.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdint>

namespace onr_sa {

struct DepthPlaneCopy {
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> srvTex;   // private SRV texture for depth that is not SRV-bindable
    uint32_t srvTexW = 0, srvTexH = 0;
    DXGI_FORMAT srvTexFmt = DXGI_FORMAT_UNKNOWN;
    bool failed = false;
};

inline bool EnsureDepthPlaneCopyShader(ID3D11Device* dev, DepthPlaneCopy& st) {
    if (st.cs && st.cb) return true;
    if (st.failed || !dev) return false;
    static const char kSrc[] =
        "Texture2D<float> g_src : register(t0);\n"
        "RWTexture2D<float> g_dst : register(u0);\n"
        "cbuffer CB : register(b0) { uint g_w; uint g_h; };\n"
        "[numthreads(16, 16, 1)]\n"
        "void main(uint3 id : SV_DispatchThreadID) {\n"
        "    if (id.x < g_w && id.y < g_h) g_dst[id.xy] = g_src.Load(int3(id.xy, 0));\n"
        "}\n";
    Microsoft::WRL::ComPtr<ID3DBlob> code, err;
    HRESULT hr = D3DCompile(kSrc, sizeof(kSrc) - 1, "opennr_depth_copy", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &err);
    if (SUCCEEDED(hr)) hr = dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &st.cs);
    if (SUCCEEDED(hr)) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = 16; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        hr = dev->CreateBuffer(&bd, nullptr, &st.cb);
    }
    if (FAILED(hr)) { st.failed = true; return false; }
    return true;
}

// Unbinds the output-merger depth-stencil view and OM UAVs when one of them is the depth texture being read.
// A resource bound as a writable DSV cannot be bound as an SRV: D3D11 sets the SRV slot to NULL and Load returns 0.
// Returns true if OM state was changed (then RestoreOmAfterDepthRead must be called).
struct OmBackup {
    ID3D11RenderTargetView* rtv[D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT] = {};
    ID3D11DepthStencilView* dsv = nullptr;
    ID3D11UnorderedAccessView* uav[D3D11_PS_CS_UAV_REGISTER_COUNT] = {};
    UINT uavStart = 0;
    UINT uavCount = 0;
    bool ctx1 = false;
    bool changed = false;
};

inline bool SameResource(ID3D11View* view, ID3D11Resource* res) {
    if (!view || !res) return false;
    Microsoft::WRL::ComPtr<ID3D11Resource> r;
    view->GetResource(&r);
    return r.Get() == res;
}

inline bool UnbindOmForDepthRead(ID3D11DeviceContext* ctx, ID3D11Resource* src, OmBackup& b) {
    b = OmBackup{};
    if (!ctx || !src) return false;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext1> c1;
    ctx->QueryInterface(__uuidof(ID3D11DeviceContext1), (void**)c1.GetAddressOf());
    bool conflict = false;
    if (c1) {
        b.ctx1 = true;
        c1->OMGetRenderTargetsAndUnorderedAccessViews(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, b.rtv, &b.dsv, 0, D3D11_PS_CS_UAV_REGISTER_COUNT, b.uav);
        // OM UAV start slot is not reported; retrieve UAVs from slot 0 and restore from slot 0.
        for (UINT i = 0; i < D3D11_PS_CS_UAV_REGISTER_COUNT; ++i) if (SameResource(b.uav[i], src)) conflict = true;
    } else {
        ctx->OMGetRenderTargets(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, b.rtv, &b.dsv);
    }
    if (SameResource(b.dsv, src)) conflict = true;
    if (conflict) {
        UINT n = 0;
        for (UINT i = 0; i < D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i) if (b.rtv[i]) n = i + 1;
        if (b.ctx1 && c1) {
            // Unbind DSV and OM UAVs, keep RTVs. UAVKeep... use explicit nulls.
            ID3D11UnorderedAccessView* nullUav[D3D11_PS_CS_UAV_REGISTER_COUNT] = {};
            c1->OMSetRenderTargetsAndUnorderedAccessViews(n, b.rtv, nullptr, 0, D3D11_PS_CS_UAV_REGISTER_COUNT, nullUav, nullptr);
        } else {
            ctx->OMSetRenderTargets(n, b.rtv, nullptr);
        }
        b.changed = true;
    }
    return b.changed;
}

inline void RestoreOmAfterDepthRead(ID3D11DeviceContext* ctx, OmBackup& b) {
    if (!b.changed) {
        // release references from Get
    }
    if (b.changed) {
        UINT n = 0;
        for (UINT i = 0; i < D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i) if (b.rtv[i]) n = i + 1;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext1> c1;
        if (b.ctx1) ctx->QueryInterface(__uuidof(ID3D11DeviceContext1), (void**)c1.GetAddressOf());
        if (b.ctx1 && c1) {
            UINT cnt = 0;
            for (UINT i = 0; i < D3D11_PS_CS_UAV_REGISTER_COUNT; ++i) if (b.uav[i]) cnt = i + 1;
            if (cnt == 0) ctx->OMSetRenderTargets(n, b.rtv, b.dsv);
            else c1->OMSetRenderTargetsAndUnorderedAccessViews(n, b.rtv, b.dsv, 0, cnt, b.uav, nullptr);
        } else {
            ctx->OMSetRenderTargets(n, b.rtv, b.dsv);
        }
    }
    for (auto& r : b.rtv) if (r) { r->Release(); r = nullptr; }
    if (b.dsv) { b.dsv->Release(); b.dsv = nullptr; }
    for (auto& u : b.uav) if (u) { u->Release(); u = nullptr; }
    b.changed = false;
}

// unbindOutputMerger: new behaviour. false reproduces the old path (for the regression test only).
inline bool CopyDepthPlaneToSharedImpl(ID3D11Device* dev, ID3D11DeviceContext* ctx, DepthPlaneCopy& st,
                                       ID3D11Texture2D* src, const D3D11_TEXTURE2D_DESC& dd, DXGI_FORMAT srvFmt,
                                       ID3D11UnorderedAccessView* dstUav, bool unbindOutputMerger) {
    if (!src || !ctx || !dev || !dstUav || !EnsureDepthPlaneCopyShader(dev, st)) return false;
    OmBackup om;
    if (unbindOutputMerger) UnbindOmForDepthRead(ctx, src, om);

    ID3D11Texture2D* srvTex = src;
    bool ok = true;
    if (!(dd.BindFlags & D3D11_BIND_SHADER_RESOURCE)) {
        if (!st.srvTex || st.srvTexW != dd.Width || st.srvTexH != dd.Height || st.srvTexFmt != dd.Format) {
            st.srvTex.Reset();
            D3D11_TEXTURE2D_DESC td = dd;
            td.MipLevels = 1; td.ArraySize = 1; td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE; td.CPUAccessFlags = 0; td.MiscFlags = 0;
            if (FAILED(dev->CreateTexture2D(&td, nullptr, &st.srvTex))) ok = false;
            else { st.srvTexW = dd.Width; st.srvTexH = dd.Height; st.srvTexFmt = dd.Format; }
        }
        if (ok) {
            ctx->CopySubresourceRegion(st.srvTex.Get(), 0, 0, 0, 0, src, 0, nullptr);
            srvTex = st.srvTex.Get();
        }
    }
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
    if (ok) {
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = srvFmt; sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 1;
        if (FAILED(dev->CreateShaderResourceView(srvTex, &sd, &srv))) ok = false;
    }
    if (ok) {
        Microsoft::WRL::ComPtr<ID3D11ComputeShader> prevCs; ID3D11ClassInstance* prevCls[256] = {}; UINT nCls = 256;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> prevSrv; Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> prevUav; Microsoft::WRL::ComPtr<ID3D11Buffer> prevCb;
        ctx->CSGetShader(&prevCs, prevCls, &nCls);
        ctx->CSGetShaderResources(0, 1, &prevSrv);
        ctx->CSGetUnorderedAccessViews(0, 1, &prevUav);
        ctx->CSGetConstantBuffers(0, 1, &prevCb);

        const UINT cb[4] = { dd.Width, dd.Height, 0, 0 };
        ctx->UpdateSubresource(st.cb.Get(), 0, nullptr, cb, 0, 0);
        ID3D11ShaderResourceView* srvs[] = { srv.Get() };
        ID3D11UnorderedAccessView* uavs[] = { dstUav };
        ID3D11Buffer* cbs[] = { st.cb.Get() };
        ctx->CSSetShader(st.cs.Get(), nullptr, 0);
        ctx->CSSetShaderResources(0, 1, srvs);
        ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->Dispatch((dd.Width + 15) / 16, (dd.Height + 15) / 16, 1);

        ID3D11ShaderResourceView* nullSrv[] = { nullptr };
        ID3D11UnorderedAccessView* nullUav[] = { nullptr };
        ctx->CSSetShaderResources(0, 1, nullSrv);
        ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
        ID3D11ClassInstance* clsPtrs[256];
        for (UINT i = 0; i < nCls && i < 256; ++i) clsPtrs[i] = prevCls[i];
        ctx->CSSetShader(prevCs.Get(), nCls ? clsPtrs : nullptr, nCls);
        ID3D11ShaderResourceView* pSrv[] = { prevSrv.Get() };
        ID3D11UnorderedAccessView* pUav[] = { prevUav.Get() };
        ID3D11Buffer* pCb[] = { prevCb.Get() };
        ctx->CSSetShaderResources(0, 1, pSrv);
        ctx->CSSetUnorderedAccessViews(0, 1, pUav, nullptr);
        ctx->CSSetConstantBuffers(0, 1, pCb);
        for (UINT i = 0; i < nCls && i < 256; ++i) if (prevCls[i]) prevCls[i]->Release();
    }
    if (unbindOutputMerger) RestoreOmAfterDepthRead(ctx, om);
    return ok;
}

} // namespace onr_sa
