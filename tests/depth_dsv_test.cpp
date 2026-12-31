// Regression [depth-dsv]: WARP D3D11 (software, no GPU). Depth texture left bound as DSV at Present.
// Old copy binds it as CS SRV -> D3D11 nulls the SRV -> output all zeros. New copy unbinds OM first.
#include "standalone/dx11_depth_copy.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>

using Microsoft::WRL::ComPtr;
using namespace onr_sa;

static int g_fail = 0;
static void Check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) g_fail = 1;
}

struct Case {
    const char* name;
    DXGI_FORMAT resFmt;
    DXGI_FORMAT dsvFmt;
    DXGI_FORMAT srvFmt;
    bool srvBind;
};

static bool ReadDst(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* dst, float& mn, float& mx, float& center) {
    D3D11_TEXTURE2D_DESC d{}; dst->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING; d.BindFlags = 0; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ; d.MiscFlags = 0;
    ComPtr<ID3D11Texture2D> st;
    if (FAILED(dev->CreateTexture2D(&d, nullptr, &st))) return false;
    ctx->CopyResource(st.Get(), dst);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
    mn = 1e9f; mx = -1e9f;
    for (UINT y = 0; y < d.Height; ++y) {
        const float* row = (const float*)((const char*)m.pData + y * m.RowPitch);
        for (UINT x = 0; x < d.Width; ++x) { mn = (std::min)(mn, row[x]); mx = (std::max)(mx, row[x]); }
    }
    center = ((const float*)((const char*)m.pData + (d.Height / 2) * m.RowPitch))[d.Width / 2];
    ctx->Unmap(st.Get(), 0);
    return true;
}

int main() {
    ComPtr<ID3D11Device> dev; ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fl;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0,
                                   D3D11_SDK_VERSION, &dev, &fl, &ctx);
    if (FAILED(hr)) { std::printf("DEPTH_DSV FAIL: WARP device 0x%08lx\n", hr); return 1; }

    const UINT W = 64, H = 32;
    Case cases[] = {
        { "R24G8_TYPELESS DSV+SRV", DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, true },
        { "R24G8_TYPELESS DSV only (CopySubresourceRegion branch)", DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, false },
        { "R32_TYPELESS DSV+SRV", DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, true },
        { "R32_TYPELESS DSV only (CopySubresourceRegion branch)", DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, false },
        { "R32G8X24_TYPELESS DSV+SRV", DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, true },
        { "R32G8X24_TYPELESS DSV only (CopySubresourceRegion branch)", DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, false },
    };
    const float kDepth = 0.25f;

    for (const Case& c : cases) {
        std::printf("%s\n", c.name);
        D3D11_TEXTURE2D_DESC td{};
        td.Width = W; td.Height = H; td.MipLevels = 1; td.ArraySize = 1; td.Format = c.resFmt;
        td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_DEPTH_STENCIL | (c.srvBind ? D3D11_BIND_SHADER_RESOURCE : 0);
        ComPtr<ID3D11Texture2D> depth;
        if (FAILED(dev->CreateTexture2D(&td, nullptr, &depth))) { Check(false, "create depth"); continue; }
        D3D11_DEPTH_STENCIL_VIEW_DESC dv{}; dv.Format = c.dsvFmt; dv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        ComPtr<ID3D11DepthStencilView> dsv;
        if (FAILED(dev->CreateDepthStencilView(depth.Get(), &dv, &dsv))) { Check(false, "create DSV"); continue; }
        ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, kDepth, 0);

        // colour RT so the OM has a render target like a game
        D3D11_TEXTURE2D_DESC cd{}; cd.Width = W; cd.Height = H; cd.MipLevels = 1; cd.ArraySize = 1;
        cd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; cd.SampleDesc.Count = 1; cd.BindFlags = D3D11_BIND_RENDER_TARGET;
        ComPtr<ID3D11Texture2D> col; dev->CreateTexture2D(&cd, nullptr, &col);
        ComPtr<ID3D11RenderTargetView> rtv; dev->CreateRenderTargetView(col.Get(), nullptr, &rtv);

        D3D11_TEXTURE2D_DESC od{}; od.Width = W; od.Height = H; od.MipLevels = 1; od.ArraySize = 1;
        od.Format = DXGI_FORMAT_R32_FLOAT; od.SampleDesc.Count = 1; od.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        ComPtr<ID3D11Texture2D> dst; dev->CreateTexture2D(&od, nullptr, &dst);
        ComPtr<ID3D11UnorderedAccessView> uav; dev->CreateUnorderedAccessView(dst.Get(), nullptr, &uav);

        DepthPlaneCopy st;
        float mn, mx, ctr;
        // leave the DSV bound, as a game can at Present
        ID3D11RenderTargetView* rtvs[] = { rtv.Get() };
        ctx->OMSetRenderTargets(1, rtvs, dsv.Get());
        const float zero[4] = { -1, -1, -1, -1 };
        ctx->ClearUnorderedAccessViewFloat(uav.Get(), zero);
        CopyDepthPlaneToSharedImpl(dev.Get(), ctx.Get(), st, depth.Get(), td, c.srvFmt, uav.Get(), false);
        ReadDst(dev.Get(), ctx.Get(), dst.Get(), mn, mx, ctr);
        std::printf("  old path: min %.5f max %.5f\n", mn, mx);
        if (c.srvBind) Check(mx == 0.0f, "old path returns 0 while the DSV is bound (reproduces the bug)");
        else Check(std::fabs(mx - kDepth) < 1e-4f, "old CopySubresourceRegion branch is not affected by the bound DSV");

        ctx->OMSetRenderTargets(1, rtvs, dsv.Get());
        ctx->ClearUnorderedAccessViewFloat(uav.Get(), zero);
        CopyDepthPlaneToSharedImpl(dev.Get(), ctx.Get(), st, depth.Get(), td, c.srvFmt, uav.Get(), true);
        ReadDst(dev.Get(), ctx.Get(), dst.Get(), mn, mx, ctr);
        std::printf("  new path: min %.5f max %.5f\n", mn, mx);
        Check(std::fabs(mn - kDepth) < 1e-4f && std::fabs(mx - kDepth) < 1e-4f, "new path returns the depth value while the DSV is bound");

        // OM state restored exactly
        ComPtr<ID3D11RenderTargetView> gr; ComPtr<ID3D11DepthStencilView> gd;
        ctx->OMGetRenderTargets(1, &gr, &gd);
        Check(gr.Get() == rtv.Get() && gd.Get() == dsv.Get(), "RTV and DSV restored after the copy");

        // DSV not bound: both paths agree
        ctx->OMSetRenderTargets(1, rtvs, nullptr);
        ctx->ClearUnorderedAccessViewFloat(uav.Get(), zero);
        CopyDepthPlaneToSharedImpl(dev.Get(), ctx.Get(), st, depth.Get(), td, c.srvFmt, uav.Get(), true);
        ReadDst(dev.Get(), ctx.Get(), dst.Get(), mn, mx, ctr);
        Check(std::fabs(mx - kDepth) < 1e-4f, "new path returns the depth value when no DSV is bound");
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
    }
    if (g_fail) { std::printf("DEPTH_DSV FAIL\n"); return 1; }
    std::printf("DEPTH_DSV PASS\n");
    return 0;
}
