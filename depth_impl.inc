// [dmlhost] depth input diagnostics + fix. Logs the game's depth resource (dimension, array, mips, format, samples, flags, FFX
// state) whenever it changes, and three times per context (dispatch 60, 600, 6000) reads back the raw depth (render rect) and
// the net's gdepth input of the same frame. If the raw texture has data but gdepth is all 0 (the SRV on the game texture reads
// nothing: array / MSAA / deny-SRV / unusual resource), the net gets a plugin-owned R32 copy of the depth from then on.
// OPENNR_DEPTH_COPY=1 always copies, =0 never.
static int DepthCopyEnv() { static int v = [] { char e[8] = {}; if (!GetEnvironmentVariableA("OPENNR_DEPTH_COPY", e, sizeof e)) return -1; return e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1; }(); return v; }
static bool DepthIsF32(DXGI_FORMAT f) { return f == DXGI_FORMAT_R32_FLOAT || f == DXGI_FORMAT_R32_TYPELESS || f == DXGI_FORMAT_D32_FLOAT; }
static float DepthDecode(DXGI_FORMAT f, const uint8_t* p, bool& known) {
    known = true;
    switch (f) {
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: { float v; memcpy(&v, p, 4); return v; }
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: { uint16_t v; memcpy(&v, p, 2); return v / 65535.f; }
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: { uint32_t v; memcpy(&v, p, 4); return (v & 0xFFFFFFu) / 16777215.f; }
    default: known = false; return 0.f;
    }
}
static UINT DepthBpp(DXGI_FORMAT f) { return (f == DXGI_FORMAT_R16_UNORM || f == DXGI_FORMAT_R16_TYPELESS || f == DXGI_FORMAT_D16_UNORM) ? 2 : 4; }
static ID3D12Resource* DepthPrep(ID3D12GraphicsCommandList* cl, Ctx* c, const ffxDispatchDescUpscale* u, ID3D12Resource* depth, uint32_t rendW, uint32_t rendH, uint32_t f) {
    if (!depth) return depth;
    const D3D12_RESOURCE_DESC dd = depth->GetDesc();
    const D3D12_RESOURCE_STATES ds = FfxStateToD3D12(u->depth.state);
    const bool msaa = dd.SampleDesc.Count > 1, plain = dd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && !msaa && dd.DepthOrArraySize == 1 && !(dd.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
    const uint64_t key = (uint64_t)(uintptr_t)depth ^ (dd.Width << 20) ^ ((uint64_t)dd.Height << 40) ^ ((uint64_t)dd.Format << 8) ^ u->depth.state;
    if (key != c->depDescKey) {
        c->depDescKey = key;
        Log("depth ctx %p: dim %d %llux%u array %u mips %u fmt %d samples %u flags 0x%x layout %d, ffx state 0x%x, create flags 0x%x (depth inverted %d), render %ux%u, near %.4g far %.4g%s",
            (void*)c, (int)dd.Dimension, (unsigned long long)dd.Width, dd.Height, dd.DepthOrArraySize, dd.MipLevels, (int)dd.Format, dd.SampleDesc.Count, (unsigned)dd.Flags, (int)dd.Layout,
            u->depth.state, c->createFlags, (c->createFlags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) ? 1 : 0, rendW, rendH, u->cameraNear, u->cameraFar,
            plain ? "" : " - NOT a plain single-sample 2D texture readable as SRV -> plugin copy");
    }
    auto transIf = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) { if (a != b) Trans(cl, r, a, b); };
    const D3D12_RESOURCE_STATES srcState = (ds & D3D12_RESOURCE_STATE_COPY_SOURCE) ? ds : D3D12_RESOURCE_STATE_COPY_SOURCE;
    // ---- probe (readback; not with MSAA)
    if (!msaa && dd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && c->depProbeN < 3) {
        ID3D12Device* dev = c->dev.Get();
        if (c->depStage == 0 && f >= c->depNextProbe) {
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT rows = 0; UINT64 rowB = 0, tot = 0;
            dev->GetCopyableFootprints(&dd, 0, 1, 0, &fp, &rows, &rowB, &tot);
            const UINT64 gOff = (tot + 255) & ~255ull, need = gOff + (UINT64)MAXW * MAXH * 4;
            if (!c->depRb || c->depRb->GetDesc().Width < need) {
                c->depRb.Reset();
                D3D12_HEAP_PROPERTIES rh{ D3D12_HEAP_TYPE_READBACK };
                D3D12_RESOURCE_DESC rd{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, need, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
                if (FAILED(dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&c->depRb)))) { Log("depth probe: readback buffer failed"); c->depProbeN = 3; return depth; }
            }
            void* mp = nullptr; D3D12_RANGE r0{ 0, 0 };
            if (SUCCEEDED(c->depRb->Map(0, &r0, &mp))) { memset(mp, 0xFF, (size_t)need); D3D12_RANGE wr{ 0, (SIZE_T)need }; c->depRb->Unmap(0, &wr); }   // NaN pattern = "not written yet"
            transIf(depth, ds, srcState);
            D3D12_TEXTURE_COPY_LOCATION dst{ c->depRb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, src{ depth, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
            dst.PlacedFootprint = fp; src.SubresourceIndex = 0;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            transIf(depth, srcState, ds);
            c->depProbeF = f; c->depStage = 1; c->depRawOff = 0; c->depGOff = gOff; c->depRowPitch = fp.Footprint.RowPitch; c->depPW = fp.Footprint.Width; c->depPH = fp.Footprint.Height; c->depPFmt = fp.Footprint.Format;
            c->depGW = c->depGH = 0;
        } else if (c->depStage == 1 && f > c->depProbeF) {   // gdepth of frame depProbeF is in dep[depProbeF % NIN] until this frame packs
            const int sl = c->depProbeF % NIN;
            if (c->lastPacked.load() == c->depProbeF && c->packW[sl] > 0) {
                c->depGW = c->packW[sl]; c->depGH = c->packH[sl];
                cl->CopyBufferRegion(c->depRb.Get(), c->depGOff, c->dep[sl].Get(), 0, (UINT64)c->depGW * c->depGH * 4);
            }
            c->depStage = 2;
        } else if (c->depStage == 2 && f >= c->depProbeF + 12) {
            void* mp = nullptr; D3D12_RANGE rr{ 0, (SIZE_T)c->depRb->GetDesc().Width };
            if (SUCCEEDED(c->depRb->Map(0, &rr, &mp))) {
                const uint8_t* b = (const uint8_t*)mp; const UINT bpp = DepthBpp(c->depPFmt);
                const uint32_t w = std::min<uint32_t>(rendW ? rendW : c->depPW, c->depPW), h = std::min<uint32_t>(rendH ? rendH : c->depPH, c->depPH);
                size_t n = 0, zero = 0, one = 0, bad = 0; double mn = 1e30, mx = -1e30, mean = 0; bool known = true;
                for (uint32_t y = 0; y < h && known; y++) for (uint32_t x = 0; x < w; x++) {
                    const float v = DepthDecode(c->depPFmt, b + c->depRawOff + (size_t)y * c->depRowPitch + (size_t)x * bpp, known); if (!known) break;
                    if (!std::isfinite(v)) { bad++; continue; }
                    n++; if (v == 0.f) zero++; if (v == 1.f) one++; mn = std::min(mn, (double)v); mx = std::max(mx, (double)v); mean += v;
                }
                size_t gn = 0, gz = 0, gb = 0; double gmx = -1e30, gmean = 0;
                const float* g = (const float*)(b + c->depGOff);
                for (size_t i = 0; i < (size_t)c->depGW * c->depGH; i++) { const float v = g[i]; if (!std::isfinite(v)) { gb++; continue; } gn++; if (v == 0.f) gz++; gmx = std::max(gmx, (double)v); gmean += v; }
                D3D12_RANGE wr{ 0, 0 }; c->depRb->Unmap(0, &wr);
                if (!known) { Log("depth probe ctx %p: footprint format %d not decoded", (void*)c, (int)c->depPFmt); c->depProbeN = 3; c->depStage = 0; return depth; }
                if (bad == (size_t)w * h) { Log("depth probe ctx %p: readback not written yet (frame %u), retry", (void*)c, c->depProbeF); c->depStage = 0; c->depNextProbe = f + 30; return depth; }
                Log("depth probe ctx %p frame %u: raw %ux%u (fmt %d) min %.6g max %.6g mean %.6g, ==0 %.2f%%, ==1 %.2f%%, non-finite %zu | net gdepth %ux%u max %.5g mean %.5g ==0 %.2f%% non-finite %zu%s",
                    (void*)c, c->depProbeF, w, h, (int)c->depPFmt, mn, mx, n ? mean / n : 0.0, n ? 100.0 * zero / n : 0.0, n ? 100.0 * one / n : 0.0, bad,
                    c->depGW, c->depGH, gn ? gmx : 0.0, gn ? gmean / gn : 0.0, gn ? 100.0 * gz / gn : 0.0, gb, c->depGW ? "" : " (net did not pack that frame)");
                const bool rawHasData = n && (n - zero) > n / 100;
                if (!rawHasData) Log("depth probe ctx %p: the game's depth texture holds (almost) only 0 at the upscale dispatch - nothing for the plugin to read; gdepth 0 comes from the game input, not from the SRV", (void*)c);
                else if (c->depGW && gn && gmx == 0.0 && !c->depCopyOn && DepthCopyEnv() != 0) {
                    c->depCopyOn = true;
                    Log("depth probe ctx %p: raw depth has data but the net's gdepth is all 0 -> SRV on the game texture reads nothing; binding a plugin R32 copy of the depth from now on", (void*)c);
                } else if (c->depGW && gn) Log("depth probe ctx %p: depth input OK%s", (void*)c, c->depCopyOn ? " (plugin copy)" : "");
                if (rawHasData && (c->createFlags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) == 0 && mean / std::max<size_t>(n, 1) < 0.2 && mx > 0.5)
                    Log("depth probe ctx %p: values look like reversed-Z (most pixels near 0, near objects up to %.3g) but the context has no DEPTH_INVERTED flag (create flags 0x%x)", (void*)c, mx, c->createFlags);
            }
            c->depProbeN++; c->depStage = 0; c->depNextProbe = c->depProbeN == 1 ? f + 540 : f + 5400;
        }
    }
    // ---- copy
    const bool wantCopy = DepthCopyEnv() == 1 || (DepthCopyEnv() != 0 && (!plain || c->depCopyOn));
    if (!wantCopy) return depth;
    const bool f32 = DepthIsF32(dd.Format);
    if (!f32 || (msaa && dd.Format == DXGI_FORMAT_D32_FLOAT) || dd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
        static std::atomic<int> warned{ 0 }; if (!warned++) Log("depth copy: format %d / dim %d / samples %u not supported -> game texture bound directly", (int)dd.Format, (int)dd.Dimension, dd.SampleDesc.Count);
        return depth;
    }
    const DXGI_FORMAT cf = dd.Format == DXGI_FORMAT_D32_FLOAT ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_R32_FLOAT;
    if (!c->depCopy || c->depCopy->GetDesc().Width != dd.Width || c->depCopy->GetDesc().Height != dd.Height || c->depCopy->GetDesc().Format != cf) {
        c->depCopy.Reset();
        if (!MakeTex2D(c->dev.Get(), (UINT)dd.Width, dd.Height, cf, D3D12_RESOURCE_FLAG_NONE, c->depCopy)) { Log("depth copy: texture failed"); return depth; }
        c->depCopy->SetName(L"OpenNR depth copy"); c->depCopyState = D3D12_RESOURCE_STATE_COMMON;
        Log("depth copy ctx %p: %llux%u fmt %d (%s)", (void*)c, (unsigned long long)dd.Width, dd.Height, (int)cf, msaa ? "resolve sample average" : "slice 0 / mip 0");
    }
    const D3D12_RESOURCE_STATES srvS = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    if (msaa) {
        transIf(c->depCopy.Get(), c->depCopyState, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        transIf(depth, ds, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        cl->ResolveSubresource(c->depCopy.Get(), 0, depth, 0, DXGI_FORMAT_R32_FLOAT);
        transIf(depth, D3D12_RESOURCE_STATE_RESOLVE_SOURCE, ds);
    } else {
        transIf(c->depCopy.Get(), c->depCopyState, D3D12_RESOURCE_STATE_COPY_DEST);
        transIf(depth, ds, srcState);
        D3D12_TEXTURE_COPY_LOCATION dst{ c->depCopy.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, src{ depth, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
        dst.SubresourceIndex = 0; src.SubresourceIndex = 0;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        transIf(depth, srcState, ds);
    }
    Trans(cl, c->depCopy.Get(), msaa ? D3D12_RESOURCE_STATE_RESOLVE_DEST : D3D12_RESOURCE_STATE_COPY_DEST, srvS); c->depCopyState = srvS;
    return c->depCopy.Get();
}
