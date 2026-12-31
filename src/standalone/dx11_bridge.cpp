#include "standalone_common.h"
#include "plugin_host.h"
#include "depth_tracker.h"
#include "dx11_depth_copy.h"
#include "optical_flow_mv.h"

#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx11.h"

#include <chrono>
#include <d3dcompiler.h>
#pragma comment(lib, "d3dcompiler.lib")

namespace onr_sa {

// Zero-copy DX11 <-> DX12 shared texture bridge so 64-bit DX11 games (Prey, Severed Steel, etc.)
// run our exact SM 6.10 .linalg OpenNR.dll compute pipeline + exact OpenNR ImGui UI in VRAM.
class DX11Bridge {
public:
    static DX11Bridge& Get() {
        static DX11Bridge* inst = new DX11Bridge(); return *inst;
    }

    void OnSwapChainCreated(ID3D11Device* dev11, IDXGISwapChain* sc, HWND hwnd) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (!dev11 || !sc) return;

        m_dev11 = dev11;
        dev11->GetImmediateContext(&m_ctx11);
        m_dev11.As(&m_dev11_1);
        m_dev11.As(&m_dev11_5);
        m_ctx11.As(&m_ctx11_4);
        m_sc = sc;
        m_hwnd = hwnd;

        DepthTracker::Get().InstallDX11ContextHooks(m_ctx11.Get());
        PluginHost::Get().Initialize();
        if (m_hwnd) PluginHost::Get().AttachWindow(m_hwnd);

        InitDX12Backend();
        Log("DX11Bridge attached: sc=%p dev11=%p dev12=%p agility=%d sharedFence=%d",
            (void*)sc, (void*)dev11, (void*)m_dev12.Get(), (int)m_agilityLoaded, (int)m_hasSharedFence);
    }

    bool Handles(IDXGISwapChain* sc) const {
        return m_sc.Get() == sc && m_dev11 != nullptr;
    }

    void OnResizeBefore(IDXGISwapChain* sc) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (m_sc.Get() != sc) return;
        WaitDX12Idle();
        m_optFlow.ResetResources();
        ReleaseSharedResources();
        UnbindRtv();   // [freeze 2026-12-24] the UI bound m_rtv11 last frame; release it before ResizeBuffers
        m_rtv11.Reset();
        DepthTracker::Get().ResetAll();
    }

    void OnResizeAfter(IDXGISwapChain* sc) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (m_sc.Get() != sc) return;
        m_needsReinit = true;
    }

    void OnPresent(IDXGISwapChain* sc) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (m_sc.Get() != sc || !m_dev11 || !m_ctx11) return;

        ComPtr<ID3D11Texture2D> bb;
        if (FAILED(sc->GetBuffer(0, IID_PPV_ARGS(&bb))) || !bb) return;

        D3D11_TEXTURE2D_DESC bbd{};
        bb->GetDesc(&bbd);
        uint32_t w = bbd.Width;
        uint32_t h = bbd.Height;
        DXGI_FORMAT bbFmt = bbd.Format;
        if (w == 0 || h == 0) return;

        if (!m_hwnd) {
            DXGI_SWAP_CHAIN_DESC sd{};
            if (SUCCEEDED(sc->GetDesc(&sd)) && sd.OutputWindow) {
                m_hwnd = sd.OutputWindow;
                PluginHost::Get().AttachWindow(m_hwnd);
            }
        }

        if (m_needsReinit || m_width != w || m_height != h || m_bbFmt != bbFmt || !m_rtv11) {
            WaitDX12Idle();
            ReleaseSharedResources();
            UnbindRtv();   // [freeze 2026-12-24]
            m_rtv11.Reset();
            m_dev11->CreateRenderTargetView(bb.Get(), nullptr, &m_rtv11);
            m_width = w;
            m_height = h;
            m_bbFmt = bbFmt;
            CreateSharedColorTextures(w, h, bbFmt);
            EnsureImGuiDX11();
            m_needsReinit = false;
        }

        if (PluginHost::Get().ConsumeReinitRequest() || m_lastInvertDepth != PluginHost::Get().Config().invertDepth) {
            WaitDX12Idle();
            PluginHost::Get().DestroyFfxContext(&m_ffxCtx);
            m_lastInvertDepth = PluginHost::Get().Config().invertDepth;
        }

        if (!m_ffxCtx && m_dev12 && PluginHost::Get().IsOpenNRLoaded()) {
            bool hdr = IsHdrFormat(bbFmt);
            bool nonLinear = !hdr;
            auto rc = PluginHost::Get().CreateFfxContext(&m_ffxCtx, m_dev12.Get(), w, h, hdr, nonLinear, m_lastInvertDepth);
            Log("DX11Bridge CreateFfxContext %ux%u -> rc=%u", w, h, (unsigned)rc);
        }

        auto now = std::chrono::steady_clock::now();
        float dtMs = 16.666f;
        if (m_frameCount > 0) {
            dtMs = std::chrono::duration<float, std::milli>(now - m_lastTime).count();
            m_fps = m_fps * 0.9f + (dtMs > 0.01f ? 1000.0f / dtMs : 60.0f) * 0.1f;
        }
        m_lastTime = now;

        // Resolve tracked DX11 depth buffer
        std::vector<DepthCandidateInfo> depthCands;
        int selDepth = -1;
        ID3D11Texture2D* sceneDepth11 = DepthTracker::Get().ResolveDX11DepthForFrame(
            m_dev11.Get(), m_ctx11.Get(), w, h, depthCands, selDepth);

        bool dispatched = false;
        if (m_dev12 && m_ffxCtx && m_sharedColorIn11 && m_sharedColorIn12 && m_sharedColorOut11 && m_sharedColorOut12) {
            // 1) DX11: Copy backbuffer -> sharedColorIn11
            m_ctx11->CopyResource(m_sharedColorIn11.Get(), bb.Get());

            // Optional zero-copy depth share
            ID3D12Resource* depth12 = nullptr;
            DXGI_FORMAT depthFmt = DXGI_FORMAT_UNKNOWN;
            if (sceneDepth11) {
                D3D11_TEXTURE2D_DESC dd{};
                sceneDepth11->GetDesc(&dd);
                DXGI_FORMAT typeless = MakeTypelessDepthFormat(dd.Format);
                DXGI_FORMAT depthSrvFmt = DepthSrvFormat11(dd.Format);
                // [depthfix 2026-12-24] share the depth at its own size: dynamic-resolution games (Amid Evil / UE4, 1716x968
                // R32G8X24 depth vs 2560x1440 backbuffer) never matched the old dd.Width == w && dd.Height == h test -> depth null.
                // OpenNR's shaders map render-res depth coordinates onto the actual depth texture size.
                if (typeless != DXGI_FORMAT_UNKNOWN && depthSrvFmt != DXGI_FORMAT_UNKNOWN && dd.SampleDesc.Count <= 1) {
                    // [depthplane 2026-12-24] no CopyResource of the 2-plane R32G8X24 depth into a legacy SHARED texture:
                    // read plane 0 through an SRV and write a 1-plane R32_FLOAT NT-handle shared texture (same sharing as colour).
                    EnsureSharedDepthTexture(dd.Width, dd.Height);
                    if (m_sharedDepth11 && m_sharedDepth12 && m_sharedDepthUav11 &&
                        CopyDepthPlaneToShared(sceneDepth11, dd, depthSrvFmt)) {
                        depth12 = m_sharedDepth12.Get();
                        depthFmt = DXGI_FORMAT_R32_FLOAT;
                    }
                }
            }

            // 2) GPU-side DX11 -> DX12 sync
            UINT64 fenceVal = ++m_bridgeFenceVal;
            if (m_hasSharedFence && m_ctx11_4 && m_fence11To12 && m_fence12Wait11) {
                m_ctx11_4->Signal(m_fence11To12.Get(), fenceVal);
                m_ctx11->Flush();
                m_queue12->Wait(m_fence12Wait11.Get(), fenceVal);
            } else {
                m_ctx11->Flush();
            }

            // 3) DX12: Execute OpenNR.dll SM 6.10 .linalg compute pass
            // [hung 2026-12-24] the DX11-side shared-fence wait is GPU-only, so the CPU could reach the next Present and
            // Reset() this allocator / command list while the previous DX12 submission was still executing -> device hung
            // (0x887a0006) as soon as the net ran (Amid Evil: depth arrived at 1920x1080 -> "run on"). Wait on the CPU first,
            // like DX12Standalone does after every ExecuteCommandLists.
            WaitDX12Idle();
            m_alloc12->Reset();
            m_cl12->Reset(m_alloc12.Get(), nullptr);

            auto pushBarrier = [](D3D12_RESOURCE_BARRIER* arr, UINT& n, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
                if (!res || before == after) return;
                D3D12_RESOURCE_BARRIER& b = arr[n++];
                b = {};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b.Transition.pResource = res;
                b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                b.Transition.StateBefore = before;
                b.Transition.StateAfter = after;
            };

            D3D12_RESOURCE_BARRIER preB[3]; UINT preN = 0;
            pushBarrier(preB, preN, m_sharedColorIn12.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            pushBarrier(preB, preN, m_sharedColorOut12.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (depth12) pushBarrier(preB, preN, depth12, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (preN > 0) m_cl12->ResourceBarrier(preN, preB);

            DXGI_FORMAT uavFmt = MakeUavCompatibleColorFormat(bbFmt);
            ID3D12Resource* mv12 = m_optFlow.Record(
                m_cl12.Get(), m_sharedColorIn12.Get(), uavFmt, depth12, depthFmt, w, h, m_frameCount == 0);
            auto rc = PluginHost::Get().DispatchFfx(
                &m_ffxCtx, m_cl12.Get(),
                m_sharedColorIn12.Get(), uavFmt,
                depth12, depthFmt,
                m_sharedColorOut12.Get(), uavFmt,
                w, h, dtMs, m_frameCount == 0, mv12);
            dispatched = (rc == FFX_API_RETURN_OK);
            if (!m_loggedFirstDispatch) {
                m_loggedFirstDispatch = true;
                Log("DX11Bridge first DispatchFfx %ux%u fmt=%u depth=%d -> rc=%u", w, h, (unsigned)uavFmt, depth12 ? 1 : 0, (unsigned)rc);
            }

            D3D12_RESOURCE_BARRIER postB[3]; UINT postN = 0;
            pushBarrier(postB, postN, m_sharedColorIn12.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
            pushBarrier(postB, postN, m_sharedColorOut12.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            if (depth12) pushBarrier(postB, postN, depth12, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
            if (postN > 0) m_cl12->ResourceBarrier(postN, postB);

            m_cl12->Close();
            ID3D12CommandList* lists[] = { m_cl12.Get() };
            m_queue12->ExecuteCommandLists(1, lists);

            // 4) GPU-side DX12 -> DX11 sync
            if (m_hasSharedFence && m_ctx11_4 && m_fence12To11 && m_fence11Wait12) {
                m_queue12->Signal(m_fence12To11.Get(), fenceVal);
                m_ctx11_4->Wait(m_fence11Wait12.Get(), fenceVal);
            } else {
                WaitDX12Idle();
            }

            // 5) DX11: Copy sharedColorOut11 -> Backbuffer
            // [freeze 2026-12-24] only replace the game image when OpenNR is enabled and the DX12 device is healthy; otherwise a
            // stale / never-written sharedColorOut (e.g. after a DX12 device removal) froze the screen on an old frame.
            const bool dev12Ok = m_dev12 && m_dev12->GetDeviceRemovedReason() == S_OK;
            if (dispatched && dev12Ok) {
                m_ctx11->CopyResource(bb.Get(), m_sharedColorOut11.Get());
            }
            if (!dev12Ok && !m_loggedDev12Removed) {
                m_loggedDev12Removed = true;
                Log("DX11Bridge: DX12 device removed (reason 0x%08lx) -> showing the game image unchanged", m_dev12 ? (unsigned long)m_dev12->GetDeviceRemovedReason() : 0ul);
            }
        }

        // 6) Render exact OpenNR ImGui UI LAST onto DX11 backbuffer RTV
        if (m_imguiReady && PluginHost::Get().IsMenuOpen()) {
            // Backup RTV
            ComPtr<ID3D11RenderTargetView> prevRtv;
            ComPtr<ID3D11DepthStencilView> prevDsv;
            m_ctx11->OMGetRenderTargets(1, &prevRtv, &prevDsv);

            ImGui_ImplDX11_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();

            StandaloneStatus st{};
            st.apiName = "DX11 -> DX12 Zero-Copy Bridge";
            st.width = w;
            st.height = h;
            st.backbufferFormat = bbFmt;
            st.openNrLoaded = PluginHost::Get().IsOpenNRLoaded();
            st.openNrDispatched = dispatched;
            st.agilityLoaded = m_agilityLoaded;
            st.bridgeSharedFence = m_hasSharedFence;
            st.frameCount = m_frameCount;
            st.fps = m_fps;
            st.depthCandidates = std::move(depthCands);
            st.selectedDepthIndex = selDepth;

            PluginHost::Get().DrawOverlay(st);
            ImGui::Render();

            ID3D11RenderTargetView* rtv = m_rtv11.Get();
            m_ctx11->OMSetRenderTargets(1, &rtv, nullptr);
            ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

            ID3D11RenderTargetView* oldRtv = prevRtv.Get();
            m_ctx11->OMSetRenderTargets(1, &oldRtv, prevDsv.Get());
        }

        m_frameCount++;
    }

    void Shutdown() {
        std::lock_guard<std::mutex> lk(m_mx);
        WaitDX12Idle();
        PluginHost::Get().DestroyFfxContext(&m_ffxCtx);
        if (m_imguiReady) {
            ImGui_ImplDX11_Shutdown();
            ImGui_ImplWin32_Shutdown();
            ImGui::DestroyContext();
            m_imguiReady = false;
        }
        m_optFlow.Shutdown();
        ReleaseSharedResources();
        if (m_idleEvent) { CloseHandle(m_idleEvent); m_idleEvent = nullptr; }
        m_fence11To12.Reset(); m_fence12Wait11.Reset();
        m_fence12To11.Reset(); m_fence11Wait12.Reset();
        m_idleFence12.Reset();
        m_cl12.Reset(); m_alloc12.Reset(); m_queue12.Reset(); m_dev12.Reset();
        m_rtv11.Reset(); m_ctx11_4.Reset(); m_ctx11.Reset();
        m_dev11_5.Reset(); m_dev11_1.Reset(); m_dev11.Reset(); m_sc.Reset();
    }

private:
    void InitDX12Backend() {
        ComPtr<IDXGIDevice> dxgiDev;
        ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(m_dev11.As(&dxgiDev)) && dxgiDev) {
            dxgiDev->GetAdapter(&adapter);
        }

        if (FAILED(CreateAgilityD3D12Device(adapter.Get(), D3D_FEATURE_LEVEL_12_0, &m_dev12, &m_agilityLoaded)) || !m_dev12) {
            Log("DX11Bridge: failed to create internal DX12 device!");
            return;
        }

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        m_dev12->CreateCommandQueue(&qd, IID_PPV_ARGS(&m_queue12));
        m_dev12->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_alloc12));
        m_dev12->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_alloc12.Get(), nullptr, IID_PPV_ARGS(&m_cl12));
        if (m_cl12) m_cl12->Close();

        m_dev12->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_idleFence12));
        m_optFlow.Init(m_dev12.Get(), m_queue12.Get());
        m_idleEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        // Create bidirectional DX11.4 <-> DX12 shared fences for zero-CPU-stall GPU sync
        if (m_dev11_5 && m_ctx11_4) {
            HANDLE h1 = nullptr, h2 = nullptr;
            if (SUCCEEDED(m_dev11_5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&m_fence11To12))) &&
                SUCCEEDED(m_fence11To12->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &h1)) &&
                SUCCEEDED(m_dev12->OpenSharedHandle(h1, IID_PPV_ARGS(&m_fence12Wait11))) &&
                SUCCEEDED(m_dev12->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&m_fence12To11))) &&
                SUCCEEDED(m_dev12->CreateSharedHandle(m_fence12To11.Get(), nullptr, GENERIC_ALL, nullptr, &h2)) &&
                SUCCEEDED(m_dev11_5->OpenSharedFence(h2, IID_PPV_ARGS(&m_fence11Wait12)))) {
                m_hasSharedFence = true;
            }
            if (h1) CloseHandle(h1);
            if (h2) CloseHandle(h2);
        }
    }

    bool CreateSharedTexOnDX12(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags,
                               ComPtr<ID3D12Resource>& out12, ComPtr<ID3D11Texture2D>& out11, const char* tag) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = fmt; rd.SampleDesc = { 1, 0 };
        rd.Flags = flags;
        HRESULT hr1 = m_dev12->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd,
                                                       D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                       IID_PPV_ARGS(&out12));
        if (FAILED(hr1)) {
            Log("DX11Bridge CreateSharedTexOnDX12(%s %ux%u fmt=%u) CreateCommittedResource failed: 0x%08lx", tag, w, h, (unsigned)fmt, (unsigned long)hr1);
            return false;
        }
        HANDLE hShared = nullptr;
        HRESULT hr2 = m_dev12->CreateSharedHandle(out12.Get(), nullptr, GENERIC_ALL, nullptr, &hShared);
        if (FAILED(hr2) || !hShared) {
            Log("DX11Bridge CreateSharedTexOnDX12(%s) CreateSharedHandle failed: 0x%08lx", tag, (unsigned long)hr2);
            out12.Reset();
            return false;
        }
        HRESULT hr3 = m_dev11_1->OpenSharedResource1(hShared, IID_PPV_ARGS(&out11));
        CloseHandle(hShared);
        if (FAILED(hr3)) {
            Log("DX11Bridge CreateSharedTexOnDX12(%s) OpenSharedResource1 failed: 0x%08lx", tag, (unsigned long)hr3);
            out12.Reset();
            return false;
        }
        return true;
    }

    void CreateSharedColorTextures(uint32_t w, uint32_t h, DXGI_FORMAT bbFmt) {
        if (!m_dev11_1 || !m_dev12) return;
        DXGI_FORMAT uavFmt = MakeUavCompatibleColorFormat(bbFmt);
        const D3D12_RESOURCE_FLAGS shFlags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        bool okIn  = CreateSharedTexOnDX12(w, h, uavFmt, shFlags, m_sharedColorIn12, m_sharedColorIn11, "colorIn");
        bool okOut = CreateSharedTexOnDX12(w, h, uavFmt, shFlags, m_sharedColorOut12, m_sharedColorOut11, "colorOut");
        Log("DX11Bridge CreateSharedColorTextures %ux%u bbFmt=%u uavFmt=%u -> in=%d out=%d", w, h, (unsigned)bbFmt, (unsigned)uavFmt, (int)okIn, (int)okOut);
    }

    static DXGI_FORMAT DepthSrvFormat11(DXGI_FORMAT f) {
        switch (f) {
        case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
            return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
            return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32_FLOAT:
            return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_UNORM:
            return DXGI_FORMAT_R16_UNORM;
        default: return DXGI_FORMAT_UNKNOWN;
        }
    }

    bool EnsureDepthCopyShader() {
        if (m_depthCopyCs && m_depthCopyCb) return true;
        if (m_depthCopyFailed || !m_dev11) return false;
        static const char kSrc[] =
            "Texture2D<float> g_src : register(t0);\n"
            "RWTexture2D<float> g_dst : register(u0);\n"
            "cbuffer CB : register(b0) { uint g_w; uint g_h; };\n"
            "[numthreads(16, 16, 1)]\n"
            "void main(uint3 id : SV_DispatchThreadID) {\n"
            "    if (id.x < g_w && id.y < g_h) g_dst[id.xy] = g_src.Load(int3(id.xy, 0));\n"
            "}\n";
        ComPtr<ID3DBlob> code, err;
        HRESULT hr = D3DCompile(kSrc, sizeof(kSrc) - 1, "opennr_depth_copy", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &err);
        if (SUCCEEDED(hr)) hr = m_dev11->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &m_depthCopyCs);
        if (SUCCEEDED(hr)) {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = 16; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            hr = m_dev11->CreateBuffer(&bd, nullptr, &m_depthCopyCb);
        }
        if (FAILED(hr)) {
            m_depthCopyFailed = true;
            Log("DX11Bridge depth copy shader failed: 0x%08lx %s", (unsigned long)hr, err ? (const char*)err->GetBufferPointer() : "");
            return false;
        }
        Log("DX11Bridge depth copy CS compiled (cs_5_0)");
        return true;
    }

    // Copies depth plane 0 of src into the shared R32_FLOAT texture with a DX11 compute shader; restores the game's CS state.
    bool CopyDepthPlaneToShared(ID3D11Texture2D* src, const D3D11_TEXTURE2D_DESC& dd, DXGI_FORMAT srvFmt) {
        // [depth-dsv 2026-12-30] shared implementation; unbinds a DSV / OM UAV of this depth before the SRV read.
        const bool ok = CopyDepthPlaneToSharedImpl(m_dev11.Get(), m_ctx11.Get(), m_depthCopy, src, dd, srvFmt,
                                                   m_sharedDepthUav11.Get(), true);
        return ok;
    }

    void EnsureSharedDepthTexture(uint32_t w, uint32_t h) {
        if (m_sharedDepth11 && m_sharedDepth12 && m_sharedDepthUav11 && m_sharedDepthW == w && m_sharedDepthH == h) return;
        // [freeze 2026-12-24] depth size changed (dynamic resolution / FSR scale): wait before releasing the shared depth.
        if (m_sharedDepth11 || m_sharedDepth12) WaitDX12Idle();
        m_sharedDepthUav11.Reset();
        m_sharedDepth11.Reset();
        m_sharedDepth12.Reset();
        m_sharedDepthW = m_sharedDepthH = 0;
        if (!m_dev11_1 || !m_dev12) return;
        // [depthplane 2026-12-24] 1-plane R32_FLOAT, created on DX12 as SHARED and opened in DX11 via NT handle (like colour)
        const D3D12_RESOURCE_FLAGS fl = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        if (!CreateSharedTexOnDX12(w, h, DXGI_FORMAT_R32_FLOAT, fl, m_sharedDepth12, m_sharedDepth11, "depth")) return;
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R32_FLOAT; ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        HRESULT hr = m_dev11->CreateUnorderedAccessView(m_sharedDepth11.Get(), &ud, &m_sharedDepthUav11);
        if (FAILED(hr)) {
            Log("DX11Bridge shared depth UAV failed: 0x%08lx", (unsigned long)hr);
            m_sharedDepth11.Reset(); m_sharedDepth12.Reset();
            return;
        }
        m_sharedDepthW = w; m_sharedDepthH = h;
        Log("DX11Bridge EnsureSharedDepthTexture %ux%u R32_FLOAT (NT shared) -> OK", w, h);
    }

    void EnsureImGuiDX11() {
        if (m_imguiReady || !m_hwnd || !m_dev11 || !m_ctx11) return;
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::StyleColorsDark();
        ImGui_ImplWin32_Init(m_hwnd);
        ImGui_ImplDX11_Init(m_dev11.Get(), m_ctx11.Get());
        m_imguiReady = true;
    }

    void ReleaseSharedResources() {
        m_sharedColorIn11.Reset(); m_sharedColorIn12.Reset();
        m_sharedColorOut11.Reset(); m_sharedColorOut12.Reset();
        m_sharedDepthUav11.Reset();
        m_sharedDepth11.Reset(); m_sharedDepth12.Reset();
        m_depthSrvTex.Reset(); m_depthSrvTexW = m_depthSrvTexH = 0;
        m_sharedDepthW = m_sharedDepthH = 0;
        m_sharedDepthFmt = DXGI_FORMAT_UNKNOWN;
    }

    void UnbindRtv() {
        if (!m_ctx11 || !m_rtv11) return;
        ID3D11RenderTargetView* nullRtv = nullptr;
        m_ctx11->OMSetRenderTargets(1, &nullRtv, nullptr);
        m_ctx11->Flush();
    }

    void WaitDX12Idle() {
        if (!m_queue12 || !m_idleFence12 || !m_idleEvent) return;
        UINT64 v = ++m_idleFenceVal;
        if (SUCCEEDED(m_queue12->Signal(m_idleFence12.Get(), v))) {
            if (m_idleFence12->GetCompletedValue() < v) {
                m_idleFence12->SetEventOnCompletion(v, m_idleEvent);
                WaitForSingleObject(m_idleEvent, 2000);
            }
        }
    }

    std::mutex m_mx;
    ComPtr<IDXGISwapChain> m_sc;
    ComPtr<ID3D11Device> m_dev11;
    ComPtr<ID3D11Device1> m_dev11_1;
    ComPtr<ID3D11Device5> m_dev11_5;
    ComPtr<ID3D11DeviceContext> m_ctx11;
    ComPtr<ID3D11DeviceContext4> m_ctx11_4;
    ComPtr<ID3D11RenderTargetView> m_rtv11;

    ComPtr<ID3D12Device> m_dev12;
    ComPtr<ID3D12CommandQueue> m_queue12;
    ComPtr<ID3D12CommandAllocator> m_alloc12;
    ComPtr<ID3D12GraphicsCommandList> m_cl12;
    ComPtr<ID3D12Fence> m_idleFence12;
    HANDLE m_idleEvent = nullptr;
    UINT64 m_idleFenceVal = 0;

    ComPtr<ID3D11Fence> m_fence11To12;
    ComPtr<ID3D12Fence> m_fence12Wait11;
    ComPtr<ID3D12Fence> m_fence12To11;
    ComPtr<ID3D11Fence> m_fence11Wait12;
    UINT64 m_bridgeFenceVal = 0;
    bool m_hasSharedFence = false;
    bool m_agilityLoaded = false;
    bool m_loggedFirstDispatch = false;
    OpticalFlowMv m_optFlow;

    ComPtr<ID3D11Texture2D> m_sharedColorIn11;
    ComPtr<ID3D12Resource>  m_sharedColorIn12;
    ComPtr<ID3D11Texture2D> m_sharedColorOut11;
    ComPtr<ID3D12Resource>  m_sharedColorOut12;
    ComPtr<ID3D11Texture2D> m_sharedDepth11;
    ComPtr<ID3D12Resource>  m_sharedDepth12;
    uint32_t m_sharedDepthW = 0, m_sharedDepthH = 0;
    DXGI_FORMAT m_sharedDepthFmt = DXGI_FORMAT_UNKNOWN;
    ComPtr<ID3D11UnorderedAccessView> m_sharedDepthUav11;
    ComPtr<ID3D11ComputeShader> m_depthCopyCs;
    ComPtr<ID3D11Buffer> m_depthCopyCb;
    bool m_depthCopyFailed = false;
    DepthPlaneCopy m_depthCopy;
    ComPtr<ID3D11Texture2D> m_depthSrvTex;
    uint32_t m_depthSrvTexW = 0, m_depthSrvTexH = 0;
    DXGI_FORMAT m_depthSrvTexFmt = DXGI_FORMAT_UNKNOWN;

    ffxContext m_ffxCtx = nullptr;
    HWND m_hwnd = nullptr;
    uint32_t m_width = 0, m_height = 0;
    DXGI_FORMAT m_bbFmt = DXGI_FORMAT_UNKNOWN;
    bool m_imguiReady = false;
    bool m_needsReinit = false;
    bool m_lastInvertDepth = false;
    bool m_loggedDev12Removed = false;
    uint64_t m_frameCount = 0;
    float m_fps = 60.0f;
    std::chrono::steady_clock::time_point m_lastTime{};
};

void InitDX11BridgeHooks() {}

void DX11_OnSwapChainCreated(ID3D11Device* d, IDXGISwapChain* sc, HWND hwnd) {
    DX11Bridge::Get().OnSwapChainCreated(d, sc, hwnd);
}
bool DX11_Handles(IDXGISwapChain* sc) { return DX11Bridge::Get().Handles(sc); }
void DX11_OnPresent(IDXGISwapChain* sc) { DX11Bridge::Get().OnPresent(sc); }
void DX11_OnResizeBefore(IDXGISwapChain* sc) { DX11Bridge::Get().OnResizeBefore(sc); }
void DX11_OnResizeAfter(IDXGISwapChain* sc) { DX11Bridge::Get().OnResizeAfter(sc); }
void DX11_Shutdown() { DX11Bridge::Get().Shutdown(); }

} // namespace onr_sa
