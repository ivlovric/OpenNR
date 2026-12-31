#include "standalone_common.h"
#include "plugin_host.h"
#include "depth_tracker.h"
#include "optical_flow_mv.h"

#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"

#include <chrono>

namespace onr_sa {

struct DX12FrameCtx {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12Resource> backbuffer;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv{};
};

class DX12Standalone {
public:
    static DX12Standalone& Get() {
        static DX12Standalone* inst = new DX12Standalone(); return *inst;
    }

    void OnSwapChainCreated(ID3D12CommandQueue* queue, IDXGISwapChain* sc, HWND hwnd) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (!queue || !sc) return;
        ComPtr<ID3D12Device> dev;
        if (FAILED(queue->GetDevice(IID_PPV_ARGS(&dev))) || !dev) return;

        m_queue = queue;
        m_dev = dev;
        m_sc = sc;
        m_hwnd = hwnd;

        DepthTracker::Get().InstallDX12DeviceHooks(m_dev.Get());
        PluginHost::Get().Initialize();
        if (m_hwnd) PluginHost::Get().AttachWindow(m_hwnd);

        Log("DX12Standalone attached: swapchain=%p queue=%p dev=%p hwnd=%p",
            (void*)sc, (void*)queue, (void*)dev.Get(), (void*)hwnd);
    }

    bool Handles(IDXGISwapChain* sc) const {
        return m_sc.Get() == sc && m_dev != nullptr && m_queue != nullptr;
    }

    void OnResizeBefore(IDXGISwapChain* sc) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (m_sc.Get() != sc) return;
        WaitGpuIdle();
        m_optFlow.ResetResources();
        ReleaseSwapChainResources();
        DepthTracker::Get().ResetAll();
    }

    void OnResizeAfter(IDXGISwapChain* sc) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (m_sc.Get() != sc) return;
        m_needsReinit = true;
    }

    void OnPresent(IDXGISwapChain* sc) {
        std::lock_guard<std::mutex> lk(m_mx);
        if (m_sc.Get() != sc || !m_dev || !m_queue) return;

        DXGI_SWAP_CHAIN_DESC sd{};
        if (FAILED(sc->GetDesc(&sd))) return;
        uint32_t w = sd.BufferDesc.Width;
        uint32_t h = sd.BufferDesc.Height;
        DXGI_FORMAT bbFmt = sd.BufferDesc.Format;
        if (w == 0 || h == 0) return;

        if (!m_hwnd && sd.OutputWindow) {
            m_hwnd = sd.OutputWindow;
            PluginHost::Get().AttachWindow(m_hwnd);
        }

        if (m_needsReinit || m_width != w || m_height != h || m_bbFmt != bbFmt || m_frames.empty()) {
            WaitGpuIdle();
            ReleaseSwapChainResources();
            if (!InitResources(sc, sd)) return;
            m_needsReinit = false;
        }

        if (PluginHost::Get().ConsumeReinitRequest() || m_lastInvertDepth != PluginHost::Get().Config().invertDepth) {
            WaitGpuIdle();
            PluginHost::Get().DestroyFfxContext(&m_ffxCtx);
            m_lastInvertDepth = PluginHost::Get().Config().invertDepth;
        }

        if (!m_ffxCtx && PluginHost::Get().IsOpenNRLoaded()) {
            DXGI_FORMAT uavFmt = MakeUavCompatibleColorFormat(bbFmt);
            bool hdr = IsHdrFormat(bbFmt);
            bool nonLinear = !hdr;
            auto rc = PluginHost::Get().CreateFfxContext(&m_ffxCtx, m_dev.Get(), w, h, hdr, nonLinear, m_lastInvertDepth);
            Log("DX12Standalone CreateFfxContext %ux%u fmt=%u -> rc=%u", w, h, (unsigned)uavFmt, (unsigned)rc);
        }

        ComPtr<IDXGISwapChain3> sc3;
        UINT bbIdx = 0;
        if (SUCCEEDED(sc->QueryInterface(IID_PPV_ARGS(&sc3))) && sc3) {
            bbIdx = sc3->GetCurrentBackBufferIndex();
        }
        if (bbIdx >= m_frames.size()) bbIdx = 0;
        auto& fr = m_frames[bbIdx];

        // Timing
        auto now = std::chrono::steady_clock::now();
        float dtMs = 16.666f;
        if (m_frameCount > 0) {
            dtMs = std::chrono::duration<float, std::milli>(now - m_lastTime).count();
            m_fps = m_fps * 0.9f + (dtMs > 0.01f ? 1000.0f / dtMs : 60.0f) * 0.1f;
        }
        m_lastTime = now;

        // Track depth
        std::vector<DepthCandidateInfo> depthCands;
        int selDepth = -1;
        ID3D12Resource* sceneDepth = DepthTracker::Get().ResolveDX12DepthForFrame(w, h, depthCands, selDepth);

        fr.alloc->Reset();
        m_cl->Reset(fr.alloc.Get(), nullptr);

        bool dispatched = false;
        if (m_ffxCtx && m_colorIn && m_colorOut) {
            // 1) Backbuffer -> colorIn
            D3D12_RESOURCE_BARRIER b1[2]{};
            b1[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b1[0].Transition = { fr.backbuffer.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE };
            b1[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b1[1].Transition = { m_colorIn.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
            m_cl->ResourceBarrier(2, b1);
            m_cl->CopyResource(m_colorIn.Get(), fr.backbuffer.Get());

            D3D12_RESOURCE_BARRIER b2[1]{};
            b2[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b2[0].Transition = { m_colorIn.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
            m_cl->ResourceBarrier(1, b2);

            DXGI_FORMAT depthFmt = sceneDepth ? sceneDepth->GetDesc().Format : DXGI_FORMAT_UNKNOWN;
            DXGI_FORMAT uavFmt = MakeUavCompatibleColorFormat(bbFmt);
            ID3D12Resource* mv12 = m_optFlow.Record(
                m_cl.Get(), m_colorIn.Get(), uavFmt, sceneDepth, depthFmt, w, h, m_frameCount == 0);
            auto rc = PluginHost::Get().DispatchFfx(
                &m_ffxCtx, m_cl.Get(),
                m_colorIn.Get(), uavFmt,
                sceneDepth, depthFmt,
                m_colorOut.Get(), uavFmt,
                w, h, dtMs, m_frameCount == 0, mv12);
            dispatched = (rc == FFX_API_RETURN_OK);

            // 2) colorOut -> Backbuffer
            D3D12_RESOURCE_BARRIER b3[2]{};
            b3[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b3[0].Transition = { m_colorOut.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
            b3[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b3[1].Transition = { fr.backbuffer.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST };
            m_cl->ResourceBarrier(2, b3);
            m_cl->CopyResource(fr.backbuffer.Get(), m_colorOut.Get());

            D3D12_RESOURCE_BARRIER b4[2]{};
            b4[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b4[0].Transition = { m_colorOut.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
            b4[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b4[1].Transition = { fr.backbuffer.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET };
            m_cl->ResourceBarrier(2, b4);
        } else {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { fr.backbuffer.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                             D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET };
            m_cl->ResourceBarrier(1, &b);
        }

        // 3) Render ImGui overlay LAST onto backbuffer RTV
        if (m_imguiReady && PluginHost::Get().IsMenuOpen()) {
            ImGui_ImplDX12_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();

            StandaloneStatus st{};
            st.apiName = "DX12 Standalone";
            st.width = w;
            st.height = h;
            st.backbufferFormat = bbFmt;
            st.openNrLoaded = PluginHost::Get().IsOpenNRLoaded();
            st.openNrDispatched = dispatched;
            st.agilityLoaded = true;
            st.frameCount = m_frameCount;
            st.fps = m_fps;
            st.depthCandidates = std::move(depthCands);
            st.selectedDepthIndex = selDepth;

            PluginHost::Get().DrawOverlay(st);
            ImGui::Render();

            m_cl->OMSetRenderTargets(1, &fr.rtv, FALSE, nullptr);
            ID3D12DescriptorHeap* heaps[] = { m_srvHeap.Get() };
            m_cl->SetDescriptorHeaps(1, heaps);
            ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), m_cl.Get());
        }

        // Transition back to PRESENT
        D3D12_RESOURCE_BARRIER bEnd{};
        bEnd.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bEnd.Transition = { fr.backbuffer.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT };
        m_cl->ResourceBarrier(1, &bEnd);

        m_cl->Close();
        ID3D12CommandList* lists[] = { m_cl.Get() };
        m_queue->ExecuteCommandLists(1, lists);
        WaitGpuIdle();
        m_frameCount++;
    }

    void Shutdown() {
        std::lock_guard<std::mutex> lk(m_mx);
        WaitGpuIdle();
        PluginHost::Get().DestroyFfxContext(&m_ffxCtx);
        if (m_imguiReady) {
            ImGui_ImplDX12_Shutdown();
            ImGui_ImplWin32_Shutdown();
            ImGui::DestroyContext();
            m_imguiReady = false;
        }
        m_optFlow.Shutdown();
        ReleaseSwapChainResources();
        if (m_fenceEvent) { CloseHandle(m_fenceEvent); m_fenceEvent = nullptr; }
        m_fence.Reset();
        m_cl.Reset();
        m_srvHeap.Reset();
        m_rtvHeap.Reset();
        m_sc.Reset();
        m_queue.Reset();
        m_dev.Reset();
    }

private:
    bool InitResources(IDXGISwapChain* sc, const DXGI_SWAP_CHAIN_DESC& sd) {
        m_width = sd.BufferDesc.Width;
        m_height = sd.BufferDesc.Height;
        m_bbFmt = sd.BufferDesc.Format;
        UINT bufCount = sd.BufferCount > 0 ? sd.BufferCount : 2;

        D3D12_DESCRIPTOR_HEAP_DESC rtvDesc{};
        rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        rtvDesc.NumDescriptors = bufCount;
        if (FAILED(m_dev->CreateDescriptorHeap(&rtvDesc, IID_PPV_ARGS(&m_rtvHeap)))) return false;

        if (!m_srvHeap) {
            D3D12_DESCRIPTOR_HEAP_DESC srvDesc{};
            srvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            srvDesc.NumDescriptors = 4;
            srvDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            if (FAILED(m_dev->CreateDescriptorHeap(&srvDesc, IID_PPV_ARGS(&m_srvHeap)))) return false;
        }

        if (!m_fence) {
            m_dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence));
        m_optFlow.Init(m_dev.Get(), m_queue.Get());
            m_fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        }

        UINT rtvIncr = m_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = m_rtvHeap->GetCPUDescriptorHandleForHeapStart();
        m_frames.resize(bufCount);
        for (UINT i = 0; i < bufCount; ++i) {
            if (FAILED(sc->GetBuffer(i, IID_PPV_ARGS(&m_frames[i].backbuffer)))) return false;
            m_dev->CreateRenderTargetView(m_frames[i].backbuffer.Get(), nullptr, rtvHandle);
            m_frames[i].rtv = rtvHandle;
            rtvHandle.ptr += rtvIncr;
            if (FAILED(m_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_frames[i].alloc)))) return false;
        }

        if (!m_cl) {
            if (FAILED(m_dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_frames[0].alloc.Get(), nullptr, IID_PPV_ARGS(&m_cl)))) return false;
            m_cl->Close();
            DepthTracker::Get().InstallDX12CommandListHooks(m_cl.Get());
        }

        // Create internal UAV-compatible colorIn and colorOut
        DXGI_FORMAT uavFmt = MakeUavCompatibleColorFormat(m_bbFmt);
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = m_width;
        rd.Height = m_height;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = uavFmt;
        rd.SampleDesc = { 1, 0 };
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

        rd.Flags = D3D12_RESOURCE_FLAG_NONE;
        m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&m_colorIn));

        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&m_colorOut));

        if (!m_imguiReady && m_hwnd) {
            IMGUI_CHECKVERSION();
            ImGui::CreateContext();
            ImGui::StyleColorsDark();
            ImGui_ImplWin32_Init(m_hwnd);
            ImGui_ImplDX12_InitInfo ii{};
            ii.Device = m_dev.Get();
            ii.CommandQueue = m_queue.Get();
            ii.NumFramesInFlight = (int)bufCount;
            ii.RTVFormat = m_bbFmt;
            ii.SrvDescriptorHeap = m_srvHeap.Get();
            struct SimpleSrvAlloc { D3D12_CPU_DESCRIPTOR_HANDLE c0; D3D12_GPU_DESCRIPTOR_HANDLE g0; UINT incr; UINT next; };
            static SimpleSrvAlloc s_sa{};
            s_sa = { m_srvHeap->GetCPUDescriptorHandleForHeapStart(), m_srvHeap->GetGPUDescriptorHandleForHeapStart(), m_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), 0 };
            ii.UserData = &s_sa;
            ii.SrvDescriptorAllocFn = [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu, D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu) { auto* a = static_cast<SimpleSrvAlloc*>(info->UserData); UINT idx = a->next++ % 4; out_cpu->ptr = a->c0.ptr + SIZE_T(idx) * a->incr; out_gpu->ptr = a->g0.ptr + UINT64(idx) * a->incr; };
            ii.SrvDescriptorFreeFn = [](ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {};
            ImGui_ImplDX12_Init(&ii);
            m_imguiReady = true;
        }
        return true;
    }

    void ReleaseSwapChainResources() {
        m_frames.clear();
        m_colorIn.Reset();
        m_colorOut.Reset();
        m_rtvHeap.Reset();
    }

    void WaitGpuIdle() {
        if (!m_queue || !m_fence || !m_fenceEvent) return;
        UINT64 v = ++m_fenceVal;
        if (SUCCEEDED(m_queue->Signal(m_fence.Get(), v))) {
            if (m_fence->GetCompletedValue() < v) {
                m_fence->SetEventOnCompletion(v, m_fenceEvent);
                WaitForSingleObject(m_fenceEvent, 2000);
            }
        }
    }

    std::mutex m_mx;
    ComPtr<ID3D12Device> m_dev;
    ComPtr<ID3D12CommandQueue> m_queue;
    ComPtr<IDXGISwapChain> m_sc;
    ComPtr<ID3D12GraphicsCommandList> m_cl;
    ComPtr<ID3D12DescriptorHeap> m_rtvHeap;
    ComPtr<ID3D12DescriptorHeap> m_srvHeap;
    ComPtr<ID3D12Resource> m_colorIn;
    ComPtr<ID3D12Resource> m_colorOut;
    OpticalFlowMv m_optFlow;
    ComPtr<ID3D12Fence> m_fence;
    HANDLE m_fenceEvent = nullptr;
    UINT64 m_fenceVal = 0;
    std::vector<DX12FrameCtx> m_frames;
    ffxContext m_ffxCtx = nullptr;
    HWND m_hwnd = nullptr;
    uint32_t m_width = 0, m_height = 0;
    DXGI_FORMAT m_bbFmt = DXGI_FORMAT_UNKNOWN;
    bool m_imguiReady = false;
    bool m_needsReinit = false;
    bool m_lastInvertDepth = false;
    uint64_t m_frameCount = 0;
    float m_fps = 60.0f;
    std::chrono::steady_clock::time_point m_lastTime{};
};

void InitDX12StandaloneHooks() {}

void DX12_OnSwapChainCreated(ID3D12CommandQueue* q, IDXGISwapChain* sc, HWND hwnd) {
    DX12Standalone::Get().OnSwapChainCreated(q, sc, hwnd);
}
bool DX12_Handles(IDXGISwapChain* sc) { return DX12Standalone::Get().Handles(sc); }
void DX12_OnPresent(IDXGISwapChain* sc) { DX12Standalone::Get().OnPresent(sc); }
void DX12_OnResizeBefore(IDXGISwapChain* sc) { DX12Standalone::Get().OnResizeBefore(sc); }
void DX12_OnResizeAfter(IDXGISwapChain* sc) { DX12Standalone::Get().OnResizeAfter(sc); }
void DX12_Shutdown() { DX12Standalone::Get().Shutdown(); }

} // namespace onr_sa
