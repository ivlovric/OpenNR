#pragma once
#include <atomic>
#include "standalone_common.h"

namespace onr_sa {

// Tracks DX11 and DX12 DepthStencilViews per frame (GenericDepth-style heuristic + pre-clear snapshot).
class DepthTracker {
public:
    static DepthTracker& Get();

    // DX11 hooks
    void InstallDX11ContextHooks(ID3D11DeviceContext* ctx);
    void OnDX11OMSetRenderTargets(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv);
    void OnDX11Draw(ID3D11DeviceContext* ctx, uint32_t drawWeight);
    void OnDX11ClearDepthStencilView(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv);

    ID3D11Texture2D* ResolveDX11DepthForFrame(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                                              uint32_t bbW, uint32_t bbH,
                                              std::vector<DepthCandidateInfo>& outCandidates,
                                              int& outSelectedIdx);

    // DX12 hooks
    void InstallDX12DeviceHooks(ID3D12Device* dev);
    void InstallDX12CommandListHooks(ID3D12GraphicsCommandList* cl);
    void OnDX12CreateDSV(ID3D12Resource* res, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE handle);
    void OnDX12OMSetRenderTargets(ID3D12GraphicsCommandList* cl, const D3D12_CPU_DESCRIPTOR_HANDLE* dsv);
    void OnDX12Draw(ID3D12GraphicsCommandList* cl, uint32_t drawWeight);
    void OnDX12ClearDSV(ID3D12GraphicsCommandList* cl, D3D12_CPU_DESCRIPTOR_HANDLE dsv);

    ID3D12Resource* ResolveDX12DepthForFrame(uint32_t bbW, uint32_t bbH,
                                             std::vector<DepthCandidateInfo>& outCandidates,
                                             int& outSelectedIdx);

    void ResetAll();

private:
    DepthTracker() = default;

    struct DX11Entry {
        ID3D11Texture2D* tex = nullptr;
        ComPtr<ID3D11Texture2D> liveRef;
        ComPtr<ID3D11Texture2D> preClearSnapshot;
        uint32_t width = 0;
        uint32_t height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        uint32_t draws = 0;
        uint32_t drawsAtSnapshot = 0;
        uint32_t clears = 0;
        uint32_t drawsSinceClear = 0;      // draws into this texture since its previous depth clear
        uint32_t snapshotSegmentDraws = 0; // drawsSinceClear at the clear that produced the held snapshot
        bool snapshotValid = false;        // snapshot taken earlier in this frame
        uint32_t snapshotsTaken = 0;
        uint32_t snapshotsKept = 0;        // clears that kept the existing snapshot
        uint32_t mipLevels = 1;
        uint32_t arraySize = 1;
        uint32_t samples = 1;
        uint32_t snapMipLevels = 0;
        uint32_t snapArraySize = 0;
        int liveContent = -1;   // -1 unknown, 0 constant, 1 varied (last content check)
        float liveMin = 0, liveMax = 0, snapMin = 0, snapMax = 0;
        uint32_t bindFlags = 0;
    };

    struct DX12DsvInfo {
        ID3D12Resource* res = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    };

    struct DX12Entry {
        ID3D12Resource* res = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        uint32_t draws = 0;
        uint32_t clears = 0;
    };

    void LogDX11DepthCandidates(const std::vector<DepthCandidateInfo>& cands, int chosen, int manualIndex,
                                uint32_t bbW, uint32_t bbH);

    std::mutex m_mx11;
    std::vector<DX11Entry> m_dx11Entries;
    ID3D11Texture2D* m_dx11BoundTex = nullptr;
    bool m_dx11Hooked = false;
    uint64_t m_dx11LogFrame = 0;
    uint64_t m_dx11LogSig = 0;
    bool m_dx11LogInit = false;
    std::atomic<uint32_t> m_dx11DeferredDraws{0};
    std::atomic<uint32_t> m_dx11DeferredClears{0};
    std::atomic<uint32_t> m_dx11MsaaBinds{0};
    uint64_t m_dx11ContentFrame = 0;
    bool m_dx11ContentFresh = false;
    bool m_dx11AutoSwitched = false;
    int m_dx11AutoLastAlt = -1;

    std::mutex m_mx12;
    std::vector<std::pair<SIZE_T, DX12DsvInfo>> m_dx12DsvMap;
    std::vector<DX12Entry> m_dx12Entries;
    ID3D12Resource* m_dx12BoundRes = nullptr;
    bool m_dx12DevHooked = false;
    bool m_dx12ClHooked = false;
};

} // namespace onr_sa
