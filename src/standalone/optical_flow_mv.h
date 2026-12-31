#pragma once
#include "standalone_common.h"

namespace onr_sa {

// Pure HLSL (cs_6_2) depth-guided pyramidal Optical Flow MV generator for Standalone mode.
// Produces full-resolution R16G16_FLOAT backward MVs (prev_px - cur_px) matching OpenNR/FFX convention.
class OpticalFlowMv {
public:
    bool Init(ID3D12Device* dev, ID3D12CommandQueue* queue);
    void ResetResources();
    void Shutdown();

    ID3D12Resource* Record(ID3D12GraphicsCommandList* cl,
                           ID3D12Resource* colorIn, DXGI_FORMAT colorFmt,
                           ID3D12Resource* depthIn, DXGI_FORMAT depthFmt,
                           uint32_t w, uint32_t h, bool reset);

    float LastGpuMs() const { return m_lastGpuMs; }

private:
    bool EnsureResources(uint32_t w, uint32_t h);
    void CreateSrv(UINT slot, ID3D12Resource* res, DXGI_FORMAT fmt);
    void CreateUav(UINT slot, ID3D12Resource* res, DXGI_FORMAT fmt);

    ComPtr<ID3D12Device> m_dev;
    ComPtr<ID3D12RootSignature> m_rs;
    ComPtr<ID3D12PipelineState> m_psoDown0, m_psoDown2, m_psoMatch, m_psoSmooth, m_psoUpsample;
    ComPtr<ID3D12DescriptorHeap> m_heap;
    UINT m_descInc = 0;

    ComPtr<ID3D12QueryHeap> m_tsHeap;
    ComPtr<ID3D12Resource> m_tsReadback;
    UINT64 m_tsFreq = 1;
    float m_lastGpuMs = 0.0f;
    bool m_tsValid = false;

    ComPtr<ID3D12Resource> m_diagRb;
    bool m_diagEnabled = false;
    uint32_t m_diagFrame = 0;

    uint32_t m_w = 0, m_h = 0;
    uint32_t m_pw[3]{}, m_ph[3]{};
    ComPtr<ID3D12Resource> m_luma[2][3];
    ComPtr<ID3D12Resource> m_flow[3];
    ComPtr<ID3D12Resource> m_flowSmooth;
    ComPtr<ID3D12Resource> m_mvOut;
    D3D12_RESOURCE_STATES m_lumaState[2][3]{};
    D3D12_RESOURCE_STATES m_flowState[3]{};
    D3D12_RESOURCE_STATES m_smoothState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES m_mvState = D3D12_RESOURCE_STATE_COMMON;

    int m_curIdx = 0;
    bool m_hasPrev = false;
    bool m_ready = false;
};

} // namespace onr_sa
