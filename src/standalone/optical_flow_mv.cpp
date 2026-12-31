#include "optical_flow_mv.h"
#include "of_down0.h"
#include "of_down2.h"
#include "of_match.h"
#include "of_smooth.h"
#include "of_upsample.h"
#include <algorithm>
#include <cmath>

namespace onr_sa {

namespace {
struct OFParams {
    uint32_t srcW, srcH, dstW, dstH;
    uint32_t hasDepth, hasCoarse, isFirst, searchR;
    float    scaleX, scaleY, depthWeight, pad0;
};

DXGI_FORMAT MakeSrvDepthFormat(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_R32_TYPELESS:
        case DXGI_FORMAT_R32_FLOAT:                return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:    return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_D16_UNORM:
        case DXGI_FORMAT_R16_TYPELESS:
        case DXGI_FORMAT_R16_UNORM:                return DXGI_FORMAT_R16_UNORM;
        default:                                   return DXGI_FORMAT_UNKNOWN;
    }
}

void Transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* res,
                D3D12_RESOURCE_STATES& curState, D3D12_RESOURCE_STATES newState) {
    if (!res || curState == newState) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = curState;
    b.Transition.StateAfter = newState;
    cl->ResourceBarrier(1, &b);
    curState = newState;
}

float HalfToFloat(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m != 0) {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        } else {
            f = s;
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out = 0.0f;
    memcpy(&out, &f, sizeof(out));
    return out;
}
} // namespace

bool OpticalFlowMv::Init(ID3D12Device* dev, ID3D12CommandQueue* queue) {
    if (m_ready || !dev) return m_ready;
    m_dev = dev;
    if (queue) {
        UINT64 freq = 0;
        if (SUCCEEDED(queue->GetTimestampFrequency(&freq)) && freq > 0) m_tsFreq = freq;
    }

    char envBuf[8] = {};
    m_diagEnabled = GetEnvironmentVariableA("OPENNR_OF_DIAG", envBuf, sizeof(envBuf)) > 0 && envBuf[0] == '1';

    D3D12_DESCRIPTOR_RANGE rSrv{};
    rSrv.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rSrv.NumDescriptors = 3;
    rSrv.BaseShaderRegister = 0;
    rSrv.OffsetInDescriptorsFromTableStart = 0;

    D3D12_DESCRIPTOR_RANGE rUav{};
    rUav.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    rUav.NumDescriptors = 1;
    rUav.BaseShaderRegister = 0;
    rUav.OffsetInDescriptorsFromTableStart = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants = { 0, 0, 12 };
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = { 1, &rSrv };
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable = { 1, &rUav };
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3;
    rsd.pParameters = params;
    ComPtr<ID3DBlob> sig, err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err))) {
        Log("OpticalFlowMv: D3D12SerializeRootSignature failed");
        return false;
    }
    if (FAILED(m_dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&m_rs)))) {
        Log("OpticalFlowMv: CreateRootSignature failed");
        return false;
    }

    auto mkPso = [&](const unsigned char* bc, size_t sz, ComPtr<ID3D12PipelineState>& out, const char* name) -> bool {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = m_rs.Get();
        pd.CS = { bc, sz };
        HRESULT hr = m_dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
        if (FAILED(hr)) { Log("OpticalFlowMv: PSO %s failed 0x%08lx", name, (unsigned long)hr); return false; }
        return true;
    };
    if (!mkPso(g_CSOFDown0, sizeof(g_CSOFDown0), m_psoDown0, "Down0") ||
        !mkPso(g_CSOFDown2, sizeof(g_CSOFDown2), m_psoDown2, "Down2") ||
        !mkPso(g_CSOFMatch, sizeof(g_CSOFMatch), m_psoMatch, "Match") ||
        !mkPso(g_CSOFSmooth, sizeof(g_CSOFSmooth), m_psoSmooth, "Smooth") ||
        !mkPso(g_CSOFUpsample, sizeof(g_CSOFUpsample), m_psoUpsample, "Upsample")) {
        return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 32;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(m_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_heap)))) {
        Log("OpticalFlowMv: CreateDescriptorHeap failed");
        return false;
    }
    m_descInc = m_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = 2;
    if (SUCCEEDED(m_dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&m_tsHeap)))) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = 16; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc = { 1, 0 }; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&m_tsReadback));
    }

    if (m_diagEnabled) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = 256; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc = { 1, 0 }; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&m_diagRb));
    }

    m_ready = true;
    Log("OpticalFlowMv initialized (cs_6_2 pyramidal 1/4->1/8->1/16, diag=%d)", (int)m_diagEnabled);
    return true;
}

bool OpticalFlowMv::EnsureResources(uint32_t w, uint32_t h) {
    if (m_w == w && m_h == h && m_mvOut) return true;
    ResetResources();
    if (!m_dev || w < 16 || h < 16) return false;

    m_w = w; m_h = h;
    m_pw[0] = (std::max)(16u, (w + 3u) / 4u);
    m_ph[0] = (std::max)(16u, (h + 3u) / 4u);
    m_pw[1] = (std::max)(8u,  (m_pw[0] + 1u) / 2u);
    m_ph[1] = (std::max)(8u,  (m_ph[0] + 1u) / 2u);
    m_pw[2] = (std::max)(4u,  (m_pw[1] + 1u) / 2u);
    m_ph[2] = (std::max)(4u,  (m_ph[1] + 1u) / 2u);

    auto mkTex = [&](uint32_t tw, uint32_t th, ComPtr<ID3D12Resource>& out, D3D12_RESOURCE_STATES& st) -> bool {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = tw; rd.Height = th; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_R16G16_FLOAT;
        rd.SampleDesc = { 1, 0 };
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        st = D3D12_RESOURCE_STATE_COMMON;
        return SUCCEEDED(m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&out)));
    };

    for (int i = 0; i < 3; ++i) {
        if (!mkTex(m_pw[i], m_ph[i], m_luma[0][i], m_lumaState[0][i])) return false;
        if (!mkTex(m_pw[i], m_ph[i], m_luma[1][i], m_lumaState[1][i])) return false;
        if (!mkTex(m_pw[i], m_ph[i], m_flow[i],    m_flowState[i]))    return false;
    }
    if (!mkTex(m_pw[0], m_ph[0], m_flowSmooth, m_smoothState)) return false;
    if (!mkTex(w, h, m_mvOut, m_mvState)) return false;

    m_curIdx = 0;
    m_hasPrev = false;
    m_tsValid = false;
    Log("OpticalFlowMv resources %ux%u (pyr %ux%u -> %ux%u -> %ux%u)",
        w, h, m_pw[0], m_ph[0], m_pw[1], m_ph[1], m_pw[2], m_ph[2]);
    return true;
}

void OpticalFlowMv::CreateSrv(UINT slot, ID3D12Resource* res, DXGI_FORMAT fmt) {
    D3D12_CPU_DESCRIPTOR_HANDLE h = m_heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += SIZE_T(slot) * m_descInc;
    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = fmt;
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    m_dev->CreateShaderResourceView(res, &sd, h);
}

void OpticalFlowMv::CreateUav(UINT slot, ID3D12Resource* res, DXGI_FORMAT fmt) {
    D3D12_CPU_DESCRIPTOR_HANDLE h = m_heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += SIZE_T(slot) * m_descInc;
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = fmt;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_dev->CreateUnorderedAccessView(res, nullptr, &ud, h);
}

ID3D12Resource* OpticalFlowMv::Record(ID3D12GraphicsCommandList* cl,
                                      ID3D12Resource* colorIn, DXGI_FORMAT colorFmt,
                                      ID3D12Resource* depthIn, DXGI_FORMAT depthFmt,
                                      uint32_t w, uint32_t h, bool reset) {
    if (!m_ready || !cl || !colorIn) return nullptr;
    if (!EnsureResources(w, h)) return nullptr;

    if (m_tsValid && m_tsReadback) {
        UINT64* ts = nullptr;
        D3D12_RANGE r{ 0, 16 };
        if (SUCCEEDED(m_tsReadback->Map(0, &r, (void**)&ts)) && ts) {
            if (ts[1] > ts[0] && m_tsFreq > 0) {
                float ms = float(double(ts[1] - ts[0]) * 1000.0 / double(m_tsFreq));
                m_lastGpuMs = (m_lastGpuMs > 0.0f) ? (m_lastGpuMs * 0.85f + ms * 0.15f) : ms;
            }
            D3D12_RANGE w0{ 0, 0 };
            m_tsReadback->Unmap(0, &w0);
        }
    }
    if (m_diagEnabled && m_diagRb && m_diagFrame > 0) {
        uint16_t* px = nullptr;
        D3D12_RANGE r{ 0, 4 };
        if (SUCCEEDED(m_diagRb->Map(0, &r, (void**)&px)) && px) {
            float mvx = HalfToFloat(px[0]), mvy = HalfToFloat(px[1]);
            Log("OF_DIAG frame=%u centerMV=(%.2f, %.2f) px gpu=%.3f ms", m_diagFrame - 1, mvx, mvy, m_lastGpuMs);
            D3D12_RANGE w0{ 0, 0 };
            m_diagRb->Unmap(0, &w0);
        }
    }

    DXGI_FORMAT srvDepthFmt = depthIn ? MakeSrvDepthFormat(depthFmt) : DXGI_FORMAT_UNKNOWN;
    bool useDepth = (depthIn != nullptr && srvDepthFmt != DXGI_FORMAT_UNKNOWN);
    bool isFirst = reset || !m_hasPrev;

    int cur = m_curIdx;
    int prv = 1 - m_curIdx;

    if (m_tsHeap) cl->EndQuery(m_tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);

    ID3D12DescriptorHeap* heaps[] = { m_heap.Get() };
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(m_rs.Get());

    auto bindPass = [&](UINT passIdx) {
        D3D12_GPU_DESCRIPTOR_HANDLE base = m_heap->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE hSrv{ base.ptr + SIZE_T(passIdx * 4) * m_descInc };
        D3D12_GPU_DESCRIPTOR_HANDLE hUav{ base.ptr + SIZE_T(passIdx * 4 + 3) * m_descInc };
        cl->SetComputeRootDescriptorTable(1, hSrv);
        cl->SetComputeRootDescriptorTable(2, hUav);
    };

    Transition(cl, m_luma[cur][0].Get(), m_lumaState[cur][0], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(0, colorIn, colorFmt);
    CreateSrv(1, useDepth ? depthIn : colorIn, useDepth ? srvDepthFmt : colorFmt);
    CreateSrv(2, colorIn, colorFmt);
    CreateUav(3, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ w, h, m_pw[0], m_ph[0], useDepth ? 1u : 0u, 0, 0, 0, 1.0f, 1.0f, 0.15f, 0.0f };
        cl->SetPipelineState(m_psoDown0.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(0);
        cl->Dispatch((m_pw[0] + 7) / 8, (m_ph[0] + 7) / 8, 1);
    }

    Transition(cl, m_luma[cur][0].Get(), m_lumaState[cur][0], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, m_luma[cur][1].Get(), m_lumaState[cur][1], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(4, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(5, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(6, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateUav(7, m_luma[cur][1].Get(), DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[0], m_ph[0], m_pw[1], m_ph[1], 0, 0, 0, 0, 1.0f, 1.0f, 0.0f, 0.0f };
        cl->SetPipelineState(m_psoDown2.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(1);
        cl->Dispatch((m_pw[1] + 7) / 8, (m_ph[1] + 7) / 8, 1);
    }

    Transition(cl, m_luma[cur][1].Get(), m_lumaState[cur][1], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(cl, m_luma[cur][2].Get(), m_lumaState[cur][2], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(8,  m_luma[cur][1].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(9,  m_luma[cur][1].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(10, m_luma[cur][1].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateUav(11, m_luma[cur][2].Get(), DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[1], m_ph[1], m_pw[2], m_ph[2], 0, 0, 0, 0, 1.0f, 1.0f, 0.0f, 0.0f };
        cl->SetPipelineState(m_psoDown2.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(2);
        cl->Dispatch((m_pw[2] + 7) / 8, (m_ph[2] + 7) / 8, 1);
    }
    Transition(cl, m_luma[cur][2].Get(), m_lumaState[cur][2], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    for (int i = 0; i < 3; ++i) {
        Transition(cl, m_luma[prv][i].Get(), m_lumaState[prv][i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    Transition(cl, m_flow[2].Get(), m_flowState[2], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(12, m_luma[cur][2].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(13, m_luma[prv][2].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(14, m_luma[cur][2].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateUav(15, m_flow[2].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[2], m_ph[2], m_pw[2], m_ph[2], useDepth ? 1u : 0u, 0, isFirst ? 1u : 0u, 3, 1.0f, 1.0f, 0.25f, 0.0f };
        cl->SetPipelineState(m_psoMatch.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(3);
        cl->Dispatch((m_pw[2] + 7) / 8, (m_ph[2] + 7) / 8, 1);
    }
    Transition(cl, m_flow[2].Get(), m_flowState[2], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    Transition(cl, m_flow[1].Get(), m_flowState[1], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(16, m_luma[cur][1].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(17, m_luma[prv][1].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(18, m_flow[2].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    CreateUav(19, m_flow[1].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[2], m_ph[2], m_pw[1], m_ph[1], useDepth ? 1u : 0u, 1, isFirst ? 1u : 0u, 2,
                    float(m_pw[1]) / float(m_pw[2]), float(m_ph[1]) / float(m_ph[2]), 0.25f, 0.0f };
        cl->SetPipelineState(m_psoMatch.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(4);
        cl->Dispatch((m_pw[1] + 7) / 8, (m_ph[1] + 7) / 8, 1);
    }
    Transition(cl, m_flow[1].Get(), m_flowState[1], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    Transition(cl, m_flow[0].Get(), m_flowState[0], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(20, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(21, m_luma[prv][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(22, m_flow[1].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    CreateUav(23, m_flow[0].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[1], m_ph[1], m_pw[0], m_ph[0], useDepth ? 1u : 0u, 1, isFirst ? 1u : 0u, 2,
                    float(m_pw[0]) / float(m_pw[1]), float(m_ph[0]) / float(m_ph[1]), 0.25f, 0.0f };
        cl->SetPipelineState(m_psoMatch.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(5);
        cl->Dispatch((m_pw[0] + 7) / 8, (m_ph[0] + 7) / 8, 1);
    }
    Transition(cl, m_flow[0].Get(), m_flowState[0], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    Transition(cl, m_flowSmooth.Get(), m_smoothState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(24, m_flow[0].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(25, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(26, m_flow[0].Get(),      DXGI_FORMAT_R16G16_FLOAT);
    CreateUav(27, m_flowSmooth.Get(),   DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[0], m_ph[0], m_pw[0], m_ph[0], useDepth ? 1u : 0u, 0, 0, 0, 1.0f, 1.0f, 0.0f, 0.0f };
        cl->SetPipelineState(m_psoSmooth.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(6);
        cl->Dispatch((m_pw[0] + 7) / 8, (m_ph[0] + 7) / 8, 1);
    }
    Transition(cl, m_flowSmooth.Get(), m_smoothState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    Transition(cl, m_mvOut.Get(), m_mvState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    CreateSrv(28, m_flowSmooth.Get(),   DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(29, m_luma[cur][0].Get(), DXGI_FORMAT_R16G16_FLOAT);
    CreateSrv(30, useDepth ? depthIn : colorIn, useDepth ? srvDepthFmt : colorFmt);
    CreateUav(31, m_mvOut.Get(),        DXGI_FORMAT_R16G16_FLOAT);
    {
        OFParams p{ m_pw[0], m_ph[0], w, h, useDepth ? 1u : 0u, 0, 0, 0,
                    float(w) / float(m_pw[0]), float(h) / float(m_ph[0]), 0.0f, 0.0f };
        cl->SetPipelineState(m_psoUpsample.Get());
        cl->SetComputeRoot32BitConstants(0, 12, &p, 0);
        bindPass(7);
        cl->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    }

    if (m_tsHeap && m_tsReadback) {
        cl->EndQuery(m_tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        cl->ResolveQueryData(m_tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, m_tsReadback.Get(), 0);
        m_tsValid = true;
    }

    if (m_diagEnabled && m_diagRb) {
        Transition(cl, m_mvOut.Get(), m_mvState, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = m_mvOut.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = m_diagRb.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = 0;
        dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16G16_FLOAT;
        dst.PlacedFootprint.Footprint.Width = 1;
        dst.PlacedFootprint.Footprint.Height = 1;
        dst.PlacedFootprint.Footprint.Depth = 1;
        dst.PlacedFootprint.Footprint.RowPitch = 256;
        D3D12_BOX box{ w / 2, h / 2, 0, w / 2 + 1, h / 2 + 1, 1 };
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
        m_diagFrame++;
    }

    Transition(cl, m_mvOut.Get(), m_mvState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    m_curIdx = prv;
    m_hasPrev = true;
    return m_mvOut.Get();
}

void OpticalFlowMv::ResetResources() {
    for (int p = 0; p < 2; ++p)
        for (int i = 0; i < 3; ++i) m_luma[p][i].Reset();
    for (int i = 0; i < 3; ++i) m_flow[i].Reset();
    m_flowSmooth.Reset();
    m_mvOut.Reset();
    m_w = m_h = 0;
    m_hasPrev = false;
    m_tsValid = false;
}

void OpticalFlowMv::Shutdown() {
    ResetResources();
    m_diagRb.Reset();
    m_tsReadback.Reset();
    m_tsHeap.Reset();
    m_heap.Reset();
    m_psoUpsample.Reset(); m_psoSmooth.Reset(); m_psoMatch.Reset(); m_psoDown2.Reset(); m_psoDown0.Reset();
    m_rs.Reset();
    m_dev.Reset();
    m_ready = false;
}

} // namespace onr_sa
