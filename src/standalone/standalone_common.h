#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"

using Microsoft::WRL::ComPtr;

namespace onr_sa {

struct DepthCandidateInfo {
    uint32_t index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t draws = 0;
    uint32_t clears = 0;
    bool fromPreClearSnapshot = false;
    bool selected = false;
};

struct StandaloneStatus {
    const char* apiName = "Unknown";
    uint32_t width = 0;
    uint32_t height = 0;
    DXGI_FORMAT backbufferFormat = DXGI_FORMAT_UNKNOWN;
    bool openNrLoaded = false;
    bool openNrDispatched = false;
    bool agilityLoaded = false;
    bool bridgeSharedFence = false;
    uint64_t frameCount = 0;
    float fps = 0.0f;
    std::vector<DepthCandidateInfo> depthCandidates;
    int selectedDepthIndex = -1;
};

struct StandaloneConfig {
    uint32_t shortcutKey = VK_END; // 0x23 (End)
    bool allowNonViewportDepth = false;
    bool invertDepth = false;
    bool copyDepthBeforeClear = true;
    int manualDepthIndex = -1; // -1 = Auto
    std::string agilitySdkDir; // optional override
    std::string openNrDllPath; // optional override
};

void Log(const char* fmt, ...);
std::wstring GetModuleDir();
std::string WideToUtf8(const std::wstring& w);
std::wstring Utf8ToWide(const std::string& s);

// Helper: creates a DX12 device on the given adapter, trying Agility SDK 621 first
// (<game>\OpenNR\D3D12\D3D12Core.dll, then AgilitySdkDir from <game>\OpenNR\OpenNR.ini) so SM 6.10 .linalg works natively.
HRESULT CreateAgilityD3D12Device(IDXGIAdapter* adapter, D3D_FEATURE_LEVEL fl, ID3D12Device** outDevice, bool* outAgilityUsed);

// Helper: returns a non-SRGB UAV-compatible format for OpenNR compute shaders
DXGI_FORMAT MakeUavCompatibleColorFormat(DXGI_FORMAT fmt);
// Helper: returns typeless format suitable for sharing depth between DX11 and DX12
DXGI_FORMAT MakeTypelessDepthFormat(DXGI_FORMAT fmt);
// Helper: converts DXGI_FORMAT to FFX API surface format
uint32_t DxgiToFfxFormat(DXGI_FORMAT fmt);
bool IsHdrFormat(DXGI_FORMAT fmt);
bool IsSrgbFormat(DXGI_FORMAT fmt);

// Hook lifecycle entrypoints called from dxgi_proxy.cpp
void InitDX12StandaloneHooks();
void InitDX11BridgeHooks();
void OnSwapChainCreated(IUnknown* pDeviceOrQueue, IDXGISwapChain* pSwapChain, HWND hwnd);
void OnSwapChainPresent(IDXGISwapChain* pSwapChain);
void OnSwapChainResizeBuffersBefore(IDXGISwapChain* pSwapChain);
void OnSwapChainResizeBuffersAfter(IDXGISwapChain* pSwapChain);
void ShutdownStandalone();

} // namespace onr_sa
