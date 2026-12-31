#pragma once
#include "standalone_common.h"
#include "optiscaler_plugin.h"

namespace onr_sa {

class PluginHost {
public:
    static PluginHost& Get();

    bool Initialize();
    void Shutdown();

    StandaloneConfig& Config() { return m_cfg; }
    const StandaloneConfig& Config() const { return m_cfg; }

    // WndProc hook management
    void AttachWindow(HWND hwnd);
    void DetachWindow();
    bool IsMenuOpen() const { return m_menuOpen.load(); }
    void SetMenuOpen(bool open) { m_menuOpen.store(open); }

    // ImGui frame rendering (called inside ImGui::NewFrame .. ImGui::Render)
    void DrawOverlay(const StandaloneStatus& status);

    // Settings persistence (OpenNR_Standalone.ini)
    void LoadIni();
    bool SaveIni();

    // OpenNR.dll FFX provider wrappers
    bool IsOpenNRLoaded() const { return m_openNrMod != nullptr && m_ffxCreate && m_ffxDispatch && m_ffxDestroy; }
    bool ConsumeReinitRequest() { return m_reinitRequested.exchange(false); }

    ffxReturnCode_t CreateFfxContext(ffxContext* ctx, ID3D12Device* dev, uint32_t w, uint32_t h,
                                     bool hdr, bool nonLinear, bool invertDepth);
    ffxReturnCode_t DispatchFfx(ffxContext* ctx, ID3D12GraphicsCommandList* cl,
                                ID3D12Resource* colorIn, DXGI_FORMAT colorFmt,
                                ID3D12Resource* depthIn, DXGI_FORMAT depthFmt,
                                ID3D12Resource* colorOut, DXGI_FORMAT outFmt,
                                uint32_t w, uint32_t h, float frameTimeMs, bool reset,
                                ID3D12Resource* mvIn = nullptr);
    void DestroyFfxContext(ffxContext* ctx);

    // OptiPluginApi callbacks (friend access via static thunks)
    struct TabEntry {
        std::string name;
        std::string description;
        OptiDrawTabFn draw = nullptr;
        void* userData = nullptr;
    };

    bool RegisterTab(const char* name, const char* desc, OptiDrawTabFn draw, void* ud);
    bool GetSettingBool(const char* key, bool def);
    int32_t GetSettingInt(const char* key, int32_t def);
    float GetSettingFloat(const char* key, float def);
    bool GetSettingString(const char* key, char* buf, size_t bufSize, const char* def);
    void SetSettingBool(const char* key, bool v);
    void SetSettingInt(const char* key, int32_t v);
    void SetSettingFloat(const char* key, float v);
    void SetSettingString(const char* key, const char* v);
    void ResetSetting(const char* key);
    void RequestReinit() { m_reinitRequested.store(true); }

    bool m_inDrawCallback = false;
    bool m_cardOpen = false;
    bool m_disabledBlock = false;

private:
    PluginHost() = default;
    static LRESULT CALLBACK HookedWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    std::mutex m_mx;
    bool m_initialized = false;
    StandaloneConfig m_cfg;
    std::wstring m_iniPath;
    std::vector<std::pair<std::string, std::string>> m_pluginSettings; // [Plugin.OpenNR] key/val
    std::vector<TabEntry> m_tabs;

    HMODULE m_openNrMod = nullptr;
    PFN_OptiPluginInit m_pfnPluginInit = nullptr;
    PfnFfxCreateContext m_ffxCreate = nullptr;
    PfnFfxDispatch m_ffxDispatch = nullptr;
    PfnFfxDestroyContext m_ffxDestroy = nullptr;

    HWND m_hwnd = nullptr;
    WNDPROC m_origWndProc = nullptr;
    std::atomic<bool> m_menuOpen{ false };
    std::atomic<bool> m_reinitRequested{ false };
};

} // namespace onr_sa
