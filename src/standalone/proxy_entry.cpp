#include "standalone_common.h"
HMODULE dllModule = nullptr;
#include "plugin_host.h"
#include "detours.h"

#include <cwctype>
#include <algorithm>

#include "proxy_table.inc"
#include <dbghelp.h>
namespace onr_sa {
static LONG CALLBACK OnrVeh(PEXCEPTION_POINTERS ep) {
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code != EXCEPTION_ACCESS_VIOLATION && code != 0xC0000409 && code != EXCEPTION_ILLEGAL_INSTRUCTION && code != EXCEPTION_STACK_OVERFLOW) return EXCEPTION_CONTINUE_SEARCH;
    void* addr = ep->ExceptionRecord->ExceptionAddress; HMODULE m = nullptr; wchar_t mn[MAX_PATH] = L"?";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)addr, &m)) GetModuleFileNameW(m, mn, MAX_PATH);
    Log("EXCEPTION 0x%08lX at %p (%s+0x%llX) info0=%p info1=%p", code, addr, WideToUtf8(mn).c_str(), (unsigned long long)((char*)addr - (char*)m),
        ep->ExceptionRecord->NumberParameters > 0 ? (void*)ep->ExceptionRecord->ExceptionInformation[0] : nullptr,
        ep->ExceptionRecord->NumberParameters > 1 ? (void*)ep->ExceptionRecord->ExceptionInformation[1] : nullptr);
    return EXCEPTION_CONTINUE_SEARCH;
}
}


namespace onr_sa {

// Internal dispatchers from dx12_standalone.cpp and dx11_bridge.cpp
void DX12_OnSwapChainCreated(ID3D12CommandQueue* q, IDXGISwapChain* sc, HWND hwnd);
bool DX12_Handles(IDXGISwapChain* sc);
void DX12_OnPresent(IDXGISwapChain* sc);
void DX12_OnResizeBefore(IDXGISwapChain* sc);
void DX12_OnResizeAfter(IDXGISwapChain* sc);
void DX12_Shutdown();

void DX11_OnSwapChainCreated(ID3D11Device* d, IDXGISwapChain* sc, HWND hwnd);
bool DX11_Handles(IDXGISwapChain* sc);
void DX11_OnPresent(IDXGISwapChain* sc);
void DX11_OnResizeBefore(IDXGISwapChain* sc);
void DX11_OnResizeAfter(IDXGISwapChain* sc);
void DX11_Shutdown();

enum class ProxyMode { None = 0, Dxgi = 1, Version = 2, Winmm = 3 };
static ProxyMode g_proxyMode = ProxyMode::None;
static HMODULE g_realSysDll = nullptr;
static std::atomic<bool> g_hooksInstalled{ false };
static std::mutex g_hookMx;
// Resolves the real System32 DLL + forward table. Safe to call before our DllMain ran
// (another DLL's DllMain may call a forwarded export first: that was the Prey null-jump crash).
static std::once_flag g_resolveOnce;
static int DetectProxyGroup(std::wstring& fnameOut) {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)&DetectProxyGroup, &self);
    wchar_t path[MAX_PATH] = {}; GetModuleFileNameW(self, path, MAX_PATH);
    std::wstring full(path); auto sl = full.find_last_of(L"\\/");
    std::wstring f = (sl == std::wstring::npos) ? full : full.substr(sl + 1);
    std::transform(f.begin(), f.end(), f.begin(), [](wchar_t c) { return (wchar_t)towlower(c); });
    fnameOut = f;
    return f == L"dxgi.dll" ? 1 : f == L"version.dll" ? 2 : f == L"winmm.dll" ? 3 : 0;
}
void OnrResolveProxyEarlyImpl() {
    std::call_once(g_resolveOnce, [] {
        std::wstring f; int g = DetectProxyGroup(f);
        if (!g) return;
        wchar_t sysDir[MAX_PATH] = {}; GetSystemDirectoryW(sysDir, MAX_PATH);
        std::wstring p = std::wstring(sysDir) + L"\\" + f;
        g_realSysDll = LoadLibraryW(p.c_str());
        ResolveProxyTable(g_realSysDll, g);
        Log("Proxy table resolved for %s -> %p (err=%lu)", WideToUtf8(f).c_str(), (void*)g_realSysDll, GetLastError());
    });
}

// SwapChain & Factory hook originals
typedef HRESULT(STDMETHODCALLTYPE* PFN_CreateSwapChain)(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);
typedef HRESULT(STDMETHODCALLTYPE* PFN_CreateSwapChainForHwnd)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
typedef HRESULT(STDMETHODCALLTYPE* PFN_Present)(IDXGISwapChain*, UINT, UINT);
typedef HRESULT(STDMETHODCALLTYPE* PFN_Present1)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
typedef HRESULT(STDMETHODCALLTYPE* PFN_ResizeBuffers)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);
typedef HRESULT(STDMETHODCALLTYPE* PFN_ResizeBuffers1)(IDXGISwapChain3*, UINT, UINT, UINT, DXGI_FORMAT, UINT, const UINT*, IUnknown* const*);

static PFN_CreateSwapChain        o_CreateSwapChain = nullptr;
static PFN_CreateSwapChainForHwnd o_CreateSwapChainForHwnd = nullptr;
static PFN_Present                o_Present = nullptr;
static PFN_Present1               o_Present1 = nullptr;
static PFN_ResizeBuffers          o_ResizeBuffers = nullptr;
static PFN_ResizeBuffers1         o_ResizeBuffers1 = nullptr;

static void HookSwapChainVtable(IDXGISwapChain* sc);

void OnSwapChainCreated(IUnknown* pDeviceOrQueue, IDXGISwapChain* pSwapChain, HWND hwnd) {
    if (!pDeviceOrQueue || !pSwapChain) return;
    HookSwapChainVtable(pSwapChain);

    ComPtr<ID3D12CommandQueue> q12;
    if (SUCCEEDED(pDeviceOrQueue->QueryInterface(IID_PPV_ARGS(&q12))) && q12) {
        DX12_OnSwapChainCreated(q12.Get(), pSwapChain, hwnd);
        return;
    }
    ComPtr<ID3D11Device> d11;
    if (SUCCEEDED(pDeviceOrQueue->QueryInterface(IID_PPV_ARGS(&d11))) && d11) {
        DX11_OnSwapChainCreated(d11.Get(), pSwapChain, hwnd);
        return;
    }
}

void OnSwapChainPresent(IDXGISwapChain* sc) {
    if (DX12_Handles(sc)) DX12_OnPresent(sc);
    else if (DX11_Handles(sc)) DX11_OnPresent(sc);
}

void OnSwapChainResizeBuffersBefore(IDXGISwapChain* sc) {
    if (DX12_Handles(sc)) DX12_OnResizeBefore(sc);
    else if (DX11_Handles(sc)) DX11_OnResizeBefore(sc);
}

void OnSwapChainResizeBuffersAfter(IDXGISwapChain* sc) {
    if (DX12_Handles(sc)) DX12_OnResizeAfter(sc);
    else if (DX11_Handles(sc)) DX11_OnResizeAfter(sc);
}

static HRESULT STDMETHODCALLTYPE hk_Present(IDXGISwapChain* sc, UINT sync, UINT flags) {
    if (!(flags & DXGI_PRESENT_TEST)) OnSwapChainPresent(sc);
    return o_Present(sc, sync, flags);
}

static HRESULT STDMETHODCALLTYPE hk_Present1(IDXGISwapChain1* sc, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p) {
    if (!(flags & DXGI_PRESENT_TEST)) OnSwapChainPresent(sc);
    return o_Present1(sc, sync, flags, p);
}

static HRESULT STDMETHODCALLTYPE hk_ResizeBuffers(IDXGISwapChain* sc, UINT n, UINT w, UINT h, DXGI_FORMAT fmt, UINT flags) {
    OnSwapChainResizeBuffersBefore(sc);
    HRESULT hr = o_ResizeBuffers(sc, n, w, h, fmt, flags);
    if (SUCCEEDED(hr)) OnSwapChainResizeBuffersAfter(sc);
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_ResizeBuffers1(IDXGISwapChain3* sc, UINT n, UINT w, UINT h, DXGI_FORMAT fmt, UINT flags, const UINT* mask, IUnknown* const* queues) {
    OnSwapChainResizeBuffersBefore(sc);
    HRESULT hr = o_ResizeBuffers1(sc, n, w, h, fmt, flags, mask, queues);
    if (SUCCEEDED(hr)) OnSwapChainResizeBuffersAfter(sc);
    return hr;
}

static void HookSwapChainVtable(IDXGISwapChain* sc) {
    Log("HookSwapChainVtable sc=%p", (void*)sc);
    std::lock_guard<std::mutex> lk(g_hookMx);
    if (!sc || o_Present) return;
    void** vt = *(void***)sc;
    o_Present = (PFN_Present)vt[8];
    o_ResizeBuffers = (PFN_ResizeBuffers)vt[13];

    ComPtr<IDXGISwapChain1> sc1;
    if (SUCCEEDED(sc->QueryInterface(IID_PPV_ARGS(&sc1))) && sc1) {
        void** vt1 = *(void***)sc1.Get();
        o_Present1 = (PFN_Present1)vt1[22];
    }
    ComPtr<IDXGISwapChain3> sc3;
    if (SUCCEEDED(sc->QueryInterface(IID_PPV_ARGS(&sc3))) && sc3) {
        void** vt3 = *(void***)sc3.Get();
        o_ResizeBuffers1 = (PFN_ResizeBuffers1)vt3[39];
    }

    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());
    DetourAttach(&(PVOID&)o_Present, hk_Present);
    DetourAttach(&(PVOID&)o_ResizeBuffers, hk_ResizeBuffers);
    if (o_Present1) DetourAttach(&(PVOID&)o_Present1, hk_Present1);
    if (o_ResizeBuffers1) DetourAttach(&(PVOID&)o_ResizeBuffers1, hk_ResizeBuffers1);
    LONG r = DetourTransactionCommit();
    Log("SwapChain vtable hooks installed (Present/Present1/ResizeBuffers): err=%ld", r);
}

static HRESULT STDMETHODCALLTYPE hk_CreateSwapChain(IDXGIFactory* fac, IUnknown* dev, DXGI_SWAP_CHAIN_DESC* desc, IDXGISwapChain** outSc) {
    HRESULT hr = o_CreateSwapChain(fac, dev, desc, outSc);
    if (SUCCEEDED(hr) && outSc && *outSc) {
        OnSwapChainCreated(dev, *outSc, desc ? desc->OutputWindow : nullptr);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hk_CreateSwapChainForHwnd(IDXGIFactory2* fac, IUnknown* dev, HWND hwnd,
                                                           const DXGI_SWAP_CHAIN_DESC1* desc,
                                                           const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fsDesc,
                                                           IDXGIOutput* out, IDXGISwapChain1** outSc) {
    HRESULT hr = o_CreateSwapChainForHwnd(fac, dev, hwnd, desc, fsDesc, out, outSc);
    if (SUCCEEDED(hr) && outSc && *outSc) {
        OnSwapChainCreated(dev, *outSc, hwnd);
    }
    return hr;
}

static void HookFactoryVtable(IUnknown* factoryUnk) {
    if (!factoryUnk) return;
    std::lock_guard<std::mutex> lk(g_hookMx);
    if (o_CreateSwapChain) return;

    ComPtr<IDXGIFactory> f0;
    if (SUCCEEDED(factoryUnk->QueryInterface(IID_PPV_ARGS(&f0))) && f0) {
        void** vt = *(void***)f0.Get();
        o_CreateSwapChain = (PFN_CreateSwapChain)vt[10];
    }
    ComPtr<IDXGIFactory2> f2;
    if (SUCCEEDED(factoryUnk->QueryInterface(IID_PPV_ARGS(&f2))) && f2) {
        void** vt2 = *(void***)f2.Get();
        o_CreateSwapChainForHwnd = (PFN_CreateSwapChainForHwnd)vt2[15];
    }

    if (o_CreateSwapChain || o_CreateSwapChainForHwnd) {
        DetourTransactionBegin();
        DetourUpdateThread(GetCurrentThread());
        if (o_CreateSwapChain) DetourAttach(&(PVOID&)o_CreateSwapChain, hk_CreateSwapChain);
        if (o_CreateSwapChainForHwnd) DetourAttach(&(PVOID&)o_CreateSwapChainForHwnd, hk_CreateSwapChainForHwnd);
        LONG r = DetourTransactionCommit();
        Log("DXGIFactory vtable hooks installed: err=%ld", r);
    }
}

// When loaded as version.dll or winmm.dll, hook real dxgi.dll's CreateDXGIFactory* via Detours on a background init thread
typedef HRESULT(WINAPI* PFN_CreateDXGIFactory)(REFIID, void**);
typedef HRESULT(WINAPI* PFN_CreateDXGIFactory1)(REFIID, void**);
typedef HRESULT(WINAPI* PFN_CreateDXGIFactory2)(UINT, REFIID, void**);
static PFN_CreateDXGIFactory  o_SysCreateDXGIFactory  = nullptr;
static PFN_CreateDXGIFactory1 o_SysCreateDXGIFactory1 = nullptr;
static PFN_CreateDXGIFactory2 o_SysCreateDXGIFactory2 = nullptr;

static HRESULT WINAPI hk_SysCreateDXGIFactory(REFIID riid, void** pp) {
    HRESULT hr = o_SysCreateDXGIFactory(riid, pp);
    if (SUCCEEDED(hr) && pp && *pp) HookFactoryVtable((IUnknown*)*pp);
    return hr;
}
static HRESULT WINAPI hk_SysCreateDXGIFactory1(REFIID riid, void** pp) {
    HRESULT hr = o_SysCreateDXGIFactory1(riid, pp);
    if (SUCCEEDED(hr) && pp && *pp) HookFactoryVtable((IUnknown*)*pp);
    return hr;
}
static HRESULT WINAPI hk_SysCreateDXGIFactory2(UINT flags, REFIID riid, void** pp) {
    HRESULT hr = o_SysCreateDXGIFactory2(flags, riid, pp);
    if (SUCCEEDED(hr) && pp && *pp) HookFactoryVtable((IUnknown*)*pp);
    return hr;
}

static DWORD WINAPI DeferredDxgiHookThread(LPVOID) {
    HMODULE hDxgi = nullptr;
    for (int i = 0; i < 100 && !hDxgi; ++i) {
        hDxgi = GetModuleHandleW(L"dxgi.dll");
        if (!hDxgi) Sleep(50);
    }
    if (!hDxgi) hDxgi = LoadLibraryW(L"dxgi.dll");
    if (!hDxgi) return 0;

    o_SysCreateDXGIFactory  = (PFN_CreateDXGIFactory)GetProcAddress(hDxgi, "CreateDXGIFactory");
    o_SysCreateDXGIFactory1 = (PFN_CreateDXGIFactory1)GetProcAddress(hDxgi, "CreateDXGIFactory1");
    o_SysCreateDXGIFactory2 = (PFN_CreateDXGIFactory2)GetProcAddress(hDxgi, "CreateDXGIFactory2");

    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());
    if (o_SysCreateDXGIFactory)  DetourAttach(&(PVOID&)o_SysCreateDXGIFactory, hk_SysCreateDXGIFactory);
    if (o_SysCreateDXGIFactory1) DetourAttach(&(PVOID&)o_SysCreateDXGIFactory1, hk_SysCreateDXGIFactory1);
    if (o_SysCreateDXGIFactory2) DetourAttach(&(PVOID&)o_SysCreateDXGIFactory2, hk_SysCreateDXGIFactory2);
    LONG r = DetourTransactionCommit();
    Log("Deferred DXGI hooks installed (mode=%d): err=%ld", (int)g_proxyMode, r);
    return 0;
}

void ShutdownStandalone() {
    if (g_proxyMode == ProxyMode::None) return;
    DX12_Shutdown();
    DX11_Shutdown();
    PluginHost::Get().Shutdown();
}

void OnDllMain(HMODULE hMod, DWORD reason, LPVOID lpvReserved) {
    if (reason == DLL_PROCESS_ATTACH) { dllModule = hMod;
        wchar_t path[MAX_PATH] = {};
        GetModuleFileNameW(hMod, path, MAX_PATH);
        std::wstring full(path);
        auto slash = full.find_last_of(L"\\/");
        std::wstring fname = (slash == std::wstring::npos) ? full : full.substr(slash + 1);
        std::transform(fname.begin(), fname.end(), fname.begin(), [](wchar_t c) { return (wchar_t)towlower(c); });

        if (fname == L"dxgi.dll")         g_proxyMode = ProxyMode::Dxgi;
        else if (fname == L"version.dll") g_proxyMode = ProxyMode::Version;
        else if (fname == L"winmm.dll")   g_proxyMode = ProxyMode::Winmm;
        else                              g_proxyMode = ProxyMode::None;

        Log("DllMain ATTACH: file=%s pid=%lu", WideToUtf8(fname).c_str(), GetCurrentProcessId());
        if (g_proxyMode == ProxyMode::None) {
            // Normal OpenNR.dll plugin mode inside OptiScaler: do NOTHING here!
            return;
        }

        wchar_t sysDir[MAX_PATH] = {};
        GetSystemDirectoryW(sysDir, MAX_PATH);
        std::wstring sysDllPath = std::wstring(sysDir) + L"\\" + fname;
        AddVectoredExceptionHandler(1, OnrVeh);
        OnrResolveProxyEarlyImpl();
        Log("System DLL load %s -> %p (err=%lu)", WideToUtf8(sysDllPath).c_str(), (void*)g_realSysDll, GetLastError());


        Log("OpenNR Unified Standalone Mode ACTIVE as '%s' (real system DLL=%p)",
            WideToUtf8(fname).c_str(), (void*)g_realSysDll);

        // If loaded as version.dll or winmm.dll, install deferred hooks on System32\dxgi.dll
        if (g_proxyMode == ProxyMode::Version || g_proxyMode == ProxyMode::Winmm) {
            HANDLE th = CreateThread(nullptr, 0, DeferredDxgiHookThread, nullptr, 0, nullptr);
            if (th) CloseHandle(th);
        }
    } else if (reason == DLL_PROCESS_DETACH && lpvReserved == nullptr) {
        ShutdownStandalone();
    }
}

} // namespace onr_sa

// Exported DXGI Factory entrypoints when acting as dxgi.dll proxy
extern "C" {

HRESULT WINAPI Proxy_CreateDXGIFactory(REFIID riid, void** ppFactory) {
    onr_sa::Log("CreateDXGIFactory called");
    if (!g_pfn_CreateDXGIFactory) onr_sa::OnrResolveProxyEarlyImpl();
    auto fn = (onr_sa::PFN_CreateDXGIFactory)g_pfn_CreateDXGIFactory;
    if (!fn) return E_FAIL;
    HRESULT hr = fn(riid, ppFactory);
    if (SUCCEEDED(hr) && ppFactory && *ppFactory) onr_sa::HookFactoryVtable((IUnknown*)*ppFactory);
    return hr;
}

HRESULT WINAPI Proxy_CreateDXGIFactory1(REFIID riid, void** ppFactory) {
    onr_sa::Log("CreateDXGIFactory1 called");
    if (!g_pfn_CreateDXGIFactory1) onr_sa::OnrResolveProxyEarlyImpl();
    auto fn = (onr_sa::PFN_CreateDXGIFactory1)g_pfn_CreateDXGIFactory1;
    if (!fn) return E_FAIL;
    HRESULT hr = fn(riid, ppFactory);
    if (SUCCEEDED(hr) && ppFactory && *ppFactory) onr_sa::HookFactoryVtable((IUnknown*)*ppFactory);
    return hr;
}

HRESULT WINAPI Proxy_CreateDXGIFactory2(UINT Flags, REFIID riid, void** ppFactory) {
    onr_sa::Log("CreateDXGIFactory2 called");
    if (!g_pfn_CreateDXGIFactory2) onr_sa::OnrResolveProxyEarlyImpl();
    auto fn = (onr_sa::PFN_CreateDXGIFactory2)g_pfn_CreateDXGIFactory2;
    if (!fn) return E_FAIL;
    HRESULT hr = fn(Flags, riid, ppFactory);
    if (SUCCEEDED(hr) && ppFactory && *ppFactory) onr_sa::HookFactoryVtable((IUnknown*)*ppFactory);
    return hr;
}

} // extern "C"

extern "C" void OnrResolveProxyEarly() { onr_sa::OnrResolveProxyEarlyImpl(); }
