// [real-vendor + linalg-shapes 2026-12-30]
// 1) Reads the real physical GPU vendor ID from the D3D12 adapter LUID via D3DKMT
//    (immune to OptiScaler DXGI GetDesc1 spoofing), falling back to DXGI GetDesc1.
// 2) Queries D3D12 SM 6.10 Linear Algebra supported wave matrix shapes at runtime
//    so shader selection depends on actual driver-supported shapes, not vendor alone.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct LinAlgShapeCaps {
    bool probed = false;
    bool f16_8x16x16  = false;
    bool f16_16x16x16 = false;
    bool i8_8x32x16   = false;
    bool i8_16x32x16  = false;
    bool i8_32x32x32  = false;
};

struct DiffuserShaderPlan {
    bool preferIntelFastW8   = false;
    bool preferIntelFastConv = false;
    bool preferIntelFastAttn = false;
    bool preferPortableF16   = false;
    bool preferPortableI8    = false;
};

inline const char* VendorNameFromId(uint32_t vid) {
    if (vid == 0x10DEu) return "NVIDIA";
    if (vid == 0x1002u) return "AMD";
    if (vid == 0x8086u) return "Intel";
    return "Other";
}

// Pure decision function (unit-tested without D3D12/D3DKMT):
// Prefers physical D3DKMT vendor when valid; falls back to DXGI vendor.
inline uint32_t ResolveRealGpuVendor(uint32_t dxgiVendor, uint32_t kmtVendor, bool kmtOk) {
    if (kmtOk && kmtVendor != 0u) return kmtVendor;
    return dxgiVendor;
}

// Pure shader-selection policy: depends on queried LinAlg shapes first, vendor second.
// Focal attention vendor choice.
// NVIDIA flash_attn_focal_i8_nvidia uses I8 16x32x16 Wave32, so it must not depend on I8 8x32x16.
// Intel flash_attn_focal_i8 uses I8 8x32x16 and stays behind the existing M=8 gate.
inline bool NvidiaFocalShapeOk(const LinAlgShapeCaps& caps) {
    return !caps.probed || caps.i8_16x32x16;
}
inline const char* PreferredFocalAttnShader(uint32_t vendorId, bool wantNvShaders, const LinAlgShapeCaps& caps, const DiffuserShaderPlan& plan) {
    if (wantNvShaders) return NvidiaFocalShapeOk(caps) ? "flash_attn_focal_i8_nvidia.cso" : "flash_attn_focal_i8_portable.cso";
    if (vendorId == 0x8086u && !plan.preferPortableI8) return "flash_attn_focal_i8.cso";
    return "flash_attn_focal_i8_portable.cso";
}

inline DiffuserShaderPlan SelectDiffuserShaderPlan(uint32_t realVendor, const LinAlgShapeCaps& caps, bool allowLegacyIntel = true) {
    DiffuserShaderPlan p{};
    const bool m8F16Ok = !caps.probed || caps.f16_8x16x16;
    const bool m8I8Ok  = !caps.probed || caps.i8_8x32x16;
    p.preferPortableF16 = caps.probed && !caps.f16_8x16x16 && caps.f16_16x16x16;
    p.preferPortableI8  = caps.probed && !caps.i8_8x32x16  && (caps.i8_32x32x32 || caps.i8_16x32x16);
    if (realVendor == 0x8086u && allowLegacyIntel) {
        p.preferIntelFastW8   = m8I8Ok;
        p.preferIntelFastAttn = m8I8Ok;
        p.preferIntelFastConv = m8F16Ok;
    }
    return p;
}

#ifdef _WIN32
#include <windows.h>

// Query real physical GPU VendorId for a D3D12 LUID using gdi32.dll D3DKMT thunks.
inline bool QueryPhysicalAdapterVendorByLuid(LUID luid, uint32_t& outVendor) {
    outVendor = 0;
    HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
    if (!gdi) gdi = LoadLibraryW(L"gdi32.dll");
    if (!gdi) return false;

    using D3DKMT_HANDLE = UINT;
    struct OPEN_FROM_LUID { LUID AdapterLuid; D3DKMT_HANDLE hAdapter; };
    struct CLOSE_ADAPTER  { D3DKMT_HANDLE hAdapter; };
    struct QUERY_INFO     { D3DKMT_HANDLE hAdapter; UINT Type; void* pPrivateDriverData; UINT PrivateDriverDataSize; };
    struct DEVICE_IDS     { UINT VendorID; UINT DeviceID; UINT SubVendorID; UINT SubSystemID; UINT RevisionID; UINT BusType; };
    struct PHYS_IDS       { UINT PhysicalAdapterIndex; DEVICE_IDS DeviceIds; };

    using FnOpen  = LONG (WINAPI*)(OPEN_FROM_LUID*);
    using FnClose = LONG (WINAPI*)(const CLOSE_ADAPTER*);
    using FnQuery = LONG (WINAPI*)(const QUERY_INFO*);

    auto pOpen  = reinterpret_cast<FnOpen>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid"));
    auto pClose = reinterpret_cast<FnClose>(GetProcAddress(gdi, "D3DKMTCloseAdapter"));
    auto pQuery = reinterpret_cast<FnQuery>(GetProcAddress(gdi, "D3DKMTQueryAdapterInfo"));
    if (!pOpen || !pClose || !pQuery) return false;

    OPEN_FROM_LUID oa{};
    oa.AdapterLuid = luid;
    if (pOpen(&oa) != 0 || oa.hAdapter == 0) return false;

    PHYS_IDS pids{};
    pids.PhysicalAdapterIndex = 0;
    QUERY_INFO qi{};
    qi.hAdapter = oa.hAdapter;
    qi.Type = 31u; // KMTQAITYPE_PHYSICALADAPTERDEVICEIDS
    qi.pPrivateDriverData = &pids;
    qi.PrivateDriverDataSize = sizeof(pids);
    const LONG st = pQuery(&qi);

    CLOSE_ADAPTER ca{ oa.hAdapter };
    pClose(&ca);

    if (st == 0 && pids.DeviceIds.VendorID != 0u) {
        outVendor = pids.DeviceIds.VendorID;
        return true;
    }
    return false;
}
#endif

#if defined(__d3d12_h__)
// Self-contained Agility SDK 1.621 LinearAlgebra ABI structs (works with Windows SDK 26100 d3d12.h)
namespace opennr_la_abi {
static constexpr D3D12_FEATURE kFeatMatOpSupport = (D3D12_FEATURE)78; // D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT
static constexpr D3D12_FEATURE kFeatOpEnum       = (D3D12_FEATURE)80; // D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION
static constexpr UINT kOpWaveMatMul = 1u;                             // D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY
static constexpr UINT kDtSInt32  = 4u;
static constexpr UINT kDtUInt32  = 5u;
static constexpr UINT kDtFloat16 = 7u;
static constexpr UINT kDtFloat32 = 8u;
static constexpr UINT kDtSInt8   = 18u;
static constexpr UINT kDtUInt8   = 19u;
static constexpr UINT kFlagSupported = 1u;

struct MatrixShape { UINT M; UINT N; UINT K; };
struct WaveMatMulInputs { UINT WaveSize; UINT A; UINT B; UINT Acc; };
struct WaveMatMulSupport { WaveMatMulInputs Inputs; MatrixShape Shape; UINT SupportFlags; };
struct FeatMatOpSupport {
    UINT OperationType;
    union {
        WaveMatMulSupport WaveMatrixMultiply;
        UINT Pad[12]; // >= sizeof largest union member in Agility SDK 1.621
    };
};
struct WaveMatMulEnumEntry {
    UINT MinWaveSize;
    UINT MaxWaveSize;
    UINT A;
    UINT B;
    UINT Acc;
    UINT SupportFlags;
    MatrixShape Shape;
};
struct FeatOpEnum {
    UINT OperationType;
    UINT NumEntries;
    WaveMatMulEnumEntry* WaveMatrixMultiply;
};

inline const char* DtShort(UINT dt) {
    switch (dt) {
        case kDtFloat16: return "F16";
        case kDtFloat32: return "F32";
        case kDtSInt8:   return "I8";
        case kDtUInt8:   return "U8";
        case kDtSInt32:  return "I32";
        case kDtUInt32:  return "U32";
        default: return "?";
    }
}
} // namespace opennr_la_abi

inline LinAlgShapeCaps QueryLinAlgShapeCaps(ID3D12Device* dev, std::string& logOut) {
    using namespace opennr_la_abi;
    LinAlgShapeCaps caps{};
    if (!dev) return caps;

    auto append = [&](const std::string& s) {
        if (!logOut.empty()) logOut += "; ";
        logOut += s;
    };

    // 1) Enumerate native wave matrix shapes (D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION = 80)
    FeatOpEnum en{};
    en.OperationType = kOpWaveMatMul;
    HRESULT he = dev->CheckFeatureSupport(kFeatOpEnum, &en, sizeof(en));
    if (SUCCEEDED(he) && en.NumEntries > 0) {
        std::vector<WaveMatMulEnumEntry> entries(en.NumEntries);
        en.WaveMatrixMultiply = entries.data();
        if (SUCCEEDED(dev->CheckFeatureSupport(kFeatOpEnum, &en, sizeof(en)))) {
            caps.probed = true;
            std::string s = "LinAlg native shapes (" + std::to_string(en.NumEntries) + "): ";
            for (UINT i = 0; i < en.NumEntries; ++i) {
                const auto& e = entries[i];
                if (i < 16) {
                    char buf[96];
                    snprintf(buf, sizeof(buf), "%s%s*%s->%s %ux%ux%u w%u..%u",
                        i ? ", " : "", DtShort(e.A), DtShort(e.B), DtShort(e.Acc),
                        e.Shape.M, e.Shape.N, e.Shape.K, e.MinWaveSize, e.MaxWaveSize);
                    s += buf;
                }
                if (!(e.SupportFlags & kFlagSupported)) continue;
                if (e.A == kDtFloat16 && e.B == kDtFloat16 && (e.Acc == kDtFloat16 || e.Acc == kDtFloat32)) {
                    if (e.Shape.M == 8  && e.Shape.N == 16 && e.Shape.K == 16) caps.f16_8x16x16 = true;
                    if (e.Shape.M == 16 && e.Shape.N == 16 && e.Shape.K == 16) caps.f16_16x16x16 = true;
                }
                if (e.A == kDtSInt8 && e.B == kDtSInt8 && e.Acc == kDtSInt32) {
                    if (e.Shape.M == 8  && e.Shape.N == 32 && e.Shape.K == 16) caps.i8_8x32x16 = true;
                    if (e.Shape.M == 16 && e.Shape.N == 32 && e.Shape.K == 16) caps.i8_16x32x16 = true;
                    if (e.Shape.M == 32 && e.Shape.N == 32 && e.Shape.K == 32) caps.i8_32x32x32 = true;
                }
            }
            if (en.NumEntries > 16) s += ", ...";
            append(s);
        }
    }

    // 2) Direct per-shape probes as backup (D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT = 78)
    auto probe = [&](UINT a, UINT b, UINT acc, UINT M, UINT N, UINT K, bool& outFlag) {
        if (outFlag) return;
        for (UINT ws : { 16u, 32u }) {
            FeatMatOpSupport q{};
            q.OperationType = kOpWaveMatMul;
            q.WaveMatrixMultiply.Inputs = { ws, a, b, acc };
            q.WaveMatrixMultiply.Shape = { M, N, K };
            if (SUCCEEDED(dev->CheckFeatureSupport(kFeatMatOpSupport, &q, sizeof(q)))) {
                caps.probed = true;
                if (q.WaveMatrixMultiply.SupportFlags & kFlagSupported) { outFlag = true; return; }
            }
        }
    };
    probe(kDtFloat16, kDtFloat16, kDtFloat16, 8,  16, 16, caps.f16_8x16x16);
    probe(kDtFloat16, kDtFloat16, kDtFloat16, 16, 16, 16, caps.f16_16x16x16);
    probe(kDtSInt8,   kDtSInt8,   kDtSInt32,  8,  32, 16, caps.i8_8x32x16);
    probe(kDtSInt8,   kDtSInt8,   kDtSInt32,  16, 32, 16, caps.i8_16x32x16);
    probe(kDtSInt8,   kDtSInt8,   kDtSInt32,  32, 32, 32, caps.i8_32x32x32);

    char sum[160];
    snprintf(sum, sizeof(sum), "caps(probed=%d f16_8=%d f16_16=%d i8_8=%d i8_16=%d i8_32=%d)",
        (int)caps.probed, (int)caps.f16_8x16x16, (int)caps.f16_16x16x16,
        (int)caps.i8_8x32x16, (int)caps.i8_16x32x16, (int)caps.i8_32x32x32);
    append(sum);
    return caps;
}
#endif
