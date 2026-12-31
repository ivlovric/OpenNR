// [linalg-notice 2026-12-30] UI notice separating:
//   (1) Driver has no SM 6.10 LinAlg (tier == 0)
//   (2) Driver supports SM 6.10 LinAlg (tier > 0), but the active model fell back to cs_6_2.
// Pure decision logic, no D3D/ImGui dependency, so tests/linalg_notice_test.cpp can drive it directly.
#pragma once

struct LinAlgUiStatus {
    bool known = false;          // false until the device has been queried; nothing is shown before that
    unsigned tier = 0;           // D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT::LinearAlgebraTier
    bool cs62Fallback = false;   // active runtime/model ended up on HLSL cs_6_2 (no LinAlg, forced, or PSO fallback)
};

static const char* const kLinAlgSlowModeNotice =
    "Slow mode: GPU driver has no SM 6.10 LinAlg. Update driver for ~8x faster enhancer; diffusers unavailable.";
static const char* const kLinAlgModelFallbackNotice =
    "Fallback mode: GPU driver supports SM 6.10 LinAlg, but this model fell back to cs_6_2 (see OpenNR.log).";
static const char* const kLinAlgDiffuserNotice =
    "Diffuser needs SM 6.10 LinAlg (see install guide)";

inline bool LinAlgDriverMissing(const LinAlgUiStatus& s) {
    return s.known && s.tier == 0;
}

inline bool LinAlgModelFellBack(const LinAlgUiStatus& s) {
    return s.known && s.tier > 0 && s.cs62Fallback;
}

// Slow mode: either driver lacks SM 6.10 LinAlg or active model fell back to cs_6_2.
inline bool LinAlgSlowMode(const LinAlgUiStatus& s) {
    return s.known && (s.tier == 0 || s.cs62Fallback);
}

// One line next to the Network selector, or nullptr when running SM 6.10 natively.
inline const char* LinAlgSlowModeNotice(const LinAlgUiStatus& s) {
    if (LinAlgDriverMissing(s)) return kLinAlgSlowModeNotice;
    if (LinAlgModelFellBack(s)) return kLinAlgModelFallbackNotice;
    return nullptr;
}

// Shown when a diffuser is selected and the driver itself has no SM 6.10 LinAlg.
inline const char* LinAlgDiffuserNotice(const LinAlgUiStatus& s, bool diffuserSelected) {
    return (diffuserSelected && LinAlgDriverMissing(s)) ? kLinAlgDiffuserNotice : nullptr;
}

// Status line replacement: ONLY when driver lacks SM 6.10 (tier == 0); never mask real load errors on SM 6.10 drivers.
inline const char* LinAlgStatusOverride(const LinAlgUiStatus& s, bool diffuserSelected, const char* status) {
    if (!diffuserSelected || !LinAlgDriverMissing(s) || !status) return nullptr;
    for (const char* p = status; *p; ++p) {
        const char* q = p; const char* n = "load failed";
        while (*q && *n && *q == *n) { ++q; ++n; }
        if (!*n) return kLinAlgDiffuserNotice;
    }
    return nullptr;
}
