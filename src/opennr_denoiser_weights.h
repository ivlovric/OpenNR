#pragma once
// External OpenNR Denoiser weights (.onrd), format version 1.
//
// File layout (little-endian, 14848 bytes total):
//   offset  size  field
//   0       4     magic "ONRD"
//   4       4     uint32 version        = 1
//   8       4     uint32 headerBytes    = 32
//   12      4     uint32 paramCount     = 7408
//   16      4     uint32 dtype          = 1 (IEEE FP16, little-endian)
//   20      4     uint32 payloadBytes   = 14816
//   24      4     uint32 layout         = 1 (row-major [out][in] weights, then bias, per layer)
//   28      4     uint32 reserved       = 0
//   32      14816 7408 x uint16 FP16 weights, exact GPU buffer layout of the built-in weights:
//     K1A 32->32->32->32->16 : offsets    0, 1056, 2112, 3168   (3 x (32*32+32) + (16*32+16))
//     K2  32->32->32->16     : offsets 3696, 4752, 5808         (2 x (32*32+32) + (16*32+16))
//     K3  32->16->16->16     : offsets 6336, 6864, 7136         ((16*32+16) + 2 x (16*16+16))
//
// Lookup: <data dir>\models\denoiser\*.onrd, where the data dir is the plugin folder in OptiScaler mode
// and <game>\OpenNR in Standalone mode (see opennr_paths.h). Selection is automatic:
//   - opennr_denoiser_v1.onrd if present and valid, otherwise the first valid *.onrd in alphabetical order;
//   - invalid files (bad magic, version, size, parameter count, non-finite weights) are skipped;
//   - if no valid file exists the caller keeps the built-in embedded weights.
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "legacy_model_names.h"

namespace onr_denoiser {

constexpr uint32_t kParamCount = 7408;
constexpr uint32_t kPayloadBytes = kParamCount * 2;          // 14816
constexpr uint32_t kHeaderBytes = 32;
constexpr uint32_t kFileBytes = kHeaderBytes + kPayloadBytes; // 14848
constexpr uint32_t kVersion = 1;
constexpr uint32_t kDtypeFp16 = 1;
constexpr uint32_t kLayoutRowMajorWB = 1;

inline uint32_t Rd32(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
inline void Wr32(uint8_t* p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }

inline bool Fp16Finite(uint16_t h) { return ((h >> 10) & 31) != 31; }

// Validates a whole .onrd file image. On success copies the 7408 FP16 values to out (out may be null).
inline bool ParseDenoiser(const uint8_t* data, size_t size, uint16_t* out, std::string* why = nullptr) {
    auto fail = [&](const char* m) { if (why) *why = m; return false; };
    if (!data || size < kHeaderBytes) return fail("file smaller than the 32-byte header");
    if (memcmp(data, "ONRD", 4) != 0 && !OpenNRLegacyDenoiserMagic(data)) return fail("bad magic (expected ONRD)");
    if (Rd32(data + 4) != kVersion) return fail("unsupported version");
    if (Rd32(data + 8) != kHeaderBytes) return fail("unexpected header size");
    if (Rd32(data + 12) != kParamCount) return fail("parameter count != 7408");
    if (Rd32(data + 16) != kDtypeFp16) return fail("unsupported dtype (expected FP16)");
    if (Rd32(data + 20) != kPayloadBytes) return fail("payload size != 14816");
    if (Rd32(data + 24) != kLayoutRowMajorWB) return fail("unsupported weight layout");
    if (size != kFileBytes) return fail("file size != 14848 bytes");
    const uint8_t* p = data + kHeaderBytes;
    for (uint32_t i = 0; i < kParamCount; i++) {
        uint16_t h = (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8));
        if (!Fp16Finite(h)) return fail("non-finite FP16 weight");
        if (out) out[i] = h;
    }
    return true;
}

// Builds a .onrd file image from 7408 FP16 values.
inline std::vector<uint8_t> BuildDenoiser(const uint16_t* w) {
    std::vector<uint8_t> f(kFileBytes, 0);
    memcpy(f.data(), "ONRD", 4);
    Wr32(f.data() + 4, kVersion); Wr32(f.data() + 8, kHeaderBytes); Wr32(f.data() + 12, kParamCount);
    Wr32(f.data() + 16, kDtypeFp16); Wr32(f.data() + 20, kPayloadBytes); Wr32(f.data() + 24, kLayoutRowMajorWB); Wr32(f.data() + 28, 0);
    for (uint32_t i = 0; i < kParamCount; i++) { f[kHeaderBytes + 2 * i] = (uint8_t)w[i]; f[kHeaderBytes + 2 * i + 1] = (uint8_t)(w[i] >> 8); }
    return f;
}

inline bool ReadWholeFile(const std::wstring& path, std::vector<uint8_t>& out, size_t maxBytes = 1 << 20) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0 || (uint64_t)sz.QuadPart > maxBytes) { CloseHandle(h); out.clear(); return false; }
    out.resize((size_t)sz.QuadPart);
    DWORD got = 0; BOOL ok = out.empty() ? TRUE : ReadFile(h, out.data(), (DWORD)out.size(), &got, nullptr);
    CloseHandle(h);
    return ok && got == out.size();
}

struct Selection {
    bool found = false;              // a valid external file was selected
    std::wstring path;               // selected file
    std::vector<uint16_t> weights;   // 7408 values when found
    std::vector<std::string> rejected; // "<file>: <reason>" for skipped files
    int candidates = 0;
};

inline std::string Narrow(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0); WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n, nullptr, nullptr); return s;
}

// Scans <modelsDir>\denoiser\*.onrd and selects one valid file (see header comment for the order).
inline Selection SelectFromModelsDir(const std::wstring& modelsDir) {
    Selection sel;
    const std::wstring dir = modelsDir + L"\\denoiser";
    std::vector<std::wstring> names;
    const std::string legacy = OpenNRLegacyDenoiserExtension();
    const std::wstring legacyExt(legacy.begin(), legacy.end());
    for (const std::wstring& ext : { std::wstring(L".onrd"), legacyExt }) {
        WIN32_FIND_DATAW fd{};
        HANDLE hf = FindFirstFileW((dir + L"\\*" + ext).c_str(), &fd);
        if (hf != INVALID_HANDLE_VALUE) {
            do { if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) names.push_back(fd.cFileName); } while (FindNextFileW(hf, &fd));
            FindClose(hf);
        }
    }
    std::sort(names.begin(), names.end(), [](const std::wstring& a, const std::wstring& b) { return _wcsicmp(a.c_str(), b.c_str()) < 0; });
    const std::string legacyName = OpenNRLegacyDenoiserFile();
    const std::wstring legacyPreferred(legacyName.begin(), legacyName.end());
    size_t first = 0;
    for (const std::wstring& preferred : { std::wstring(L"opennr_denoiser_v1.onrd"), legacyPreferred }) {
        auto pref = std::find_if(names.begin() + first, names.end(), [&](const std::wstring& n) { return _wcsicmp(n.c_str(), preferred.c_str()) == 0; });
        if (pref != names.end()) { std::wstring n = *pref; names.erase(pref); names.insert(names.begin() + first, n); ++first; }
    }
    sel.candidates = (int)names.size();
    for (const auto& n : names) {
        std::vector<uint8_t> bytes;
        const std::wstring p = dir + L"\\" + n;
        if (!ReadWholeFile(p, bytes)) { sel.rejected.push_back(Narrow(n) + ": unreadable or too large"); continue; }
        std::vector<uint16_t> w(kParamCount); std::string why;
        if (!ParseDenoiser(bytes.data(), bytes.size(), w.data(), &why)) { sel.rejected.push_back(Narrow(n) + ": " + why); continue; }
        if (!sel.found) { sel.found = true; sel.path = p; sel.weights = std::move(w); }
    }
    return sel;
}

} // namespace onr_denoiser
