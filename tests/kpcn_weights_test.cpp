// Regression [kpcn-ext]: CPU-only test for external Neural KPCN denoiser weights (.kpcn).
// Checks: exporter round-trip, header/size validation, exact match to the built-in weights,
// selection order, and graceful fallback on missing / malformed files. No GPU, no D3D12.
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <filesystem>
#include "kpcn_weights.h"
#include "kpcn_default_weights.h"

static int g_fail = 0;
static void Check(bool ok, const std::string& msg) { printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str()); if (!ok) g_fail++; }

static std::vector<uint8_t> ReadAll(const std::wstring& p) { std::vector<uint8_t> v; onr_kpcn::ReadWholeFile(p, v); return v; }
static void WriteAll(const std::wstring& p, const std::vector<uint8_t>& v) { std::ofstream f(p, std::ios::binary); if (!v.empty()) f.write((const char*)v.data(), (std::streamsize)v.size()); }

int wmain(int argc, wchar_t** argv) {
    if (argc < 3) { printf("usage: kpcn_weights_test <repo> <scratch dir>\n"); return 2; }
    const std::wstring repo = argv[1], scratch = argv[2];

    // 1) Built-in weights -> .kpcn -> parse round-trip, exact match
    auto img = onr_kpcn::BuildKpcn(kOpenNRKpcnV1Weights);
    Check(img.size() == 14848, "built .kpcn image is 14848 bytes");
    Check(memcmp(img.data(), "KPCN", 4) == 0 && onr_kpcn::Rd32(img.data() + 4) == 1 && onr_kpcn::Rd32(img.data() + 12) == 7408, "header magic KPCN, version 1, 7408 params");
    std::vector<uint16_t> back(7408);
    std::string why;
    Check(onr_kpcn::ParseKpcn(img.data(), img.size(), back.data(), &why), "parse built image: " + why);
    Check(memcmp(back.data(), kOpenNRKpcnV1Weights, 7408 * 2) == 0, "round-trip equals built-in weights");

    // 2) Shipped models/denoiser/opennr_kpcn_v1.kpcn equals built-in weights
    auto shipped = ReadAll(repo + L"\\models\\denoiser\\opennr_kpcn_v1.kpcn");
    Check(shipped.size() == 14848, "shipped opennr_kpcn_v1.kpcn is 14848 bytes");
    Check(shipped == img, "shipped opennr_kpcn_v1.kpcn is byte-identical to the built-in weights packed by the C++ writer");

    // 3) Header / size validation rejects bad files
    auto bad = [&](std::vector<uint8_t> v, const char* what) { std::string w; bool ok = onr_kpcn::ParseKpcn(v.data(), v.size(), nullptr, &w); Check(!ok, std::string("reject ") + what + (ok ? "" : " (" + w + ")")); };
    { auto v = img; v[0] = 'X'; bad(v, "bad magic"); }
    { auto v = img; onr_kpcn::Wr32(v.data() + 4, 2); bad(v, "version 2"); }
    { auto v = img; onr_kpcn::Wr32(v.data() + 12, 7407); bad(v, "param count 7407"); }
    { auto v = img; onr_kpcn::Wr32(v.data() + 16, 2); bad(v, "dtype 2"); }
    { auto v = img; v.pop_back(); bad(v, "truncated file"); }
    { auto v = img; v.push_back(0); bad(v, "trailing extra byte"); }
    { auto v = img; v[32] = 0x00; v[33] = 0x7e; bad(v, "NaN FP16 weight"); }
    { auto v = img; v[32] = 0x00; v[33] = 0x7c; bad(v, "Inf FP16 weight"); }
    { std::vector<uint8_t> v(img.begin() + 32, img.end()); bad(v, "raw headerless 14816-byte FP16 dump"); }
    bad({}, "empty file");

    // 4) Directory selection + fallback
    const std::wstring models = scratch + L"\\models", den = models + L"\\denoiser";
    auto reset = [&]() {
        std::error_code ec; std::filesystem::remove_all(scratch, ec);
        CreateDirectoryW(scratch.c_str(), nullptr); CreateDirectoryW(models.c_str(), nullptr); CreateDirectoryW(den.c_str(), nullptr);
    };
    reset();
    { auto s = onr_kpcn::SelectFromModelsDir(models); Check(!s.found && s.candidates == 0, "empty denoiser folder -> built-in fallback"); }
    { auto s = onr_kpcn::SelectFromModelsDir(scratch + L"\\missing"); Check(!s.found, "missing models folder -> built-in fallback"); }
    WriteAll(den + L"\\broken.kpcn", std::vector<uint8_t>(100, 7));
    { auto s = onr_kpcn::SelectFromModelsDir(models); Check(!s.found && s.rejected.size() == 1, "only malformed file -> built-in fallback, file reported"); }
    std::vector<uint16_t> alt(kOpenNRKpcnV1Weights, kOpenNRKpcnV1Weights + 7408); alt[5] ^= 0x0001;
    WriteAll(den + L"\\a_custom.kpcn", onr_kpcn::BuildKpcn(alt.data()));
    { auto s = onr_kpcn::SelectFromModelsDir(models); Check(s.found && s.weights == alt && s.rejected.size() == 1, "valid custom file selected, malformed neighbour skipped"); }
    WriteAll(den + L"\\opennr_kpcn_v1.kpcn", img);
    { auto s = onr_kpcn::SelectFromModelsDir(models); Check(s.found && s.weights.size() == 7408 && memcmp(s.weights.data(), kOpenNRKpcnV1Weights, 7408 * 2) == 0 && s.candidates == 3, "opennr_kpcn_v1.kpcn preferred over other valid files"); }
    { auto v = img; v[1] = 'Q'; WriteAll(den + L"\\opennr_kpcn_v1.kpcn", v); }
    { auto s = onr_kpcn::SelectFromModelsDir(models); Check(s.found && s.weights == alt, "malformed opennr_kpcn_v1.kpcn skipped, next valid file used"); }
    reset();

    printf(g_fail ? "KPCN_WEIGHTS FAIL (%d)\n" : "KPCN_WEIGHTS PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
