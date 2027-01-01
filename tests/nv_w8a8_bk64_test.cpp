// Regression [nvidia-w8a8-bk64 2026-12-30]: CPU only.
// NVIDIA W8A8 selection order on a real physical NVIDIA adapter (vendor 0x10DE):
//   linear_w8a8_nv_m32_128x128_bk64_sb.cso (tile 128x128, BK=64)
//   -> linear_w8a8_nv_m32_64x128_db.cso (tile M=64, N=128)
//   -> linear_w8a8_portable.cso
//   -> cso_cs62/linear_64x64.cso
// Also checks the shader's tile / K-step / groupshared assumptions and the shipped model shapes
// (N multiple of 128, K multiple of 64) when model packages are available.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

static int g_fail = 0;
static void Check(bool ok, const std::string& msg) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str());
    if (!ok) g_fail++;
}
static std::string ReadFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream s; s << f.rdbuf();
    return s.str();
}
static size_t Count(const std::string& s, const std::string& sub) {
    size_t n = 0, p = 0;
    while ((p = s.find(sub, p)) != std::string::npos) { n++; p += sub.size(); }
    return n;
}

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";
    const std::string models = argc > 2 ? argv[2] : "";
    const std::string de = ReadFile(repo + "/src/diffuser_engine.h");
    const std::string li = ReadFile(repo + "/src/linalg_inproc.h");
    const std::string sh = ReadFile(repo + "/src/diffuser_shaders/linear_w8a8_nv_m32_128x128_bk64_sb.hlsl");
    Check(!de.empty(), "diffuser_engine.h readable");
    Check(!sh.empty(), "linear_w8a8_nv_m32_128x128_bk64_sb.hlsl present in src/diffuser_shaders");

    Check(de.find("bool wantNvShaders = (vendorId == 0x10DEu);") != std::string::npos,
          "NVIDIA shaders gated on resolved real vendorId == 0x10DE");
    Check(de.find("UINT vendorId = ResolveRealGpuVendor(dxgiVendorId, physVendorId, physVendorValid);") != std::string::npos,
          "vendorId comes from ResolveRealGpuVendor (physical adapter, not spoofed DXGI)");

    const std::string kNew = "wantNvShaders && nvBk64Shapes && mkPso(\"cso\\\\\", \"linear_w8a8_nv_m32_128x128_bk64_sb.cso\", pLin8)";
    const std::string kOld = "wantNvShaders && nvDbShapes && mkPso(\"cso\\\\\", \"linear_w8a8_nv_m32_64x128_db.cso\", pLin8)";
    const size_t pNew = de.find(kNew);
    const size_t pOld = de.find(kOld);
    Check(pNew != std::string::npos, "new NVIDIA W8A8 shader linear_w8a8_nv_m32_128x128_bk64_sb.cso is wired behind wantNvShaders");
    Check(pOld != std::string::npos, "fallback linear_w8a8_nv_m32_64x128_db.cso is still wired behind wantNvShaders");
    Check(pNew != std::string::npos && pOld != std::string::npos && pNew < pOld,
          "new shader is tried before linear_w8a8_nv_m32_64x128_db");
    Check(Count(de, "linear_w8a8_nv_m32_128x128_bk64_sb.cso") == 2,
          "new shader name appears once as the load and once as the selected name");

    if (pNew != std::string::npos && pOld != std::string::npos && pNew < pOld) {
        const std::string between = de.substr(pNew, pOld - pNew);
        Check(between.find("linTileM = 128u; linTileN = 128u;") != std::string::npos,
              "new 128x128 shader dispatches with tile M=128 N=128");
        Check(between.find("linTileM = 64u") == std::string::npos,
              "new 128x128 shader does not inherit the 64-row tile");
        const size_t pPort = de.find("plan.preferPortableI8 || wantNvShaders", pOld);
        Check(pPort != std::string::npos, "portable W8A8 fallback follows the NVIDIA fallback");
        if (pPort != std::string::npos) {
            const std::string mid = de.substr(pOld, pPort - pOld);
            Check(mid.find("linTileM = 64u; linTileN = 128u;") != std::string::npos,
                  "fallback m32 64x128 sets tile M=64 N=128");
            Check(de.find("linear_w8a8_portable.cso", pPort) != std::string::npos,
                  "portable fallback loads linear_w8a8_portable.cso");
        }
    }
    const size_t pCs62 = de.find("if (!useW8A8 && !baseLinIsSm610)");
    Check(pCs62 != std::string::npos && pOld != std::string::npos && pCs62 > pOld &&
          de.find("linear_64x64.cso", pCs62) != std::string::npos,
          "cs_6_2 linear_64x64 remains the last fallback when every SM 6.10 linear fails");

    Check(de.find("plan.preferIntelFastW8 && !wantNvShaders") != std::string::npos,
          "Intel fast W8A8 stays off only when NVIDIA shaders are requested");
    Check(de.find("linear_w8a8_v3_64x16_colmaj_directb.cso") != std::string::npos,
          "Intel B580 default W8A8 shader is unchanged");
    Check(de.find("wantNvShaders && mkPso(\"cso\\\\\", \"flash_attn_i8_nv_bq64.cso\", pAttnI8)") != std::string::npos,
          "NVIDIA INT8 attention stays flash_attn_i8_nv_bq64.cso");
    Check(de.find("conv2d_sm610_portable.cso") != std::string::npos, "portable conv shader still present");
    Check(de.find("repack_w.cso") != std::string::npos, "row-major repack_w.cso is the weight layout for the new shader");
    Check(de.find("useColMajW8 = false") != std::string::npos, "NVIDIA W8A8 uses the row-major layout (useColMajW8 = false)");
    Check(de.find("cl->Dispatch((L.N + tileNw - 1u) / tileNw, (M + tileMw - 1u) / tileMw, 1);") != std::string::npos,
          "RunLinear dispatch is ceil(N/tileN) x ceil(M/tileM)");
    Check(li.find("diffuser shaders: lin=%s attn_i8=%s conv=%s vendor=%s") != std::string::npos,
          "load log records selected diffuser shaders");

    Check(sh.find("[numthreads(256, 1, 1)]") != std::string::npos, "shader uses 256 threads");
    Check(sh.find("[WaveSize(32)]") != std::string::npos, "shader uses wave 32");
    Check(sh.find("uint gridN = (N + 127u) >> 7;") != std::string::npos && sh.find("uint gridM = (M + 127u) >> 7;") != std::string::npos,
          "shader maps groups as 128x128 tiles");
    Check(sh.find("for (uint k0 = 0u; k0 < K; k0 += 64u)") != std::string::npos, "shader K step is 64");
    Check(sh.find("wOff + (tileN * K) * 128u") != std::string::npos, "shader reads row-major repacked weights [N/128][K][128]");
    Check(sh.find("if (gm >= M) continue;") != std::string::npos, "shader guards M tail rows");
    Check(sh.find("groupshared int   gsShared[4096];") != std::string::npos, "shader aliases tiles in 16 KB groupshared");
    {
        const size_t bytes = 4096u * 4u + 3u * 128u * 4u;
        Check(bytes <= 32768u && Count(sh, "groupshared") == 4, "shader groupshared total 17920 bytes is within the 32 KB limit");
    }

    if (!models.empty() && std::filesystem::exists(models)) {
        int plans = 0, lins = 0, bad = 0;
        for (auto& d : std::filesystem::directory_iterator(models)) {
            const auto plan = d.path() / "plan_diffuser.txt";
            if (!std::filesystem::exists(plan)) continue;
            plans++;
            std::ifstream f(plan);
            std::string line;
            while (std::getline(f, line)) {
                if (line.rfind("lin ", 0) != 0) continue;
                std::istringstream ss(line);
                std::string tag, name; long long buf = 0, wOff = 0, sOff = 0, N = 0, K = 0;
                if (!(ss >> tag >> name >> buf >> wOff >> sOff >> N >> K)) continue;
                lins++;
                if (N % 128 != 0 || K % 64 != 0) { bad++; printf("  shape %s %s N=%lld K=%lld\n", d.path().filename().string().c_str(), name.c_str(), N, K); }
            }
        }
        printf("plans=%d linears=%d unaligned=%d\n", plans, lins, bad);
        if (plans == 0) {
            printf("SKIP shipped diffuser shape check (no plan_diffuser.txt in models dir)\n");
        } else {
            Check(lins > 0 && bad == 0, "every shipped linear has N multiple of 128 and K multiple of 64");
        }
    } else {
        printf("SKIP shipped model shape check (no models dir given)\n");
    }

    printf(g_fail ? "NV_W8A8_BK64 FAIL (%d)\n" : "NV_W8A8_BK64 PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
