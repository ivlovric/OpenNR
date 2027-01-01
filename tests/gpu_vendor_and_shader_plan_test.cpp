// Regression [real-gpu-vendor + portable-sm610 2026-12-30]: CPU only.
// Verifies:
// 1. Real GPU vendor resolution via D3DKMT LUID overrides DXGI spoof (e.g. OptiScaler NVIDIA spoof on Arc B580).
// 2. Fallback to DXGI vendor when D3DKMT is unavailable.
// 3. Diffuser shader plan selection depends on queried LinAlg shapes, NOT vendor alone:
//    - Intel Arc B580 (even when DXGI reports 0x10DE) with M=8 supported -> Intel fast shaders
//    - RTX 5090 (M=8 unsupported, F16 16x16x16 + I8 16x32x16/32x32x32 Wave32) -> portable SM 6.10 shaders
//    - Intel vendor WITHOUT M=8 -> ALSO selects portable SM 6.10 shaders (shape-gated, not vendor-gated)
// 4. Source wiring: logs both DXGI and physical vendor, ModelDisplayName used in UI status (no raw internal model stem m->net),
//    load cancellation wired through DiffuserEngine::Load and LinalgLoadStepLocked.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include "real_gpu_vendor.h"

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

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";

    // 1. OptiScaler spoofs DXGI as NVIDIA (0x10DE) on real Intel Arc B580 (0x8086)
    {
        uint32_t realVid = ResolveRealGpuVendor(0x10DEu, 0x8086u, true);
        Check(realVid == 0x8086u, "DXGI=NVIDIA (0x10DE) + KMT=Intel (0x8086) -> resolves to Intel 0x8086");
    }

    // 2. Fallback to DXGI when KMT unavailable or returns 0
    {
        Check(ResolveRealGpuVendor(0x10DEu, 0u, false) == 0x10DEu, "KMT unavailable falls back to DXGI vendor 0x10DE");
        Check(ResolveRealGpuVendor(0x1002u, 0u, true) == 0x1002u, "KMT vendor=0 falls back to DXGI vendor 0x1002");
    }

    // 3a. Intel Arc B580 (with OptiScaler NVIDIA spoof) + M=8 supported -> Intel fast shaders
    {
        uint32_t realVid = ResolveRealGpuVendor(0x10DEu, 0x8086u, true);
        LinAlgShapeCaps b580{};
        b580.probed = true;
        b580.f16_8x16x16 = true; b580.f16_16x16x16 = true;
        b580.i8_8x32x16 = true; b580.i8_16x32x16 = true; b580.i8_32x32x32 = true;
        auto plan = SelectDiffuserShaderPlan(realVid, b580);
        Check(plan.preferIntelFastW8 && plan.preferIntelFastAttn && plan.preferIntelFastConv,
              "B580 (DXGI spoofed NV): selects Intel fast M=8 shaders");
        Check(!plan.preferPortableF16 && !plan.preferPortableI8,
              "B580 (DXGI spoofed NV): does not downgrade to portable shaders when M=8 supported");
    }

    // 3b. Real RTX 5090 (M=8 unsupported, F16 16x16x16 + I8 16x32x16/32x32x32) -> portable SM 6.10 shaders
    {
        uint32_t realVid = ResolveRealGpuVendor(0x10DEu, 0x10DEu, true);
        LinAlgShapeCaps rtx5090{};
        rtx5090.probed = true;
        rtx5090.f16_8x16x16 = false; rtx5090.f16_16x16x16 = true;
        rtx5090.i8_8x32x16 = false; rtx5090.i8_16x32x16 = true; rtx5090.i8_32x32x32 = true;
        auto plan = SelectDiffuserShaderPlan(realVid, rtx5090);
        Check(plan.preferPortableF16 && plan.preferPortableI8,
              "RTX 5090 (no M=8, M=16/32 ok): selects portable F16 and I8 SM 6.10 shaders");
        Check(!plan.preferIntelFastW8 && !plan.preferIntelFastAttn && !plan.preferIntelFastConv,
              "RTX 5090: does not select Intel M=8 shaders");
    }

    // 3c. Shape-gated, NOT vendor-gated: Intel vendor WITHOUT M=8 must STILL select portable shaders
    {
        LinAlgShapeCaps noM8{};
        noM8.probed = true;
        noM8.f16_8x16x16 = false; noM8.f16_16x16x16 = true;
        noM8.i8_8x32x16 = false; noM8.i8_16x32x16 = true; noM8.i8_32x32x32 = true;
        auto plan = SelectDiffuserShaderPlan(0x8086u, noM8);
        Check(plan.preferPortableF16 && plan.preferPortableI8,
              "Intel vendor without M=8 still selects portable shaders (shape-gated, not vendor alone)");
        Check(!plan.preferIntelFastW8 && !plan.preferIntelFastAttn && !plan.preferIntelFastConv,
              "Intel vendor without M=8 does NOT select M=8 shaders");
    }

    // 4. Source wiring checks
    const std::string de = ReadFile(repo + "/src/diffuser_engine.h");
    const std::string li = ReadFile(repo + "/src/linalg_inproc.h");
    const std::string op = ReadFile(repo + "/src/opennr_provider.cpp");
    Check(de.find("ResolveRealGpuVendor(") != std::string::npos, "diffuser_engine.h calls ResolveRealGpuVendor");
    Check(de.find("QueryPhysicalAdapterVendorByLuid(") != std::string::npos, "diffuser_engine.h queries D3DKMT physical vendor by LUID");
    Check(de.find("QueryLinAlgShapeCaps(") != std::string::npos, "diffuser_engine.h calls QueryLinAlgShapeCaps");
    Check(de.find("SelectDiffuserShaderPlan(") != std::string::npos, "diffuser_engine.h calls SelectDiffuserShaderPlan");
    Check(de.find("isCancelled") != std::string::npos && de.find("cancelledOut") != std::string::npos,
          "diffuser_engine.h supports cooperative load cancellation");
    Check(li.find("plan_linalg_m16.txt") != std::string::npos && li.find("cso_m16") != std::string::npos,
          "linalg_inproc.h supports portable Enhancer plan_linalg_m16.txt + cso_m16");
    Check(op.find("ModelDisplayName(m->net)") != std::string::npos,
          "opennr_provider.cpp uses ModelDisplayName(m->net) in status strings (no raw internal model stem leak)");
    Check(op.find("load failed (LinAlg in-process): \" + m->net") == std::string::npos,
          "opennr_provider.cpp no longer formats raw m->net in load failed status");
    Check(op.find("\"loading \" + m->net") == std::string::npos,
          "opennr_provider.cpp no longer formats raw m->net in loading status");

    // 5. NVIDIA winner wiring (2026-12-30): real physical NVIDIA only.
    Check(de.find("bool wantNvShaders = (vendorId == 0x10DEu);") != std::string::npos,
          "NVIDIA winners gated on resolved real vendorId == 0x10DE");
    Check(de.find("ResolveRealGpuVendor(dxgiVendorId, physVendorId, physVendorValid)") != std::string::npos,
          "vendorId used for NVIDIA winners comes from ResolveRealGpuVendor");
    Check(de.find("linear_w8a8_nv_m32_64x128_db.cso") != std::string::npos,
          "NVIDIA W8A8 winner linear_w8a8_nv_m32_64x128_db.cso is wired");
    Check(de.find("flash_attn_i8_nv_bq64.cso") != std::string::npos,
          "NVIDIA INT8 attention winner flash_attn_i8_nv_bq64.cso is wired");
    Check(de.find("linTileM = 64u; linTileN = 128u;") != std::string::npos,
          "NVIDIA W8A8 winner sets tile M=64 N=128");
    Check(de.find("attnI8BQ = 64u;") != std::string::npos,
          "NVIDIA INT8 attention winner sets query block 64");
    Check(de.find("plan.preferIntelFastW8 && !wantNvShaders") != std::string::npos &&
          de.find("plan.preferIntelFastAttn && !wantNvShaders") != std::string::npos,
          "Intel fast W8A8 and attention stay off when NVIDIA winners are requested");
    Check(de.find("#ifdef OPENNR_ALLOW_FORCE_NV_SHADERS") != std::string::npos,
          "test-only NVIDIA force is compiled only under OPENNR_ALLOW_FORCE_NV_SHADERS");
    {
        const size_t nvLin = de.find("linear_w8a8_nv_m32_64x128_db.cso");
        const size_t portLin = de.find("plan.preferPortableI8 || wantNvShaders");
        Check(nvLin != std::string::npos && portLin != std::string::npos && de.find("plan.preferPortableI8 || wantNvShaders", nvLin) != std::string::npos,
              "missing NVIDIA W8A8 shader falls back to portable W8A8");
        const size_t nvAttn = de.find("flash_attn_i8_nv_bq64.cso");
        Check(nvAttn != std::string::npos && portLin != std::string::npos,
              "missing NVIDIA INT8 attention shader falls back to portable INT8 attention");
    }
    Check(de.find("repack_w.cso") != std::string::npos, "row-major repack_w.cso remains the weight layout for NVIDIA W8A8");
    Check(li.find("diffuser shaders: lin=%s attn_i8=%s conv=%s vendor=%s") != std::string::npos,
          "load log records selected diffuser shaders");

    // Spoofed NVIDIA on B580 must not request NVIDIA winners: resolved vendor is Intel.
    {
        uint32_t realVid = ResolveRealGpuVendor(0x10DEu, 0x8086u, true);
        Check(realVid != 0x10DEu, "B580 falsely reported as NVIDIA does not resolve to NVIDIA");
    }
    {
        uint32_t amd = ResolveRealGpuVendor(0x1002u, 0x1002u, true);
        Check(amd == 0x1002u, "AMD physical vendor stays AMD");
        LinAlgShapeCaps amdCaps{};
        amdCaps.probed = true;
        amdCaps.f16_8x16x16 = false; amdCaps.f16_16x16x16 = true;
        amdCaps.i8_8x32x16 = false; amdCaps.i8_16x32x16 = true; amdCaps.i8_32x32x32 = true;
        auto plan = SelectDiffuserShaderPlan(amd, amdCaps);
        Check(!plan.preferIntelFastW8 && !plan.preferIntelFastAttn,
              "AMD does not select Intel fast shaders");
    }
    printf(g_fail ? "GPU_VENDOR_AND_SHADER_PLAN FAIL (%d)\n" : "GPU_VENDOR_AND_SHADER_PLAN PASS\n", g_fail);

    // RTX 4090: I8 8x32x16 unsupported, I8 16x32x16 supported. NVIDIA focal uses 16x32x16.
    {
        LinAlgShapeCaps rtx4090{};
        rtx4090.probed = true;
        rtx4090.f16_8x16x16 = false; rtx4090.f16_16x16x16 = true;
        rtx4090.i8_8x32x16 = false; rtx4090.i8_16x32x16 = true; rtx4090.i8_32x32x32 = true;
        auto plan = SelectDiffuserShaderPlan(0x10DEu, rtx4090);
        Check(plan.preferPortableI8, "RTX 4090 capability list sets the M=8 INT8 portable gate");
        const char* focal = PreferredFocalAttnShader(0x10DEu, true, rtx4090, plan);
        Check(std::string(focal) == "flash_attn_focal_i8_nvidia.cso",
              "RTX 4090 selects flash_attn_focal_i8_nvidia.cso");
        LinAlgShapeCaps b580{};
        b580.probed = true;
        b580.f16_8x16x16 = true; b580.f16_16x16x16 = true;
        b580.i8_8x32x16 = true; b580.i8_16x32x16 = true; b580.i8_32x32x32 = true;
        auto bplan = SelectDiffuserShaderPlan(0x8086u, b580);
        const char* bfocal = PreferredFocalAttnShader(0x8086u, false, b580, bplan);
        Check(std::string(bfocal) == "flash_attn_focal_i8.cso",
              "B580 still selects Intel flash_attn_focal_i8.cso");
    }

    return g_fail ? 1 : 0;
}
