"""Regression: Diffuser fidelity checks (PatchNormRef batch-norm, taef_dec_norm, optional DepthAdapter).

CPU/static only: inspects src/diffuser_shaders/dit_io.hlsl and src/diffuser_engine.h.
Optional runtime outputs under <OPENNR_TMP>/diag_diffuser/raw_fixed are checked when present.

usage: python tests/check_diffuser_fidelity.py
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os, re, sys
import opennr_paths as OP  # portable TMP / MODELS / dxc locations

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dit = open(os.path.join(REPO, "src", "diffuser_shaders", "dit_io.hlsl"), encoding="utf-8").read()
eng = open(os.path.join(REPO, "src", "diffuser_engine.h"), encoding="utf-8").read()

ok = True
def chk(name, cond):
    global ok
    print(f"  {name}: {'PASS' if cond else 'FAIL'}")
    ok &= bool(cond)

# 1. PatchNormRef (mode 2) must apply (z - bnM) / bnS when p6 != 0 (full VAE encoder)
m2 = dit[dit.index("mode == 2u"):]
chk("dit_io mode 2 loads bn_m (p4) and bn_s (p5) gated on p6",
    "p6 != 0u" in m2 and "WA.Load(p4 + cPatch * 4u)" in m2 and "WA.Load(p5 + cPatch * 4u)" in m2 and "(z - bnM) / bnS" in m2)

# 2. NormProjUnpatch (mode 1) must support p9 != 0 (taefDecNorm) to pass normalized x0 = nz - v to TAEF2
m1 = dit[dit.index("mode == 1u"):dit.index("mode == 2u")]
chk("dit_io mode 1 supports p9 (taefDecNorm) -> x0 without * bnS + bnM",
    "float x0 = nz - v;" in m1 and "(p9 != 0u) ? x0 : (x0 * bnS + bnM)" in m1)

# 3. PackAndEmbed (mode 0) must support p7 != 0 (skipAdapter)
m0 = dit[dit.index("mode == 0u"):dit.index("mode == 1u")]
chk("dit_io mode 0 supports p7 (skipAdapter)",
    "if (p7 != 0u)" in m0 and "val = nz;" in m0)

# 4. diffuser_engine.h parses taef_dec_norm and use_depth_adapter, and wires cp[6], ce[7], co[9]
chk("diffuser_engine.h parses taef_dec_norm & use_depth_adapter",
    'tag == "taef_dec_norm"' in eng and 'tag == "use_depth_adapter"' in eng and "if (ad.empty()) useDepthAdapter = false;" in eng)
chk("diffuser_engine.h passes useFullVaeEnc && refBnNorm to PatchNormRef (cp[6])",
    'aux.at("bn_m"), aux.at("bn_s"), (useFullVaeEnc && refBnNorm) ? 1u : 0u' in eng)
chk("diffuser_engine.h passes taefDecNorm to NormProjUnpatch (co[9])",
    'aux.at("bn_m"), aux.at("bn_s"), taefDecNorm ? 1u : 0u' in eng)
chk("diffuser_engine.h gates DepthAdapter dispatch & passes runAd ? 0u : 1u (ce[7])",
    "const bool runAd = useDepthAdapter && !ad.empty();" in eng and "runAd ? 0u : 1u" in eng)

# 5. Optional runtime sanity if fixed BM outputs exist in <OPENNR_TMP>/diag_diffuser/raw_fixed
raw_r = os.path.join(OP.TMP, "diag_diffuser", "raw_fixed", "bm_base_large_realistic.f32")
raw_d = os.path.join(OP.TMP, "diag_diffuser", "raw_fixed", "bm_base_large_game_faithful.f32")
if os.path.exists(raw_r) and os.path.exists(raw_d):
    import numpy as np
    a = np.clip(np.fromfile(raw_r, np.float32), 0, 1)
    b = np.clip(np.fromfile(raw_d, np.float32), 0, 1)
    mse = float(np.mean((a - b) ** 2))
    psnr_sd = 99.0 if mse < 1e-12 else -10.0 * np.log10(mse)
    y = 0.2126 * a[0::3] + 0.7152 * a[1::3] + 0.0722 * a[2::3]
    # Note: raw is NCHW (3, 576, 1024)
    a3 = a.reshape(3, 576, 1024)
    y = (0.2126 * a3[0] + 0.7152 * a3[1] + 0.0722 * a3[2]) * 255.0
    rms = float(y.std())
    chk(f"runtime large Diffuser realistic vs Game faithful PSNR={psnr_sd:.2f} dB (<22 dB)", psnr_sd < 22.0)
    chk(f"runtime large Diffuser realistic RMS contrast={rms:.2f} (>62)", rms > 62.0)

print("DIFFUSER_FIDELITY_CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
