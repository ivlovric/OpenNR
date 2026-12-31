"""Regression [vox_glow_fix 2026-12-28]: verify voxel soft luminance knee clamp (1.5)
and 3x3 depth-aware probe filter (CSPostFilter) wiring, math, and HLSL compilation."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import math
import os
import subprocess
import numpy as np
import opennr_paths as OP

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clamp_emissive_hlsl(e_rgb):
    """Exact mirror of vox_probe.hlsl CSFilter soft luminance clamp (cap=1.5)."""
    ec = np.clip(np.asarray(e_rgb, dtype=np.float32), 0.0, 5.0)
    lin = np.maximum(np.exp(ec) - 1.0, 0.0)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    t = np.minimum(lum / 1.5, 20.0)
    scale = np.where(lum > 1e-6, (1.5 * np.tanh(t)) / np.maximum(lum, 1e-6), 1.0)
    lin2 = lin * scale[..., None]
    return np.log(1.0 + lin2)


def depth_aware_probe_filter_hlsl(v_hwc, zp_hw):
    """Exact mirror of vox_probe.hlsl CSPostFilter 3x3 depth-aware gather on 1/8 grid."""
    h, w, c = v_hwc.shape
    out = np.zeros_like(v_hwc, dtype=np.float32)
    for y in range(h):
        for x in range(w):
            zp = float(zp_hw[y, x])
            tau = 0.04 + 0.05 * abs(zp)
            acc = np.zeros(c, dtype=np.float32)
            sw = 0.0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    spat = 1.0 if (dy == 0 and dx == 0) else (0.5 if (dy == 0 or dx == 0) else 0.25)
                    yy = max(0, min(h - 1, y + dy))
                    xx = max(0, min(w - 1, x + dx))
                    zd = float(zp_hw[yy, xx])
                    r = (zd - zp) / tau
                    wd = math.exp(-(r * r))
                    ww = spat * wd
                    acc += v_hwc[yy, xx] * ww
                    sw += ww
            out[y, x] = acc / max(sw, 1e-4)
    return out


def check_source_wiring():
    hlsl = open(os.path.join(REPO, "src", "vox_probe.hlsl"), encoding="utf-8").read()
    host = open(os.path.join(REPO, "src", "vox_probe_host.h"), encoding="utf-8").read()
    cmake = open(os.path.join(REPO, "CMakeLists.txt"), encoding="utf-8").read()

    assert "void CSPostFilter" in hlsl, "CSPostFilter missing in vox_probe.hlsl"
    assert "1.5 * tanh" in hlsl, "soft luminance clamp 1.5*tanh missing in vox_probe.hlsl"
    assert "0.04 + 0.05 * abs(zp)" in hlsl, "depth tau formula missing in vox_probe.hlsl"
    assert "P_POSTFILTER" in host and "g_VP_PostFilter" in host, "P_POSTFILTER wiring missing in vox_probe_host.h"
    assert "FiltLast = 2" in host and "run(P_POSTFILTER" in host, "PostFilter dispatch missing in vox_probe_host.h"
    assert "PostFilter" in cmake, "PostFilter missing from VOX_ENTRIES in CMakeLists.txt"
    print("  [PASS] source wiring (vox_probe.hlsl, vox_probe_host.h, CMakeLists.txt)")


def check_clamp_math():
    # 1. Peak emissive (CP f154 max E=3.24, extreme E=5.0, out-of-range E=100.0)
    for e_val in (3.24, 5.0, 100.0):
        res = clamp_emissive_hlsl([e_val, e_val * 0.5, e_val * 0.25])
        assert np.all(np.isfinite(res)), f"non-finite output for e={e_val}"
        lin2 = np.expm1(res)
        lum2 = 0.2126 * lin2[0] + 0.7152 * lin2[1] + 0.0722 * lin2[2]
        assert lum2 <= 1.5 + 1e-4, f"lum2={lum2} exceeded cap 1.5 for e={e_val}"
        # Hue preserved
        orig_lin = np.expm1(np.clip([e_val, e_val * 0.5, e_val * 0.25], 0.0, 5.0))
        assert abs((lin2[0] / lin2[1]) - (orig_lin[0] / orig_lin[1])) < 1e-4, "hue ratio drifted"

    # 2. Low/normal bounce preserved (>98% at lin=0.2)
    e_low = math.log1p(0.2)
    res_low = clamp_emissive_hlsl([e_low, e_low, e_low])
    lin_low = np.expm1(res_low[0])
    assert lin_low > 0.2 * 0.98, f"normal bounce over-attenuated: {lin_low}"

    # 3. Zero / negative / AO untouched
    for e_z in ([0.0, 0.0, 0.0], [-1.0, -0.5, 0.0]):
        res_z = clamp_emissive_hlsl(e_z)
        assert np.allclose(res_z, 0.0, atol=1e-7), f"zero/neg not zeroed: {res_z}"
    print("  [PASS] soft luminance knee clamp math (cap=1.5, hue, normal preservation, zero/AO)")


def check_depth_filter_math():
    h, w, c = 5, 5, 9
    # 1. Step edge: left half foreground z=0.05 (dark), right half background z=0.85 (bright E=0.9)
    v = np.zeros((h, w, c), dtype=np.float32)
    zp = np.full((h, w), 0.05, dtype=np.float32)
    v[:, 3:, :3] = 0.9
    zp[:, 3:] = 0.85
    out = depth_aware_probe_filter_hlsl(v, zp)
    bleed_fg = float(out[2, 2, :3].max())
    assert bleed_fg < 1e-6, f"foreground bled across depth edge: {bleed_fg}"
    keep_bg = float(out[2, 3, :3].min())
    assert keep_bg > 0.899, f"background lost energy across depth edge: {keep_bg}"

    # 2. Flat surface: impulse smoothed by 3x3 [0.25, 0.5, 0.25] kernel (sum=4.0 -> center=1/4=0.25)
    v2 = np.zeros((h, w, c), dtype=np.float32)
    v2[2, 2, :] = 1.0
    zp2 = np.full((h, w), 0.2, dtype=np.float32)
    out2 = depth_aware_probe_filter_hlsl(v2, zp2)
    assert abs(float(out2[2, 2, 0]) - 0.25) < 1e-5, f"flat center weight wrong: {out2[2,2,0]}"
    assert abs(float(out2[2, 1, 0]) - 0.125) < 1e-5, f"flat axial weight wrong: {out2[2,1,0]}"
    assert abs(float(out2[1, 1, 0]) - 0.0625) < 1e-5, f"flat diag weight wrong: {out2[1,1,0]}"
    print("  [PASS] 3x3 depth-aware probe filter math (no edge bleed, exact flat kernel)")


def check_dxc_compile():
    hlsl = os.path.join(REPO, "src", "vox_probe.hlsl")
    for entry in ("CSFilter", "CSPostFilter"):
        out_cso = os.path.join(OP.tmp_dir("vox_glow_fix"), f"test_vp_{entry}.cso")
        r = subprocess.run(
            [OP.find_dxc(), "-nologo", "-T", "cs_6_0", "-O3", "-E", entry, "-Fo", out_cso, hlsl],
            capture_output=True, text=True
        )
        assert r.returncode == 0, f"dxc failed on {entry}: {r.stdout}\n{r.stderr}"
    print("  [PASS] dxc cs_6_0 compilation (CSFilter, CSPostFilter)")


if __name__ == "__main__":
    print("Running check_vox_glow_fix...")
    check_source_wiring()
    check_clamp_math()
    check_depth_filter_math()
    check_dxc_compile()
    print("VOX_GLOW_FIX PASS")
