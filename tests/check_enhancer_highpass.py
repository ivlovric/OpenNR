"""Regression [enhancer_highpass 2026-12-28]: verify Enhancer v1 high-pass raster detail restore
(CSVrgHpH + CSVrgHpV, sigma=1.5 11-tap separable Gaussian) wiring, math parity with OpenCV
highpass_restore(y, x, sigma=1.5), edge sharpness preservation, clamping, and DXC compilation."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os
import subprocess
import numpy as np
import opennr_paths as OP

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIGMA = 1.5
RADIUS = 5
_k = np.exp(-0.5 * (np.arange(RADIUS + 1) / SIGMA) ** 2)
_k = _k / (_k[0] + 2.0 * _k[1:].sum())
HP_W = np.concatenate([_k[::-1][:-1], _k]).astype(np.float32)   # offsets -5..+5
HP_SHADER = [0.26601172, 0.21300554, 0.10936069, 0.03600077, 0.00759876, 0.00102838]


def highpass_restore_hlsl(y_hwc, x_hwc):
    """Exact mirror of vox_rgb_gate.hlsl CSVrgHpH + CSVrgHpV (border clamp, sigma=1.5 11-tap)."""
    y = np.asarray(y_hwc, dtype=np.float32)
    x = np.asarray(x_hwc, dtype=np.float32)
    d = y - x
    H, W, C = d.shape
    # Horizontal pass
    tmp = np.zeros_like(d, dtype=np.float32)
    for k, w in enumerate(HP_W):
        off = k - RADIUS
        xs = np.clip(np.arange(W) + off, 0, W - 1)
        tmp += w * d[:, xs, :]
    # Vertical pass
    d_blur = np.zeros_like(d, dtype=np.float32)
    for k, w in enumerate(HP_W):
        off = k - RADIUS
        ys = np.clip(np.arange(H) + off, 0, H - 1)
        d_blur += w * tmp[ys, :, :]
    y_hp = np.clip(x + d_blur, 0.0, 1.0)
    return y_hp, y_hp - x


def check_source_wiring():
    hlsl = open(os.path.join(REPO, "src", "vox_rgb_gate.hlsl"), encoding="utf-8").read()
    li = open(os.path.join(REPO, "src", "linalg_inproc.h"), encoding="utf-8").read()
    cm = open(os.path.join(REPO, "CMakeLists.txt"), encoding="utf-8").read()

    assert "void CSVrgHpH" in hlsl and "void CSVrgHpV" in hlsl, "CSVrgHpH/V missing in vox_rgb_gate.hlsl"
    import re
    got = [float(m[1]) for m in re.findall(r"static const float HP_W(\d) = ([0-9.]+);", hlsl)]
    assert len(got) == 6, f"expected 6 sigma=1.5 weights HP_W0..HP_W5, got {got}"
    for i, (g, e) in enumerate(zip(got, HP_SHADER)):
        assert abs(g - e) < 1e-8, f"HP_W{i} {g} != {e}"
    for i, (g, e) in enumerate(zip(got, _k)):
        assert abs(g - float(e)) < 1e-7, f"HP_W{i} {g} != normalized Gaussian {float(e)}"
    for tap in ("xm5", "xp5", "xm4", "xp4"):
        assert tap in hlsl, f"11-tap horizontal offset {tap} missing"
    for tap in ("ym5", "yp5", "ym4", "yp4"):
        assert tap in hlsl, f"11-tap vertical offset {tap} missing"
    assert "clamp(ix - 5, 0, wm1)" in hlsl and "clamp(ix + 5, 0, wm1)" in hlsl, "horizontal border clamp missing"
    assert "clamp(iy - 5, 0, hm1)" in hlsl and "clamp(iy + 5, 0, hm1)" in hlsl, "vertical border clamp missing"
    assert "float yHp = saturate(rgb + dBlur);" in hlsl and "gIO[outOff4 + c * hw + idx] = yHp - rgb;" in hlsl, "yHp output formula changed"
    assert abs(float(HP_W.sum()) - 1.0) < 1e-6, f"HP_W sum != 1: {HP_W.sum()}"
    assert 'vrg_hph.h' in li and 'vrg_hpv.h' in li, "vrg_hph/v.h includes missing in linalg_inproc.h"
    assert "vrgPsoHpH" in li and "vrgPsoHpV" in li, "vrgPsoHpH/V missing in linalg_inproc.h"
    assert "N->W * (UINT64)N->H * 3ull * 4ull" in li, "vrgFeat buffer sizing missing in linalg_inproc.h"
    assert "CSVrgHpH" in cm and "CSVrgHpV" in cm, "CSVrgHpH/V DXC commands missing in CMakeLists.txt"
    print("  [PASS] source wiring (vox_rgb_gate.hlsl, linalg_inproc.h, CMakeLists.txt)")


def check_math():
    rng = np.random.default_rng(42)
    H, W = 64, 80

    # 1. Flat / low-frequency GI delta is preserved 100% untouched
    x = rng.uniform(0.1, 0.7, size=(H, W, 3)).astype(np.float32)
    gi_const = np.array([0.12, 0.08, -0.05], dtype=np.float32)
    y_flat = np.clip(x + gi_const, 0.0, 1.0)
    # Interior pixels away from clipping preserve exact GI delta
    y_hp, d_hp = highpass_restore_hlsl(y_flat, x)
    err_flat = np.max(np.abs(y_hp - y_flat))
    assert err_flat < 1e-5, f"flat GI delta drifted: {err_flat}"

    # 2. High-frequency raster texture edges are restored when y was softened by temporal blend
    x_tex = np.full((H, W, 3), 0.35, dtype=np.float32)
    x_tex[:, ::2, :] = 0.65  # 1-px vertical high-frequency stripes
    # Simulated softened enhancer output: blurred x_tex + smooth GI bounce (+0.1)
    y_soft = np.full((H, W, 3), 0.50 + 0.10, dtype=np.float32)
    y_hp2, _ = highpass_restore_hlsl(y_soft, x_tex)
    # Interior columns should recover full 0.30 stripe contrast + 0.10 GI
    c_even = float(y_hp2[H // 2, 20, 0])
    c_odd = float(y_hp2[H // 2, 21, 0])
    expected_contrast = 0.30 * (1.0 - float(np.sum(HP_W * np.array([(-1) ** (k - RADIUS) for k in range(2 * RADIUS + 1)], dtype=np.float32))))
    assert (c_even - c_odd) > 0.29 and abs((c_even - c_odd) - expected_contrast) < 1e-5, f"stripe contrast mismatch: {c_even - c_odd} vs {expected_contrast}"
    assert abs(0.5 * (c_even + c_odd) - 0.60) < 1e-3, f"mean GI drifted: {0.5 * (c_even + c_odd)}"

    # 3. Valid range clamping [0, 1] even with extreme input/delta
    x_ext = rng.uniform(0.0, 1.0, size=(H, W, 3)).astype(np.float32)
    y_ext = np.clip(x_ext + rng.uniform(-0.8, 0.8, size=(H, W, 3)).astype(np.float32), 0.0, 1.0)
    y_hp3, d_hp3 = highpass_restore_hlsl(y_ext, x_ext)
    assert np.all(np.isfinite(y_hp3)) and np.all(np.isfinite(d_hp3)), "non-finite output"
    assert float(y_hp3.min()) >= -1e-6 and float(y_hp3.max()) <= 1.0 + 1e-6, "output out of [0,1]"
    assert np.max(np.abs((x_ext + d_hp3) - y_hp3)) < 1e-5, "d_hp != y_hp - x"

    # 4. Parity with OpenCV highpass_restore(y, x, sigma=1.5) on interior pixels
    try:
        import cv2
        yb = cv2.GaussianBlur(y_ext, (0, 0), 1.5)
        xb = cv2.GaussianBlur(x_ext, (0, 0), 1.5)
        y_cv = np.clip(y_ext + ((x_ext - xb) - (y_ext - yb)), 0.0, 1.0).astype(np.float32)
        interior_diff = float(np.max(np.abs(y_hp3[6:-6, 6:-6] - y_cv[6:-6, 6:-6])))
        assert interior_diff < 5e-4, f"OpenCV parity drift: {interior_diff}"
        print(f"  [PASS] math & OpenCV parity (max interior diff={interior_diff:.2e})")
    except ImportError:
        print("  [PASS] math (cv2 not installed; skipped cv2 parity)")


def check_dxc_compile():
    dxc = OP.find_dxc()
    hlsl = os.path.join(REPO, "src", "vox_rgb_gate.hlsl")
    for entry in ("CSVrgHpH", "CSVrgHpV"):
        r = subprocess.run(
            [dxc, "-nologo", "-T", "cs_6_2", "-enable-16bit-types", "-O3", "-E", entry, "-Fo", os.path.join(OP.tmp_dir("enhancer_highpass"), f"test_{entry}.cso"), hlsl],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"DXC failed for {entry}:\n{r.stdout}\n{r.stderr}"
    print("  [PASS] DXC cs_6_2 compile (CSVrgHpH, CSVrgHpV)")


if __name__ == "__main__":
    print("[check_enhancer_highpass]")
    check_source_wiring()
    check_math()
    check_dxc_compile()
    print("ALL PASS")



