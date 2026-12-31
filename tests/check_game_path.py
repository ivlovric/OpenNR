"""Checks the outputs of tests/run_game_path.ps1: Delta plus input matches Full RGB, no NaN or unwritten pixels,
and no green or noisy bottom rows, for both Diffuser packages at several resolutions.

usage: python tests/check_game_path.py
  Reads game_path_in_* and game_path_reg_* files from OPENNR_TMP (default <repo>/tmp)."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import numpy as np, os, sys
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
def L(p, W, H): return np.fromfile(p, dtype=np.float32).reshape(3, H, W)
def psnr(a, b):
    m = float(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2)); return 10*np.log10(1/m) if m > 0 else 99
allok = True
for mdl in ("pkg_a", "pkg_b"):
    for W, H, mm in ((854, 480, 2), (1366, 768, 1), (960, 540, 2), (960, 540, 3), (1920, 1080, 0)):
        X = L(os.path.join(OP.TMP, f"game_path_in_{W}x{H}_X.f32"), W, H)
        d = L(os.path.join(OP.TMP, f"game_path_reg_{mdl}_{W}x{H}_m{mm}_d.f32"), W, H)
        f = L(os.path.join(OP.TMP, f"game_path_reg_{mdl}_{W}x{H}_m{mm}_f.f32"), W, H)
        xd = X + d
        mx = float(np.abs(xd - f).max())
        p = psnr(xd, f)
        nan = int(np.isnan(d).sum() + np.isnan(f).sum())
        pois = int((d == -7).sum() + (f == -7).sum())
        bot = f[:, H-2:, :]; top = f[:, :H//2, :]
        greenish = float(bot[1].mean() - max(bot[0].mean(), bot[2].mean()))
        lap_b = float(np.abs(np.diff(f[:, H-4:, :], axis=2)).mean()); lap_t = float(np.abs(np.diff(f[:, :H//2, :], axis=2)).mean())
        ok = mx < 2e-3 and nan == 0 and pois == 0 and greenish < 0.15 and lap_b < 6 * lap_t + 0.01 and f.min() > -0.01 and f.max() < 1.01
        allok &= ok
        print(f"{mdl} {W}x{H} mode{mm}: X+delta vs Full max {mx:.6f} PSNR {p:.2f} dB | delta range {d.min():.3f}..{d.max():.3f} | nan {nan} unwritten {pois} | bottom2 G-(max R,B) {greenish:+.3f} | lap bottom {lap_b:.4f} vs rest {lap_t:.4f} | full range {f.min():.3f}..{f.max():.3f} -> {'PASS' if ok else 'FAIL'}")

# New-vs-old XMX kernel output parity (second package at 960x540 Full RGB)
f_new = L(os.path.join(OP.TMP, "game_path_reg_pkg_b_960x540_m2_f.f32"), 960, 540)
f_leg = L(os.path.join(OP.TMP, "game_path_reg_pkg_b_960x540_m2_f_legacy.f32"), 960, 540)
par_psnr = psnr(f_new, f_leg)
par_max = float(np.abs(f_new - f_leg).max())
par_ok = par_psnr >= 45.0 and par_max < 0.15
allok &= par_ok
print(f"pkg_b 960x540 mode2 NEW vs LEGACY XMX parity: PSNR {par_psnr:.2f} dB, maxAbsDiff {par_max:.6f} -> {'PASS' if par_ok else 'FAIL'}")
print("REG_GAME_CHECK", "PASS" if allok else "FAIL")
if not allok: sys.exit(1)
