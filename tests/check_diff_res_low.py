"""Regression: diffuser presets 480p (mode 4, 854x480) and 360p (mode 5, 640x360).
Static part (always): preset table, padding to multiples of 16 on both axes, latent grid, UI order/mapping,
ini values 0/1/2 keep meaning and 3 stays clamped, scratch sizing uses the padded buffer width.
GPU part (--gpu DIR): outputs of tests/run_diff_res_low.ps1 in DIR: dims printed by the harness, game path
without errors, X+delta == Full RGB, no NaN / unwritten pixels, not black, sensible mean, no edge bar from padding."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os, re, sys
import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
eng = open(os.path.join(repo, "src", "diffuser_engine.h"), encoding="utf-8", errors="replace").read()
prov = open(os.path.join(repo, "src", "opennr_provider.cpp"), encoding="utf-8", errors="replace").read()
lin = open(os.path.join(repo, "src", "linalg_inproc.h"), encoding="utf-8", errors="replace").read()
sh = open(os.path.join(repo, "src", "diffuser_shaders", "io_prepost.hlsl"), encoding="utf-8-sig", errors="replace").read()
ok = True
def chk(cond, msg):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)

EXP = {  # mode: (contentW, bufferW, H, Hp, padTop, latH, latW)
    0: (1920, 1920, 1080, 1088, 4, 68, 120),
    1: (1280, 1280, 720, 720, 0, 45, 80),
    2: (960, 960, 540, 544, 2, 34, 60),
    3: (1024, 1024, 576, 576, 0, 36, 64),
    4: (854, 864, 480, 480, 0, 30, 54),
    5: (640, 640, 360, 368, 4, 23, 40),
}
got = {0: (1920, 1920, 1080, 1088, 4, 68, 120)}
for m in re.finditer(r"mode == (\d)\)\s*\{([^}]*)\}", eng):
    kv = dict((k, int(v)) for k, v in re.findall(r"\b(nCW|nW|nH|nHp|nPadTop|nLatH|nLatW)\s*=\s*(\d+)", m.group(2)))
    if "nW" not in kv: continue
    cw = kv.get("nCW", kv["nW"])
    got[int(m.group(1))] = (cw, kv["nW"], kv["nH"], kv["nHp"], kv["nPadTop"], kv["nLatH"], kv["nLatW"])
for mode, e in EXP.items():
    g = got.get(mode)
    chk(g == e, f"mode {mode} dims contentW,W,H,Hp,padTop,latH,latW = {g} (expected {e})")
    if g:
        cw, bw, H, Hp, pt, lh, lw = g
        chk(bw % 16 == 0 and Hp % 16 == 0, f"mode {mode} padded buffer {bw}x{Hp} is a multiple of 16 on both axes")
        chk(bw - cw < 16 and Hp - H < 16 and pt == (Hp - H) // 2, f"mode {mode} pad amounts width +{bw-cw}, height +{Hp-H} (top {pt}) are minimal and centred vertically")
        chk(lh == Hp // 16 and lw == bw // 16, f"mode {mode} latent {lh}x{lw} = padded/16")
chk("std::clamp(mode, 0, 5)" in eng, "SetResolution accepts modes 0..5")
chk("if (mode < 4) nCW = nW;" in eng, "existing modes 0..3 keep contentW == W (no width padding)")
chk(eng.count("srcW, srcH, padTop, contentW, 0,0,0,0") == 3 and "H, Hp, padTop, contentW, 0,0,0,0" in eng, "contentW passed to io_prepost for RGB in, depth in and output, and to hist_warp")
chk("srcW, srcH, padTop, contentW;" in sh and "ReflectX" in sh, "io_prepost reads contentW and reflect-pads the width")
chk("if (Wc == Wp) return (uint)clamp(x, 0, (int)Wc - 1);" in sh, "io_prepost keeps the old edge clamp when there is no width padding")

chk('"480p (854x480)", "360p (640x360)"' in prov, "UI lists 480p (854x480) and 360p (640x360) after 540p")
chk("kDiffuserResLowMode[] = { 0, 1, 2, 4, 5 }" in prov, "UI index -> DiffuserRes value mapping {0,1,2,4,5}")
chk('kDiffuserRes[] = { "1080p (1920x1080)", "720p (1280x720)", "540p (960x540)" }' in prov and 'kEnhancerRes, 4, nullptr)) s.enhancerRes' in prov, "enhancer resolution dropdown has Match Input (4 entries)")
chk("return (v == 4 || v == 5) ? v : std::clamp(v, 0, 2);" in prov, "ini/env DiffuserRes: 0/1/2 unchanged, 4/5 accepted, 3 and others clamped as before")
chk("(diffuserRes == 4 || diffuserRes == 5) ? diffuserRes : std::clamp(diffuserRes, 0, 2)" in lin, "engine dispatch accepts 4/5 and keeps old clamp otherwise")
print("RESLOW_STATIC", "PASS" if ok else "FAIL")

if "--gpu" in sys.argv:
    d = sys.argv[sys.argv.index("--gpu") + 1]
    def L(p, W, H): return np.fromfile(p, dtype=np.float32).reshape(3, H, W)
    log = open(os.path.join(d, "run.log"), encoding="utf-8", errors="replace").read()
    for mode in (4, 5):
        cw, bw, H, Hp, pt, lh, lw = EXP[mode]
        want = f"res {bw}x{H} contentW {cw} Hp {Hp} padTop {pt} lat {lh}x{lw} S_TOT {512 + 2*lh*lw}"
        n = log.count(want)
        chk(n >= 2, f"mode {mode} harness dims '{want}' seen {n} times")
    chk("FAIL" not in log and "failed" not in log.lower() and "removed 0x00000000" in log, "game path runs without errors / device removal")
    for mode, sW, sH in ((4, 854, 480), (5, 640, 360), (4, 1920, 1080), (5, 1920, 1080), (2, 854, 480)):
        X = L(os.path.join(d, f"in_{sW}x{sH}_X.f32"), sW, sH)
        dd = L(os.path.join(d, f"m{mode}_{sW}x{sH}_d.f32"), sW, sH)
        f = L(os.path.join(d, f"m{mode}_{sW}x{sH}_f.f32"), sW, sH)
        mx = float(np.abs(X + dd - f).max())
        nan = int(np.isnan(dd).sum() + np.isnan(f).sum() + np.isinf(f).sum())
        pois = int((dd == -7).sum() + (f == -7).sum())
        mean = float(f.mean()); xm = float(X.mean())
        col_r = float(np.abs(f[:, :, -1] - f[:, :, -3]).mean()); col_m = float(np.abs(f[:, :, 1:] - f[:, :, :-1]).mean())
        row_b = float(np.abs(f[:, -1, :] - f[:, -3, :]).mean()); row_m = float(np.abs(f[:, 1:, :] - f[:, :-1, :]).mean())
        good = mx < 2e-3 and nan == 0 and pois == 0 and f.max() > 0.05 and 0.02 < mean < 0.98 and abs(mean - xm) < 0.25 \
            and col_r < 8 * col_m + 0.01 and row_b < 8 * row_m + 0.01 and f.min() > -0.01 and f.max() < 1.01
        chk(good, f"mode {mode} src {sW}x{sH}: X+delta vs Full max {mx:.6f} | nan/inf {nan} unwritten {pois} | mean {mean:.3f} (input {xm:.3f}) range {f.min():.3f}..{f.max():.3f} | right col diff {col_r:.4f} vs {col_m:.4f} | bottom row diff {row_b:.4f} vs {row_m:.4f}")
    print("RESLOW_GPU", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
