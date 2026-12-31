r"""Regression [taef-skip]: TAEF2 encoder + plan-declared gated encoder->decoder skips.
Static: engine wiring, shader build entry, display name, plan validation.
GPU (when OPENNR_SKIP_PKG is set): each skip matches a NumPy reference on the SM 6.10 and cs_6_2 paths,
skip storage stays inside B3 on every preset, and the live game path (Delta + Full RGB) passes.
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os, sys, subprocess
import numpy as np
import opennr_paths as OP

REPO = OP.REPO
ok = True
def chk(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    ok &= bool(cond)

def rd(*p):
    return open(os.path.join(REPO, *p), encoding="utf-8", errors="replace").read()

eng = rd("src", "diffuser_engine.h")
chk("plan tag taef_skip parsed", 'tag == "taef_skip"' in eng)
for e in (1, 5, 9):
    chk(f"encoder tap {e} saved", f"SaveTaefSkip(c, {e}u," in eng)
for d in (7, 12, 17):
    chk(f"decoder injection after {d}", f"ApplyTaefSkip(c, {d}u," in eng)
chk("taef_skip.cso built for cso and cso_cs62", "taef_skip" in rd("scripts", "build", "build_diffuser_shaders.bat"))
chk("taef_skip.hlsl present", os.path.isfile(os.path.join(REPO, "src", "diffuser_shaders", "taef_skip.hlsl")))
chk("full VAE encoder path kept", "RecordFullVaeEncoder(c);" in eng)

pkg = os.environ.get("OPENNR_SKIP_PKG")
if pkg:
    plan = open(os.path.join(pkg, "plan_diffuser.txt"), encoding="utf-8").read().splitlines()
    skips = [l.split()[1:] for l in plan if l.startswith("taef_skip ")]
    taef = {l.split()[1]: (int(l.split()[2]), int(l.split()[3])) for l in plan if l.startswith("taef ")}
    chk("plan uses taef2 encoder", "enc_type taef2" in plan and "encoder.0.weight" in taef and "encoder.14.weight" in taef)
    chk("plan declares skips", len(skips) > 0)
    chk("no full VAE tensors in skip package", not any(l.startswith("vae ") for l in plan))
    for d in ("cso", "cso_cs62"):
        chk(f"{d}/taef_skip.cso present", os.path.isfile(os.path.join(pkg, d, "taef_skip.cso")))

    exe = os.environ.get("OPENNR_HIST_EXE") or os.path.join(OP.TMP, "hist_test", "diffuser_hist_test.exe")
    work = OP.tmp_dir("taef_skip")
    aux = np.memmap(os.path.join(pkg, "weights_aux.bin"), dtype=np.uint8, mode="r")
    def T(n):
        o, b = taef[n]
        return np.frombuffer(aux[o:o + b].tobytes(), dtype=np.float32)

    def run(args, env=None):
        e = dict(os.environ); e.update(env or {})
        p = subprocess.run([exe, *args], capture_output=True, text=True, cwd=os.path.dirname(exe), env=e)
        print(p.stdout.strip(), flush=True)
        chk("exe " + args[0] + (" cs62" if env else ""), p.returncode == 0)
        return p.returncode == 0

    presets = {0: (1920, 1088), 1: (1280, 720), 2: (960, 544), 3: (1024, 576), 4: (864, 480), 5: (640, 368)}
    divs = {1: 1, 5: 2, 9: 4}
    rng = np.random.default_rng(7)
    for mode, cs62 in ((5, False), (4, False), (2, False), (5, True)):
        W, Hp = presets[mode]
        ind = OP.tmp_dir("taef_skip", "in"); outd = OP.tmp_dir("taef_skip", "out")
        refs = {}
        for nm, ei, di, ch in skips:
            C = int(ch); dv = divs[int(ei)]; h, w = Hp // dv, W // dv
            dec = rng.standard_normal((C, h * w)).astype(np.float16)
            enc = np.abs(rng.standard_normal((C, h * w))).astype(np.float16)
            dec.tofile(os.path.join(ind, nm + "_dec.f16")); enc.tofile(os.path.join(ind, nm + "_enc.f16"))
            d32, e32 = dec.astype(np.float32), enc.astype(np.float32)
            p = "skip." + nm + "."
            g = T(p + "gate_dec.weight").reshape(C, C) @ d32 + T(p + "gate_enc.weight").reshape(C, C) @ e32 + T(p + "gate_dec.bias")[:, None]
            pr = T(p + "proj.weight").reshape(C, C) @ e32 + T(p + "proj.bias")[:, None]
            refs[nm] = (d32, d32 + T(p + "alpha")[:, None] / (1 + np.exp(-g)) * pr)
        if not run(["skip_unit", pkg, str(mode), ind, outd], {"OPENNR_TEST_CS62": "1"} if cs62 else None):
            continue
        for nm, (d32, ref) in refs.items():
            out = np.fromfile(os.path.join(outd, nm + "_out.f16"), dtype=np.float16).astype(np.float32).reshape(ref.shape)
            err = float(np.abs(out - ref).max()); eff = float(np.abs(ref - d32).max())
            chk(f"skip {nm} mode {mode}{' cs62' if cs62 else ''}: max_err={err:.4f} effect={eff:.4f}", np.isfinite(out).all() and err < 0.03 and eff > 1e-3)
    run(["game_path", pkg])
    old = os.environ.get("OPENNR_FULLVAE_PKG")
    if old:
        run(["reset_check", old])

print("TAEF_SKIP_TEST", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
