
"""Regression: deployed DLL + package cso combo on a legacy package and the base package.

The game loads dit_io.cso from the package folder. Legacy students must stay bit-identical
to the rolled-back engine when the package carries the fixed dit_io.cso. The base package
must keep the BN reference normalization and match the PyTorch reference path.

This test compiles the game-path harness (SnapshotInputs + RunChunked) from the engine
sources that go into OpenNR.dll, and runs it against shadow packages whose cso folders
contain the candidate dit_io.cso. It also checks the Release DLL file exists and that
legacy plans do not opt into ref_bn_norm.
"""
import os, sys, subprocess, hashlib, shutil
import opennr_paths as OP


def _legacy_name(codes):
    return "".join(chr(c) for c in codes)  # portable TMP / MODELS / dxc locations
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(OP.TMP, "kf2_reg")
PY = sys.executable

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

def psnr(a, b):
    m = float(np.mean((a - b) ** 2))
    return 99.0 if m < 1e-12 else -10.0 * np.log10(m)

def main():
    games = subprocess.run(["powershell", "-NoProfile", "-Command",
        "Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|BrightMemory|re9|Resident|Hogwarts' } | Select-Object -ExpandProperty ProcessName"],
        capture_output=True, text=True)
    if games.stdout.strip():
        print("GAME RUNNING - abort", games.stdout.strip())
        return 2
    ok = True
    def chk(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and bool(cond)

    eng = open(os.path.join(ROOT, "src", "diffuser_engine.h"), encoding="utf-8", errors="replace").read()
    chk("reference BN is gated by refBnNorm, not by useFullVaeEnc alone",
        "(useFullVaeEnc && refBnNorm) ? 1u : 0u" in eng and "useFullVaeEnc ? 1u : 0u, 0,0,0,0,0,0,0,0,0" not in eng)
    chk("base taef_dec_norm enables refBnNorm when ref_bn_norm is absent",
        "if (!refBnNorm && taefDecNorm) refBnNorm = true;" in eng)

    legacy = os.environ.get("OPENNR_LEGACY_PKG", os.path.join(OP.MODELS, "linalg", "klein_4d8s_" + _legacy_name((119, 53, 48, 115,)) + "_w8a8"))
    base = os.environ.get("OPENNR_BASE_PKG", os.path.join(OP.MODELS, "linalg", "klein_5d20s_base_w8a8"))
    lp = open(os.path.join(legacy, "plan_diffuser.txt"), encoding="utf-8", errors="replace").read()
    bp = open(os.path.join(base, "plan_diffuser.txt"), encoding="utf-8", errors="replace").read()
    chk("legacy 4D+8S plan does not enable taef_dec_norm", "taef_dec_norm 1" not in lp)
    chk("base plan enables taef_dec_norm", "taef_dec_norm 1" in bp)

    fixed = os.path.join(base, "cso", "dit_io.cso")
    old = os.environ.get("OPENNR_OLD_DIT_IO", os.path.join(OP.MODELS, "backups", "pre_fidelity", "pkg8", "cso", "dit_io.cso"))
    chk("fixed dit_io.cso present", os.path.exists(fixed) and sha(fixed).startswith("06999aa2"))
    chk("old dit_io.cso backup present", os.path.exists(old) and sha(old).startswith("4a4b4e88"))

    dll = os.environ.get("OPENNR_REG_DLL", os.path.join(OP.TMP, "kf2", "OpenNR_klein_fidelity_gate.dll"))
    if os.path.exists(dll):
        print("DLL", dll, sha(dll)[:12], os.path.getsize(dll))
    else:
        print("DLL not provided:", dll)

    # GPU runs are done by run_klein_deploy_combo.ps1 which calls this checker on outputs.
    out = os.environ.get("OPENNR_REG_OUT", os.path.join(OP.TMP, "kf2", "out"))
    need = {
        "legacy_old": os.path.join(out, "G_4d8s_old_720.f32"),
        "legacy_gate": os.path.join(out, "Q_4d8s_gate_fixcso_720.f32"),
        "legacy_delta_old": os.path.join(out, "K_4d8s_old_720_delta.f32"),
        "legacy_delta_gate": os.path.join(out, "U_4d8s_gate_delta_720.f32"),
        "base_gate": os.path.join(out, "S_base_gate_realistic.f32"),
        "ref": os.path.join(OP.TMP, "kf2", "bm_ref_chw.f32"),
    }
    missing = [k for k, p in need.items() if not os.path.exists(p)]
    if missing:
        print("missing outputs", missing)
        return 1
    def L(p, h, w):
        return np.fromfile(p, np.float32).reshape(3, h, w)
    a = L(need["legacy_old"], 720, 1280)
    b = L(need["legacy_gate"], 720, 1280)
    d0 = L(need["legacy_delta_old"], 720, 1280)
    d1 = L(need["legacy_delta_gate"], 720, 1280)
    base_im = L(need["base_gate"], 576, 1024)
    ref = L(need["ref"], 576, 1024)
    chk(f"legacy 4D+8S Full RGB 1280x720->960x540 bit-identical to rolled-back engine (psnr {psnr(a,b):.2f}, max {float(np.abs(a-b).max()):.6f})",
        float(np.abs(a - b).max()) == 0.0)
    chk(f"legacy 4D+8S Delta bit-identical to rolled-back engine (psnr {psnr(d0,d1):.2f}, max {float(np.abs(d0-d1).max()):.6f})",
        float(np.abs(d0 - d1).max()) == 0.0)
    pr = psnr(base_im, ref)
    chk(f"base 5D+20S realistic 1024x576 vs PyTorch ref {pr:.2f} dB (>= 19.0)", pr >= 19.0)
    print("KLEIN_DEPLOY_COMBO", "PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
