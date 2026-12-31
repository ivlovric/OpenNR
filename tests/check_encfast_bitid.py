"""Regression: end-to-end bit-identity of the game path (SnapshotInputs + RunChunked) with the fast encoder convolution FP16 64x16 direct-B conv
vs the engine deployed before fast encoder convolution (sha256 64FAE21C...854F7, the engine before the fast encoder convolution).
Reference outputs were produced at 960x540 mode 2 by the pre-fast encoder convolution game-path harness for
  a full-VAE Diffuser package (enc_type full_vae) and a compact-VAE Diffuser package, Full RGB and Delta.
Expected: bit-identical output (max diff 0).
Usage: python tests/check_encfast_bitid.py [outDir]   (default <OPENNR_TMP>\\encfast_bitid)
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
import hashlib, os, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OP.TMP, "encfast_bitid")
REF = {
    ("fullvae", "f"): "04219A717E759366448D9FA68535E182F3D630362E652001231ADECC5C65D5CD",
    ("fullvae", "d"): "12FFE9FD2188BEB7AAC0AD755C30D8E88BA6E4DBD3795A653541C96EA87F6C9F",
    ("compactvae", "f"): "E10BC4B4B957099FBC684D294DDEB23B2EF44E87EBA6081177C6C83280DF6172",
    ("compactvae", "d"): "7ADB36D23F3A3F0EA15D54B3E604299BD4B6EF3468832178CEF4AECADCB43797",
}
ok = True
for (m, d), h in REF.items():
    p = os.path.join(OUT, f"new_{m}_960x540_m2_{d}.f32")
    if not os.path.exists(p):
        print(f"{m} {d}: missing {p} -> FAIL"); ok = False; continue
    got = hashlib.sha256(open(p, "rb").read()).hexdigest().upper()
    y = np.fromfile(p, np.float32)
    nan = int(np.isnan(y).sum())
    same = got == h
    ok &= same and nan == 0
    print(f"{m} 960x540 m2 {'Full' if d == 'f' else 'Delta'}: sha256 {got[:16]} vs deployed-engine ref {h[:16]} | "
          f"{'bit-identical (max diff 0)' if same else 'DIFFERS'} | nan {nan} -> {'PASS' if same and nan == 0 else 'FAIL'}")
print("ENCFAST_BITID", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
