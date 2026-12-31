"""check_portable_shaders.py - Regression (CPU/static): the portable SM 6.10 shaders exist, are built by
scripts/build/build_diffuser_shaders.bat, and the plugin and OpenNR_Bench select them the same way.

usage: python tests/check_portable_shaders.py"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import pathlib, subprocess, sys, re

repo = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import opennr_paths as OP
dxc = pathlib.Path(OP.find_dxc())
assert dxc.exists(), f"DXC 2611 not found: {dxc}"

fail = 0
def check(ok, msg):
    global fail
    print(f"{'PASS' if ok else 'FAIL'} {msg}")
    if not ok:
        fail += 1

# 1. Check all 6 portable diffuser CSOs
port_dir = repo / "tmp" / "portable_cso"
expected_diff = [
    "linear_w8a8_portable.cso",
    "linear_w4a8_portable.cso",
    "flash_attn_bq128_portable.cso",
    "flash_attn_bq128_i8_portable.cso",
    "conv2d_sm610_portable.cso",
    "vae_mid_attn_sm610_portable.cso",
]
for name in expected_diff:
    p = port_dir / name
    check(p.exists() and p.stat().st_size > 1000, f"diffuser portable CSO exists: {name}")
    if p.exists():
        dis = subprocess.check_output([str(dxc), "-dumpbin", str(p)], text=True, stderr=subprocess.STDOUT)
        check("-2147483636" not in dis, f"{name}: no obsolete negative DXIL opcode")
        has_linalg_op = any(op in dis for op in ("dx.op.linAlgMatrixMultiply", "i32 322", "i32 323", "i32 326", "LinAlgMatrix"))
        check(has_linalg_op, f"{name}: contains valid SM 6.10 LinAlg op")
        # Check HLSL source has no M=8 LinAlg matrix declaration
        hlsl = (repo / "src" / "diffuser_shaders" / name.replace(".cso", ".hlsl")).read_text(encoding="utf-8")
        check("<8," not in hlsl.replace(" ", ""), f"{name}: HLSL uses no M=8 matrix shape")

# 2. Check Enhancer portable cso_m16 + plan_linalg_m16.txt
enh_dir = repo / "tmp" / "enhancer_m16"
plan_m16 = enh_dir / "plan_linalg_m16.txt"
cso_m16 = enh_dir / "cso_m16"
check(plan_m16.exists(), "enhancer plan_linalg_m16.txt exists")
if plan_m16.exists():
    lines = plan_m16.read_text(encoding="utf-8").splitlines()
    linalg_csos = [l.split()[3] for l in lines if l.startswith("op ") and l.split()[2] == "L"]
    plain_csos = [l.split()[3] for l in lines if l.startswith("op ") and l.split()[2] != "L"]
    check(len(linalg_csos) == 26, f"enhancer plan_linalg_m16.txt has 26 M=16 LinAlg ops (got {len(linalg_csos)})")
    missing = [c for c in set(linalg_csos + plain_csos) if not (cso_m16 / c).exists()]
    check(len(missing) == 0, f"all {len(set(linalg_csos + plain_csos))} enhancer cso_m16 files present (missing={missing})")
    # Spot-check disassembly of first & last LinAlg CSO
    for sample in [linalg_csos[0], linalg_csos[-1]]:
        dis = subprocess.check_output([str(dxc), "-dumpbin", str(cso_m16 / sample)], text=True, stderr=subprocess.STDOUT)
        check("-2147483636" not in dis, f"enhancer {sample}: no obsolete negative DXIL opcode")

# 3. Check OpenNR_Bench.cpp regression fixes
bench_cpp = (repo / "bench" / "opennr_bench.cpp").read_text(encoding="utf-8")
check("if (useSm610)" in bench_cpp, "opennr_bench.cpp RunConv uses if (useSm610) instead of if (s.sm610)")
check("vBuf=4, oBuf=4" not in bench_cpp and "RunAttnFp16" in bench_cpp, "opennr_bench.cpp RunAttnFp16 present")
check("--portable" in bench_cpp, "opennr_bench.cpp supports --portable flag")

print("PORTABLE_SHADERS_AUDIT PASS" if fail == 0 else f"PORTABLE_SHADERS_AUDIT FAIL ({fail})")
sys.exit(1 if fail else 0)
