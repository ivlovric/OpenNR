"""Regression: conv microbench correctness, FP16 64x16 direct-B (and same-tile direct-B) vs baseline conv2d_sm610.
Builds tests/conv_bench.cpp + kernels (tests/build_conv_bench.bat), runs all encoder shapes without dumps and requires
'64x16: bitdiff 0' and 'sameB: bitdiff 0' on every shape. INT8 is informational only (not shipped).
Usage: python tests/check_conv_bench_fp16.py
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os, re, subprocess, sys
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
games = subprocess.run(["powershell", "-NoProfile", "-Command",
    "(Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|AmidEvil|BrightMemory|requiem' }).Count"],
    capture_output=True, text=True).stdout.strip()
if games not in ("", "0"):
    print("GAME RUNNING - abort"); sys.exit(2)
b = subprocess.run(["cmd", "/c", os.path.join(repo, "tests", "build_conv_bench.bat")], capture_output=True, text=True)
if "CONV_BENCH_BUILD_OK" not in b.stdout:
    print(b.stdout[-3000:], b.stderr[-3000:]); print("CONV_BENCH_FP16 FAIL (build)"); sys.exit(1)
r = subprocess.run([os.path.join(OP.TMP, "conv_bench", "conv_bench.exe"), os.path.join(OP.TMP, "conv_bench", "cso"), "5"], cwd=os.path.join(OP.TMP, "conv_bench"), capture_output=True, text=True)
lines = [l for l in r.stdout.splitlines() if "bitdiff" in l and "vs FP32" not in l]
ok = r.returncode == 0 and len(lines) > 0
for l in lines:
    m64 = re.search(r"64x16: bitdiff (\d+)", l)
    msb = re.search(r"sameB: bitdiff (\d+)", l)
    good = bool(m64 and msb and m64.group(1) == "0" and msb.group(1) == "0")
    ok &= good
    print(l.split("|")[0].strip(), "| 64x16 bitdiff", m64.group(1) if m64 else "?", "| sameB bitdiff", msb.group(1) if msb else "?", "->", "PASS" if good else "FAIL")
for l in r.stdout.splitlines():
    if l.startswith("Weighted encoder conv sum"):
        print(l)
print(f"shapes checked: {len(lines)}")
print("CONV_BENCH_FP16", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
