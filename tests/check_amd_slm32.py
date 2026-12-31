"""Regression (CPU only): every AMD shader variant must compile with DXC 1.10.2611 (SM 6.10, validation on),
pass dxv validation, and declare <= 32768 bytes of groupshared memory.

AMD RDNA4 (RX 9000) with the Agility SDK retail driver 26.20.12.04 supports only the default 32 KB
groupshared size for compute shaders. Nothing here touches the GPU: dxc and dxv run on the CPU.

Checks:
  1. Every -DGPU_VENDOR_AMD line of scripts/build/build_diffuser_shaders.bat compiles, validates, and uses <= 32 KB.
  2. Every diffuser shader that includes gpu_presets.hlsli, compiled with -DGPU_VENDOR_AMD, same checks
     (covers experimental variants that may become AMD variants later).
Exit code 1 on any failure. Temp output goes to <OPENNR_TMP>\\amd_slm32_test.
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
import os, re, subprocess, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SD = os.path.join(REPO, "src", "diffuser_shaders")
BAT = os.path.join(REPO, "scripts", "build", "build_diffuser_shaders.bat")
DXC = OP.find_dxc()
DXC_DIR = os.path.dirname(DXC)
DXC = os.path.join(DXC_DIR, "dxc.exe")
DXV = os.path.join(DXC_DIR, "dxv.exe")
INC = OP.DXC_HLSL_INC
LIMIT = 32768
TMP_ROOT = OP.tmp_dir()
os.environ["TEMP"] = os.environ["TMP"] = TMP_ROOT

def gs_bytes(cso):
    out = subprocess.run([DXC, "-dumpbin", cso], capture_output=True, text=True, errors="replace").stdout
    m = re.search(r"NumBytesGroupSharedMemory:\s*(\d+)", out)
    return int(m.group(1)) if m else None

def check(label, args, out, results):
    if os.path.exists(out):
        os.remove(out)
    c = subprocess.run([DXC] + args + ["-Fo", out], capture_output=True, text=True, errors="replace")
    if c.returncode != 0 or not os.path.exists(out):
        results.append((label, None, "COMPILE FAIL: " + (c.stdout + c.stderr).strip().replace("\n", " | ")[:300], False))
        return
    v = subprocess.run([DXV, out], capture_output=True, text=True, errors="replace")
    vtxt = (v.stdout + v.stderr).strip()
    valid = v.returncode == 0 and "Validation succeeded" in vtxt
    n = gs_bytes(out)
    ok = valid and n is not None and n <= LIMIT
    status = ("validated" if valid else "VALIDATION FAIL: " + vtxt[:200]) + ("" if n is not None and n <= LIMIT else " SLM OVER LIMIT")
    results.append((label, n, status, ok))

def main():
    for p in (DXC, DXV, BAT):
        if not os.path.exists(p):
            print("AMD_SLM32 FAIL: missing", p); return 1
    os.makedirs(TMP_ROOT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="amd_slm32_test_", dir=TMP_ROOT)
    results = []
    bat = open(BAT, encoding="utf-8", errors="replace").read().replace("%SD%", SD).replace("%INC%", INC)
    amd_lines = [l.strip() for l in bat.splitlines() if "-DGPU_VENDOR_AMD" in l and "dxc" in l.lower()]
    if not amd_lines:
        print("AMD_SLM32 FAIL: no -DGPU_VENDOR_AMD compiles found in scripts/build/build_diffuser_shaders.bat"); return 1
    built = set()
    for i, line in enumerate(amd_lines):
        cmd = line.split("||")[0].strip()
        m = re.match(r'"%DXC%"\s+(.*)$', cmd)
        toks = re.findall(r'"[^"]*"|\S+', m.group(1))
        toks = [t.strip('"') for t in toks]
        fo = toks.index("-Fo")
        outname = os.path.basename(toks[fo + 1])
        args = toks[:fo]
        src = [t for t in args if t.lower().endswith(".hlsl")][0]
        built.add(os.path.basename(src))
        check("build " + outname, args, os.path.join(tmp, f"b{i}_" + outname), results)
    # every preset-including shader as AMD
    j = 0
    for f in sorted(os.listdir(SD)):
        if not f.endswith(".hlsl"):
            continue
        txt = open(os.path.join(SD, f), encoding="utf-8", errors="replace").read()
        if "gpu_presets.hlsli" not in txt:
            continue
        target = "cs_6_2" if "cs62" in f else "cs_6_10"
        args = ["-T", target, "-E", "CSMain", "-HV", "2021", "-enable-16bit-types", "-I", SD, "-I", INC, "-DGPU_VENDOR_AMD", os.path.join(SD, f)]
        check(f"preset {f} ({target}){' [built]' if f in built else ''}", args, os.path.join(tmp, f"p{j}_" + f + ".cso"), results)
        j += 1
        if f == "vae_mid_attn_sm610.hlsl":
            check("preset vae_mid_attn_sm610.hlsl -DVAE_ATTN_D=256u", args[:-1] + ["-DVAE_ATTN_D=256u", args[-1]], os.path.join(tmp, f"p{j}_vae_d256.cso"), results)
            j += 1
    ok = all(r[3] for r in results)
    for label, n, status, good in results:
        print(f"{'PASS' if good else 'FAIL'}  gs={n if n is not None else '-':>6}  {label}: {status}")
    worst = max((r[1] for r in results if r[1] is not None), default=0)
    print(f"AMD_SLM32 {'PASS' if ok else 'FAIL'}: {len(results)} compiles, max groupshared {worst} / {LIMIT} bytes")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
