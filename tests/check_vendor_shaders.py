"""Regression (CPU-only): verify AMD (<=32 KB SLM) and NVIDIA (<=48 KB SLM) Wave32 shader variants,
double-buffered GEMM (26112 B) on AMD/NVIDIA, and explicit WaveSize(32) in DXIL metadata."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
import os, re, subprocess, sys, tempfile

DXC = OP.find_dxc()
INC = OP.DXC_HLSL_INC
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SD = os.path.join(ROOT, "src", "diffuser_shaders")

VENDOR_SHADERS = [
    ("linear_w8a8_final.hlsl", [], 26112),
    ("linear_w4a8.hlsl", [], 26112),
    ("flash_attn_bq128.hlsl", [], None),
    ("flash_attn_bq128_i8.hlsl", [], None),
    ("conv2d_sm610.hlsl", [], None),
    ("vae_mid_attn_sm610.hlsl", [], None),
    ("vae_mid_attn_sm610.hlsl", ["-DVAE_ATTN_D=256u"], None),
    ("temporal_rgb_conv_sm610.hlsl", [], None),
    ("temporal_rgb_conv_halo_sm610.hlsl", [], None),
]

def gs_bytes(asm):
    total = 0
    for line in asm.splitlines():
        if "addrspace(3)" not in line or "global [" not in line:
            continue
        m = re.search(r"global\s+\[(\d+)\s+x\s+(i32|i16|i8|float|half)\]", line)
        if m:
            sz = {"i8": 1, "i16": 2, "half": 2, "i32": 4, "float": 4}[m.group(2)]
            total += int(m.group(1)) * sz
    return total

def has_wavesize32(asm):
    if "; WaveSize=32" in asm: return True
    return ("!{i32 11, i32 32}" in asm) or ("WaveSize(32)" in asm) or ("!{i32 11, !{i32 32" in asm) or ("i32 11, i32 32" in asm)

def main():
    tmp = tempfile.mkdtemp(prefix="vendor_sh_", dir=OP.tmp_dir())
    ok = True
    for vendor, macro, limit in [("AMD", "-DGPU_VENDOR_AMD", 32768), ("NVIDIA", "-DGPU_VENDOR_NVIDIA", 49152)]:
        for idx, (fn, extra, expect_gs) in enumerate(VENDOR_SHADERS):
            out = os.path.join(tmp, f"{vendor}_{idx}_{fn}.cso")
            cmd = [DXC, "-T", "cs_6_10", "-E", "CSMain", "-HV", "2021", "-enable-16bit-types",
                   "-I", SD, "-I", INC, macro] + extra + [os.path.join(SD, fn), "-Fo", out]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAIL {vendor} {fn}: compile error: {(r.stderr or r.stdout).strip()[:200]}")
                ok = False
                continue
            d = subprocess.run([DXC, "-dumpbin", out], capture_output=True, text=True)
            asm = d.stdout
            n = gs_bytes(asm)
            w32 = has_wavesize32(asm)
            good = (n <= limit) and w32 and (expect_gs is None or n == expect_gs)
            ok &= good
            tag = "PASS" if good else "FAIL"
            print(f"{tag}  {vendor:6s}  gs={n:6d}/{limit}  w32={int(w32)}  {fn} {' '.join(extra)}")
    print(f"VENDOR_SHADERS {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
