#!/usr/bin/env python3
"""Verify that an OpenNR_Bench folder or ZIP contains every .cso file selected
by every GPU vendor (intel, nvidia, amd) in both SM 6.10 and cs_6_2 fallback modes,
plus all 6 OpenNR Enhancer kernels (SM 6.10 and cs_6_2) and D3D12Core.dll."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import pathlib, sys, zipfile

REQUIRED_CSO_610_COMMON = [
    "cso_bundle/cso/linear_w8a8_final.cso",
    "cso_bundle/cso/linear_w4a8.cso",
    "cso_bundle/cso/flash_attn_bq128.cso",
    "cso_bundle/cso/flash_attn_bq128_i8.cso",
    "cso_bundle/cso/conv2d_sm610.cso",
    "cso_bundle/cso/vae_mid_attn_sm610.cso",
    "cso_bundle/cso/quant_a.cso",
    "cso_bundle/cso/quant_qkv_focal.cso",
    "cso_bundle/cso/focal_pool_kv.cso",
    "cso_bundle/cso/flash_attn_focal_i8.cso",
    "cso_bundle/cso/flash_attn_focal_i8_nvidia.cso",
    "cso_bundle/cso/flash_attn_focal_i8_portable.cso",
    "cso_bundle/cso/quant_qkv.cso",
    "cso_bundle/cso/elem_ops.cso",
    "cso_bundle/cso/qknorm_rope.cso",
    "cso_bundle/cso/conv2d.cso",
]

REQUIRED_CSO_VENDOR = {
    "intel": [
        "cso_bundle/cso/linear_w8a8_v3_64x16_colmaj_directb.cso",
        "cso_bundle/cso/quant_qkv_colv.cso",
        "cso_bundle/cso/flash_attn_bq64_i8_v4_gsq.cso",
    ],
    "nvidia": [
        "cso_bundle/cso/linear_w8a8_nvidia.cso",
        "cso_bundle/cso/linear_w8a8_nv_m32_128x128_bk64_sb.cso",
        "cso_bundle/cso/linear_w8a8_nv_m32_64x128_db.cso",
        "cso_bundle/cso/flash_attn_i8_nv_bq64.cso",
        "cso_bundle/cso/linear_w4a8_nvidia.cso",
        "cso_bundle/cso/flash_attn_bq128_nvidia.cso",
        "cso_bundle/cso/flash_attn_bq128_i8_nvidia.cso",
        "cso_bundle/cso/conv2d_sm610_nvidia.cso",
        "cso_bundle/cso/vae_mid_attn_sm610_nvidia.cso",
    ],
    "amd": [
        "cso_bundle/cso/linear_w8a8_amd.cso",
        "cso_bundle/cso/linear_w4a8_amd.cso",
        "cso_bundle/cso/flash_attn_bq128_amd.cso",
        "cso_bundle/cso/flash_attn_bq128_i8_amd.cso",
        "cso_bundle/cso/conv2d_sm610_amd.cso",
        "cso_bundle/cso/vae_mid_attn_sm610_amd.cso",
    ],
}

REQUIRED_CSO_62 = [
    "cso_bundle/cso_cs62/linear_64x64.cso",
    "cso_bundle/cso_cs62/linear.cso",
    "cso_bundle/cso_cs62/linear_w4a8_cs62.cso",
    "cso_bundle/cso_cs62/flash_attn.cso",
    "cso_bundle/cso_cs62/conv2d.cso",
    "cso_bundle/cso_cs62/vae_mid_attn.cso",
    "cso_bundle/cso_cs62/elem_ops.cso",
    "cso_bundle/cso_cs62/qknorm_rope.cso",
]

ENH_BASE = [
    "01_E0_0", "03_E1_0", "06_E2_0", "11_E3_0", "16_B_0_p1", "41_D0_a"
]

REQUIRED_OTHER = [
    "OpenNR_Bench.exe",
    "D3D12/D3D12Core.dll",
]

def check_target(target_path: pathlib.Path) -> int:
    if target_path.is_file() and target_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(target_path, "r") as zf:
            names = {n.replace("\\", "/") for n in zf.namelist()}
    elif target_path.is_dir():
        names = {p.relative_to(target_path).as_posix() for p in target_path.rglob("*") if p.is_file()}
    else:
        print(f"ERROR: target not found: {target_path}")
        return 2

    enh_prefix = "kernels/enhancer"
    required = list(REQUIRED_OTHER) + list(REQUIRED_CSO_610_COMMON) + list(REQUIRED_CSO_62)
    for v, items in REQUIRED_CSO_VENDOR.items():
        required.extend(items)
    for b in ENH_BASE:
        required.append(f"{enh_prefix}/cso/{b}_linalg.cso")
        required.append(f"{enh_prefix}/cso_cs62/{b}_plain.cso")

    missing = [r for r in required if r not in names]
    if missing:
        print(f"BENCH_BUNDLE_FAIL ({target_path}): {len(missing)} missing:")
        for m in missing:
            print(f"  MISSING: {m}")
        return 1
    print(f"BENCH_BUNDLE_PASS ({target_path}): all {len(required)} required files present across Intel/NVIDIA/AMD SM 6.10 + cs_6_2 + Enhancer")
    return 0

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: check_bench_bundle.py <dir-or-zip> [...]")
        sys.exit(2)
    rc = 0
    for arg in sys.argv[1:]:
        rc |= check_target(pathlib.Path(arg))
    sys.exit(rc)
