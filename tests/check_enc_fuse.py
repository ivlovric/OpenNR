import sys, pathlib, numpy as np

def psnr(a, b, peak=1.0):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10((peak * peak) / mse)

def cmp_pair(name, p_ref, p_new, dtype, min_psnr=50.0, peak=1.0):
    a = np.fromfile(p_ref, dtype=dtype)
    b = np.fromfile(p_new, dtype=dtype)
    assert a.size == b.size and a.size > 0, f"{name}: size mismatch {a.size} vs {b.size}"
    nan_b = int(np.isnan(b).sum() + np.isinf(b).sum())
    af, bf = a.astype(np.float32), b.astype(np.float32)
    diff = np.abs(af - bf)
    max_d = float(diff.max())
    mean_d = float(diff.mean())
    p = psnr(af, bf, peak=peak)
    bit_same = bool(np.array_equal(a.view(np.uint8), b.view(np.uint8)))
    ok = (nan_b == 0) and (p >= min_psnr)
    p_str = "INF (bit-identical)" if bit_same else f"{p:.2f} dB"
    print(f"  {name}: max_abs_diff={max_d:.6g} mean_abs_diff={mean_d:.6g} PSNR={p_str} nan/inf={nan_b} -> {'PASS' if ok else 'FAIL'}")
    return ok

def main():
    d = pathlib.Path(sys.argv[1])
    ok = True
    # Pairs: (label, ref_prefix, new_prefix, n_frames)
    pairs = [
        ("4d8s_w50 XMX (old vs fused+midattn)", "old_4d8s_w50", "new_4d8s_w50", 3),
        ("4d8s_w50 XMX (old vs fuse-only)",     "old_4d8s_w50", "fuseonly_4d8s_w50", 1),
        ("4d8s_w50 cs_6_2 (old vs fused)",      "old_4d8s_w50_cs62", "new_4d8s_w50_cs62", 1),
        ("5d20s XMX (old vs fused+midattn)",    "old_5d20s", "new_5d20s", 1),
    ]
    for label, ref_pfx, new_pfx, nf in pairs:
        if not (d / f"{ref_pfx}_out_f0.f32").exists() or not (d / f"{new_pfx}_out_f0.f32").exists():
            continue
        print(f"[{label}]")
        for fi in range(nf):
            rl, nl = d / f"{ref_pfx}_lat_f{fi}.f16", d / f"{new_pfx}_lat_f{fi}.f16"
            ro, no = d / f"{ref_pfx}_out_f{fi}.f32", d / f"{new_pfx}_out_f{fi}.f32"
            if rl.exists() and nl.exists():
                ok &= cmp_pair(f"f{fi} latent(fp16)", rl, nl, np.float16, min_psnr=45.0, peak=float(np.abs(np.fromfile(rl, dtype=np.float16).astype(np.float32)).max() or 1.0))
            ok &= cmp_pair(f"f{fi} output(rgb)", ro, no, np.float32, min_psnr=50.0, peak=1.0)
    print("ENC_FUSE_CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
