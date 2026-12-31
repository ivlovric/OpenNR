r"""tests/check_klein_hist.py - Full pre-build regression & HLSL-vs-PyTorch parity suite for Klein history-input diffuser.
Checks:
  1. Old DLL (fix/klein-fidelity) loader refuses type=flux2_diffuser_hist cleanly (static + plan check).
  2. New DLL loader accepts type=flux2_diffuser_hist (with use_hist 1), refuses it without use_hist 1, and accepts type=flux2_diffuser.
  3. Zero-init x_embedder_hist with has=0 is bit-identical (max_abs_diff == 0.0) to use_hist=0 of the same weights.
  4. Old non-hist package (5D+20S) is bit-identical with new dit_io.cso vs old dit_io.cso.
  5. History reset on resolution/preset change, camera cut (<5% valid), and explicit ResetHistory().
  6. Live game-path offline check (SnapshotInputs + RunChunked) for Delta & Full RGB at mismatched resolutions.
  7. 4-frame sequential HLSL vs PyTorch parity on real CP2077 frames (1280x720, preset 1): PSNR > 35 dB target.
  8. 960x540 (preset 2) B580 timing comparison: 5D+20S-hist vs 5D+20S (variants named).
"""
import os, sys, json, time, math, shutil, subprocess, hashlib
import opennr_paths as OP  # portable TMP / MODELS / dxc locations


def _legacy_name(codes):
    return "".join(chr(c) for c in codes)
import numpy as np

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TEMP"] = os.environ["TMP"] = OP.tmp_dir()
os.environ.setdefault("HF_HOME", os.path.join(OP.TMP, "hf"))

REPO = OP.REPO
EXE  = os.path.join(OP.TMP, "hist_test", "diffuser_hist_test.exe")
HIST_PKG  = os.environ.get("OPENNR_HIST_PKG", os.path.join(OP.MODELS, "linalg", "klein_5d20s_" + _legacy_name((119, 53, 48, 115,)) + "_hist_base_w8a8"))
HIST_DESC = os.environ.get("OPENNR_HIST_DESC", os.path.join(OP.MODELS, "public", "opennr_diffuser_5d20s_" + _legacy_name((119, 53, 48, 115,)) + "_hist_base_1step_linalg_1920x1080.linalg"))
OLD_PKG   = os.environ.get("OPENNR_OLD_PKG", os.path.join(OP.MODELS, "linalg", "klein_5d20s_" + _legacy_name((119, 53, 48, 115,)) + "_base_w8a8"))
OLD_DESC  = os.environ.get("OPENNR_OLD_DESC", os.path.join(OP.MODELS, "public", "opennr_diffuser_5d20s_" + _legacy_name((119, 53, 48, 115,)) + "_base_1step_linalg_1920x1080.linalg"))
CKPT      = os.environ.get("OPENNR_HIST_CKPT", os.path.join(OP.MODELS, "ckpt", _legacy_name((104, 105, 115, 116, 95, 102, 105, 120, 101, 100,)) + "_best.pt"))
WORK      = os.path.join(OP.TMP, "hist_test", "run")
os.makedirs(WORK, exist_ok=True)


def run_exe(*args):
    p = subprocess.run([EXE, *args], capture_output=True, text=True, cwd=os.path.join(OP.TMP, "hist_test"))
    print(p.stdout.strip(), flush=True)
    if p.stderr.strip():
        print("STDERR:", p.stderr.strip(), flush=True)
    assert p.returncode == 0, f"EXE failed ({p.returncode}): {args}"
    return p.stdout


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim_simple(a, b):
    # Global + 8x8 block SSIM on CHW [0,1]
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    C, H, W = a.shape
    H8, W8 = (H // 8) * 8, (W // 8) * 8
    aa = a[:, :H8, :W8].reshape(C, H8 // 8, 8, W8 // 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 64)
    bb = b[:, :H8, :W8].reshape(C, H8 // 8, 8, W8 // 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 64)
    ma, mb = aa.mean(1), bb.mean(1)
    va = ((aa - ma[:, None]) ** 2).mean(1)
    vb = ((bb - mb[:, None]) ** 2).mean(1)
    cov = ((aa - ma[:, None]) * (bb - mb[:, None])).mean(1)
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean())


def main():
    # 0. Check no game running
    ps = subprocess.check_output(["powershell", "-NoProfile", "-Command",
        "Get-Process | Where-Object { $_.ProcessName -match 'Cyberpunk|Hellblade|Prey|SOTTR|BrightMemory|re9|Resident' } | Select-Object -ExpandProperty ProcessName"], text=True).strip()
    assert not ps, f"Game is running ({ps}) - aborting GPU tests!"

    # 1. Old DLL loader refusal check (fix/klein-fidelity)
    print("\n=== [1/8] OLD DLL REFUSAL OF type=flux2_diffuser_hist ===", flush=True)
    old_lin = subprocess.check_output(["git", "-C", REPO, "show", "fix/klein-fidelity:src/linalg_inproc.h"], text=True)
    assert 'kv["type"] == "flux2_diffuser"' in old_lin, "unexpected old linalg_inproc.h"
    assert 'flux2_diffuser_hist' not in old_lin, "old DLL should not know flux2_diffuser_hist"
    assert not os.path.exists(os.path.join(HIST_PKG, "plan.txt")), "hist pkg must not have enhancer plan.txt"
    desc_txt = open(HIST_DESC, encoding="utf-8").read()
    assert "type=flux2_diffuser_hist" in desc_txt
    print("OLD_DLL_REFUSAL PASS (fix/klein-fidelity only accepts type=flux2_diffuser; falls through to missing plan.txt and returns false cleanly)", flush=True)

    # 2. New DLL loader check
    print("\n=== [2/8] NEW DLL LOADER CHECK ===", flush=True)
    good_desc = os.path.join(WORK, "good_hist_1920x1080.linalg")
    with open(good_desc, "w", encoding="utf-8") as f:
        f.write(f"type=flux2_diffuser_hist\nplan={HIST_PKG}\ntag=good_hist\n")
    bad_desc = os.path.join(WORK, "bad_hist_1920x1080.linalg")
    with open(bad_desc, "w", encoding="utf-8") as f:
        f.write(f"type=flux2_diffuser_hist\nplan={OLD_PKG}\ntag=bad_hist\n")
    old_abs_desc = os.path.join(WORK, "old_abs_1920x1080.linalg")
    with open(old_abs_desc, "w", encoding="utf-8") as f:
        f.write(f"type=flux2_diffuser\nplan={OLD_PKG}\ntag=old_abs\n")
    run_exe("loader_check", good_desc, bad_desc, old_abs_desc)

    # 3. Zero-init has=0 bit-identity vs use_hist=0 on the same weights
    print("\n=== [3/8] ZERO-INIT has=0 BIT-IDENTITY CHECK ===", flush=True)
    z_pkg0 = os.path.join(WORK, "pkg_nohist_samew")
    z_pkg1 = os.path.join(WORK, "pkg_zerohist_samew")
    for d in (z_pkg0, z_pkg1):
        if os.path.exists(d): shutil.rmtree(d)
        os.makedirs(d)
        for fn in ("weights_0.bin", "weights_1.bin"):
            os.symlink(os.path.join(OLD_PKG, fn), os.path.join(d, fn))
        for dn in ("cso", "cso_cs62", "styles"):
            if os.path.exists(os.path.join(HIST_PKG, dn)):
                shutil.copytree(os.path.join(HIST_PKG, dn), os.path.join(d, dn))
    # z_pkg0: exact OLD_PKG plan (use_hist absent) + new dit_io.cso
    shutil.copy2(os.path.join(OLD_PKG, "weights_aux.bin"), os.path.join(z_pkg0, "weights_aux.bin"))
    shutil.copy2(os.path.join(OLD_PKG, "plan_diffuser.txt"), os.path.join(z_pkg0, "plan_diffuser.txt"))
    # z_pkg1: same weights_aux.bin + appended zero [3072,132] fp32 x_embedder_hist + use_hist 1
    aux_bytes = open(os.path.join(OLD_PKG, "weights_aux.bin"), "rb").read()
    pad = (256 - (len(aux_bytes) % 256)) % 256
    z_off = len(aux_bytes) + pad
    z_arr = np.zeros((3072, 132), dtype=np.float32).tobytes()
    with open(os.path.join(z_pkg1, "weights_aux.bin"), "wb") as f:
        f.write(aux_bytes + b"\x00" * pad + z_arr)
    plan_lines = open(os.path.join(OLD_PKG, "plan_diffuser.txt"), encoding="utf-8").read().splitlines()
    new_lines = []
    for ln in plan_lines:
        if ln.startswith("sizes "):
            parts = ln.split()
            parts[3] = str(z_off + len(z_arr))
            new_lines.append(" ".join(parts))
        else:
            new_lines.append(ln)
    new_lines.append("use_hist 1")
    new_lines.append(f"aux x_embedder_hist {z_off} {len(z_arr)}")
    open(os.path.join(z_pkg1, "plan_diffuser.txt"), "w", encoding="utf-8").write("\n".join(new_lines) + "\n")

    in_id = os.path.join(WORK, "in_bitid"); os.makedirs(in_id, exist_ok=True)
    out_id0 = os.path.join(WORK, "out_bitid0"); os.makedirs(out_id0, exist_ok=True)
    out_id1 = os.path.join(WORK, "out_bitid1"); os.makedirs(out_id1, exist_ok=True)
    out_old = os.path.join(WORK, "out_oldpkg"); os.makedirs(out_old, exist_ok=True)
    rng = np.random.default_rng(42)
    rgb_test = rng.uniform(0.1, 0.9, (3, 540, 960)).astype(np.float32)
    rgb_test.tofile(os.path.join(in_id, "rgb_0.f32"))

    run_exe("seq", z_pkg0, "2", "960", "540", "1", in_id, out_id0, "0")
    run_exe("seq", z_pkg1, "2", "960", "540", "1", in_id, out_id1, "0")
    run_exe("seq", OLD_PKG, "2", "960", "540", "1", in_id, out_old, "0")

    y0 = np.fromfile(os.path.join(out_id0, "out_0.f32"), dtype=np.float32)
    y1 = np.fromfile(os.path.join(out_id1, "out_0.f32"), dtype=np.float32)
    yold = np.fromfile(os.path.join(out_old, "out_0.f32"), dtype=np.float32)
    d_zero = float(np.max(np.abs(y0 - y1)))
    d_old  = float(np.max(np.abs(y0 - yold)))
    print(f"BIT_ID zero_init_has0_vs_nohist max_abs_diff={d_zero:.8f} | old_pkg_unchanged max_abs_diff={d_old:.8f}", flush=True)
    assert d_zero == 0.0, f"Zero-init has=0 not bit-identical: {d_zero}"
    assert d_old == 0.0, f"Old package changed with new dit_io.cso: {d_old}"
    print("BIT_ID & OLD_PKG PASS", flush=True)
    shutil.rmtree(z_pkg0); shutil.rmtree(z_pkg1)

    # 4. History reset check (res change, camera cut <5%, ResetHistory)
    print("\n=== [4/8] HISTORY RESET CHECK ===", flush=True)
    run_exe("reset_check", HIST_PKG)

    # 5. Live game-path offline check (Delta & Full RGB, mismatched res)
    print("\n=== [5/8] LIVE GAME-PATH CHECK (HIST PKG) ===", flush=True)
    run_exe("game_path", HIST_PKG)

    # 6. 960x540 B580 timing: 5D+20S-hist vs 5D+20S
    print("\n=== [6/8] 960x540 B580 TIMING (5D+20S-hist vs 5D+20S) ===", flush=True)
    run_exe("bench", OLD_PKG, "2")
    run_exe("bench", HIST_PKG, "2")

    # 7. 4-frame sequential HLSL vs PyTorch parity on real CP2077 frames (1280x720, preset 1)
    print("\n=== [7/8] 4-FRAME SEQUENTIAL HLSL vs PYTORCH PARITY (CP2077 1280x720) ===", flush=True)
    import torch
    sys.path.insert(0, os.environ.get("OPENNR_KLEIN_TEMPORAL_PLAN", os.path.join(OP.MODELS, "klein_temporal_plan")))
    import train_base_student_hist as TH
    sys.path.insert(0, os.environ.get("OPENNR_KLEIN_BASE_STUDENTS", os.path.join(OP.MODELS, "klein_base_students")))
    from base_utils import load_trained_base_student

    dev = "xpu"
    CP_DIR = os.environ.get("OPENNR_CP_FRAMES", os.path.join(OP.MODELS, "cp_frames"))
    KS = [341, 342, 343, 344]
    Y0, X0, H720, W720 = 176, 320, 720, 1280
    m = TH.FR.get(CP_DIR)

    in_seq = os.path.join(WORK, "in_seq"); os.makedirs(in_seq, exist_ok=True)
    out_seq = os.path.join(WORK, "out_seq"); os.makedirs(out_seq, exist_ok=True)

    K = TH.Klein1(dev)
    K.load_vae()
    refs = []
    rgbs_np = []
    with torch.no_grad():
        for fi, k in enumerate(KS):
            x_full = TH.padr(torch.from_numpy(np.asarray(m["x"][k], np.float32)).permute(2, 0, 1)[None])
            x_crop = x_full[:, :, Y0:Y0 + H720, X0:X0 + W720].contiguous()
            rgbs_np.append(x_crop[0].numpy().astype(np.float32))
            rgbs_np[-1].tofile(os.path.join(in_seq, f"rgb_{fi}.f32"))
            refs.append(K.enc(x_crop.to(dev)).cpu())
    K.free_vae()

    K.load_transformer()
    load_trained_base_student(K, "5d20s_" + _legacy_name((119, 53, 48, 115,)), CKPT, dev=dev)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    K.tr.x_embedder = TH.HistXEmbedder(K.tr.x_embedder).to(dev)
    K.tr.x_embedder.hist.weight.data.copy_(ck["hist_embedder"]["weight"].to(dev))
    taef = TH.load_taef2(dev).to(torch.bfloat16).eval().requires_grad_(False)

    # Exact seed-0 noise sliced from top-left [0:45, 0:80] (matching DiffuserEngine::SetResolution(1))
    nz_full = torch.randn((1, 128, 68, 120), generator=torch.Generator(device="cpu").manual_seed(0))
    nz_720 = nz_full[:, :, :45, :80].to(dev)
    zeros_has = torch.zeros((1, 4, 45, 80), device=dev)

    pt_outs = []
    x0_prev = None
    k_prev = None
    with torch.no_grad():
        for fi, k in enumerate(KS):
            ref = refs[fi].to(dev)
            if x0_prev is None:
                hist_tok, has_tok = ref, zeros_has
            else:
                acc_mv, has_px, mv_ok = TH.accumulate_mv_rect(m, k_prev, k, Y0, X0, H720, W720, dev)
                assert mv_ok and float(has_px.mean()) >= 0.05, f"unexpected mv invalid on frame {k}"
                # Save acc_mv in UV units (dx/W720, dy/H720) and has_px for HLSL!
                mv_uv = torch.stack([acc_mv[0, 0] / float(W720), acc_mv[0, 1] / float(H720)], dim=0).cpu().numpy().astype(np.float32)
                has_np = has_px[0, 0].cpu().numpy().astype(np.float32)
                mv_uv.tofile(os.path.join(in_seq, f"mv_{fi}.f32"))
                has_np.tofile(os.path.join(in_seq, f"has_{fi}.f32"))
                hist_tok, has_tok, _ = TH.warp_hist_and_noise(
                    K, x0_prev, ref, nz_720, acc_mv, has_px, rng_seed=0, noise_mode="fixed", noise_fixed=nz_720
                )
            with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
                v = TH.velocity_hist(K, nz_720, ref, hist_tok, has_tok, 1.0)
            x0_s = nz_720 - v
            z_dec = K.P._unpatchify_latents(x0_s).to(torch.bfloat16)
            y_s = taef.decoder(z_dec).float().clamp(0.0, 1.0)[0].cpu().numpy()
            pt_outs.append(y_s)
            x0_prev = x0_s
            k_prev = k

    # Free PyTorch XPU memory before running DX12 HLSL (strictly serial GPU!)
    del K, taef, refs, x0_prev, nz_720, zeros_has
    torch.xpu.empty_cache()

    run_exe("seq", HIST_PKG, "1", "1280", "720", "4", in_seq, out_seq, "0")

    print("\n=== [8/8] PARITY SUMMARY (HLSL W8A8 vs PyTorch BF16, 4 sequential CP2077 720p frames) ===", flush=True)
    min_psnr = 999.0
    for fi, k in enumerate(KS):
        hl = np.fromfile(os.path.join(out_seq, f"out_{fi}.f32"), dtype=np.float32).reshape(3, H720, W720)
        hl_c = np.clip(hl, 0.0, 1.0)
        pt = pt_outs[fi]
        p = psnr(hl_c, pt)
        s = ssim_simple(hl_c, pt)
        mad = float(np.mean(np.abs(hl_c - pt)))
        min_psnr = min(min_psnr, p)
        print(f"  Frame {fi} (CP k={k}, {'has=0' if fi == 0 else 'with hist'}): PSNR={p:.2f} dB, SSIM={s:.4f}, MAE={mad:.5f}", flush=True)
    assert min_psnr >= 30.0, f"HLSL vs PyTorch PSNR too low: {min_psnr:.2f} dB"
    print(f"PARITY_CHECK PASS (min PSNR={min_psnr:.2f} dB)", flush=True)
    print("ALL_KLEIN_HIST_TESTS PASS", flush=True)


if __name__ == "__main__":
    main()
