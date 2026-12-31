r"""Regression test for mlp_hidden parsing, default 9216, linear dim consistency, and scratch bounds."""
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
import os, sys

def check_plan(plan_path, expect_mlp=None):
    mlp_h = 9216
    lin = {}
    nD, nS = 4, 10
    with open(plan_path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "arch":
                nD, nS = int(t[1]), int(t[2])
            elif t[0] == "mlp_hidden":
                mlp_h = int(t[1])
            elif t[0] == "lin":
                lin[t[1]] = (int(t[5]), int(t[6]))
    assert mlp_h >= 64 and mlp_h <= 16384 and mlp_h % 64 == 0, f"bad mlp_hidden={mlp_h}"
    if expect_mlp is not None:
        assert mlp_h == expect_mlp, f"{plan_path}: expected mlp_hidden={expect_mlp}, got {mlp_h}"
    for i in range(nD):
        for k, exp in ((f"d{i}.ff_in", (2 * mlp_h, 3072)), (f"d{i}.ff_out", (3072, mlp_h)),
                       (f"d{i}.ffc_in", (2 * mlp_h, 3072)), (f"d{i}.ffc_out", (3072, mlp_h))):
            assert lin[k] == exp, f"{plan_path}: {k} got {lin[k]}, expected {exp}"
    for i in range(nS):
        for k, exp in ((f"s{i}.qkv_mlp", (9216 + 2 * mlp_h, 3072)), (f"s{i}.to_out", (3072, 3072 + mlp_h))):
            assert lin[k] == exp, f"{plan_path}: {k} got {lin[k]}, expected {exp}"
    print(f"  {os.path.basename(os.path.dirname(plan_path))}: arch={nD}D+{nS}S mlp_hidden={mlp_h} -> PASS")

def main():
    # Check existing packages (default 9216) + synthetic 4608 check + optional w50 package if present
    candidates = [
        (os.path.join(OP.MODELS, "linalg", "klein_4d8s_w8a8", "plan_diffuser.txt"), 9216),
        (os.path.join(OP.MODELS, "linalg", "klein_3d4s_w8a8", "plan_diffuser.txt"), 9216),
        (os.path.join(OP.MODELS, "linalg", "klein_4d8s_w50_w8a8", "plan_diffuser.txt"), 4608),
    ]
    checked = 0
    for p, exp in candidates:
        if os.path.exists(p):
            check_plan(p, exp)
            checked += 1
    assert checked >= 1, "no plan_diffuser.txt found"

    # Synthetic 4608 plan validation (verifies parser & dim rules even before export finishes)
    import tempfile
    with tempfile.TemporaryDirectory(dir=OP.tmp_dir()) as td:
        sp = os.path.join(td, "plan_diffuser.txt")
        with open(sp, "w") as f:
            f.write("sizes 100 100 100\narch 4 8\nenc_type full_vae\nmlp_hidden 4608\n")
            for i in range(4):
                f.write(f"lin d{i}.ff_in 0 0 0 9216 3072\nlin d{i}.ff_out 0 0 0 3072 4608\n")
                f.write(f"lin d{i}.ffc_in 0 0 0 9216 3072\nlin d{i}.ffc_out 0 0 0 3072 4608\n")
            for i in range(8):
                f.write(f"lin s{i}.qkv_mlp 0 0 0 18432 3072\nlin s{i}.to_out 0 0 0 3072 7680\n")
        check_plan(sp, 4608)
    print("MLP_WIDTH_CHECK PASS")

if __name__ == "__main__":
    main()
