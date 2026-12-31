"""Regression: diffuser plans must declare block counts ("arch D S", default 4 10) that match the blocks they contain.
Mirrors the load-time check in DiffuserEngine::Load.

usage: python tests/check_block_counts.py [package-dir ...]
  Without arguments, every <OPENNR_MODELS>/linalg/* folder that has plan_diffuser.txt is checked
  (OPENNR_MODELS defaults to <repo>/models). With no such folder the check passes."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
import glob, os, re, sys
ROOTS = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(OP.MODELS, "linalg", "*")) if os.path.isfile(os.path.join(d, "plan_diffuser.txt")))
D_REQ = ["qkv_img", "qkv_txt", "out_img", "out_txt", "ff_in", "ff_out", "ffc_in", "ffc_out"]
ok_all = True
for root in ROOTS:
    plan = os.path.join(root, "plan_diffuser.txt")
    nD, nS = 4, 10
    lin, aux, sizes = set(), set(), {}
    for line in open(plan, encoding="utf-8"):
        t = line.split()
        if not t: continue
        if t[0] == "arch": nD, nS = int(t[1]), int(t[2])
        elif t[0] == "lin": lin.add(t[1])
        elif t[0] == "aux": aux.add(t[1])
        elif t[0] == "sizes": sizes = {n: int(s) for n, s in zip(("weights_0", "weights_1", "weights_aux"), t[1:4])}
    def idx(n, c):
        mm = re.match(c + r"(\d+)\.", n)
        return int(mm.group(1)) if mm else -1
    maxD = max([idx(n, "d") for n in lin] + [-1]); maxS = max([idx(n, "s") for n in lin] + [-1])
    missing = [f"d{i}.{r}" for i in range(nD) for r in D_REQ if f"d{i}.{r}" not in lin]
    missing += [f"s{i}.{r}" for i in range(nS) for r in ("qkv_mlp", "to_out") if f"s{i}.{r}" not in lin]
    missing += [f"d{i}.{r}" for i in range(nD) for r in ("norm_q", "norm_k", "norm_aq", "norm_ak") if f"d{i}.{r}" not in aux]
    missing += [f"s{i}.{r}" for i in range(nS) for r in ("norm_q", "norm_k") if f"s{i}.{r}" not in aux]
    name = os.path.basename(root.rstrip("\\/"))
    size_ok = all(os.path.getsize(os.path.join(root, f + ".bin")) == s for f, s in sizes.items())
    ok = maxD == nD - 1 and maxS == nS - 1 and not missing and size_ok
    styles = os.path.join(root, "styles")
    nstyles = len([f for f in os.listdir(styles) if f.endswith(".kstyle")]) if os.path.isdir(styles) else 0
    ok_all &= ok
    print(f"{name}: arch {nD}D+{nS}S, blocks to d{maxD}/s{maxS}, missing {len(missing)}, sizes match files {size_ok}, styles {nstyles} -> {'PASS' if ok else 'FAIL'}")
print("BLOCK_COUNTS", "PASS" if ok_all else "FAIL")
