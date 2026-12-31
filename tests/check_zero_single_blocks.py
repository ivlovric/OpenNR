"""Regression [2d0s 2026-12-30]: diffuser models with zero single blocks (arch <D> 0) and an empty weights_1.bin.

CPU/static only. Mirrors the load-time plan checks in DiffuserEngine::Load:
  - nSingle == 0 is accepted; nSingle < 0 and nDouble < 1 stay rejected
  - sizes: weights_1 == 0 is accepted only when nSingle == 0; single blocks with empty weights_1 stay rejected
  - with nSingle == 0 no lin entry may live in buf 1
  - block index check: maxS must equal nSingle - 1 (so -1 when there are no single blocks)
Optional package dirs on the command line are checked against the same rules.
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "diffuser_engine.h")
src = open(SRC, encoding="utf-8", errors="replace").read()
ok = True

def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{name}: {'PASS' if cond else 'FAIL'}")

check("source accepts nSingle == 0 (nSingle < 0 rejected only)", "nDouble < 1 || nSingle < 0 || nDouble > 64" in src and "nSingle < 1 ||" not in src)
check("source allows empty weights_1 only for nSingle == 0", "if (!szW1 && nSingle != 0)" in src)
check("source keeps rejecting empty weights_0/aux", "if (!szW0 || !szWA || lin.empty())" in src)
check("source uses placeholder buffer for empty weights_1", "if (szW1 == 0)" in src and "aW1 = 256;" in src)
check("source rejects buf 1 weights when weights_1 empty", "empty weights_1 but lin" in src)

def load_decision(plan_text, file_sizes):
    nD, nS = 4, 10
    sz = {"w0": 0, "w1": 0, "wa": 0}
    lin = {}
    for line in plan_text.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "sizes":
            sz = {"w0": int(t[1]), "w1": int(t[2]), "wa": int(t[3])}
        elif t[0] == "arch":
            nD, nS = int(t[1]), int(t[2])
        elif t[0] == "lin":
            lin[t[1]] = int(t[2])
    if not sz["w0"] or not sz["wa"] or not lin:
        return False, "incomplete"
    if not sz["w1"] and nS != 0:
        return False, "incomplete"
    if nD < 1 or nS < 0 or nD > 64 or nS > 64:
        return False, "bad arch"
    def idx(n, c):
        mm = re.match(c + r"(\d+)\.", n)
        return int(mm.group(1)) if mm else -1
    maxD = max([idx(n, "d") for n in lin] + [-1])
    maxS = max([idx(n, "s") for n in lin] + [-1])
    if maxD != nD - 1 or maxS != nS - 1:
        return False, "block index mismatch"
    if sz["w1"] == 0 and any(b != 0 for b in lin.values()):
        return False, "buf 1 with empty weights_1"
    if file_sizes is not None:
        if file_sizes.get("weights_1", 0) != sz["w1"]:
            return False, "weights_1 size mismatch"
    return True, "ok"

D = "".join(f"lin d{i}.{r} 0 0 0 3072 3072\n" for i in range(2) for r in ("qkv_img", "ff_in"))
D3 = "".join(f"lin d{i}.{r} 0 0 0 3072 3072\n" for i in range(3) for r in ("qkv_img", "ff_in"))
cases = [
    ("2D+0S empty weights_1", "sizes 100 0 50\narch 2 0\n" + D, True),
    ("3 double + 1 single block, normal", "sizes 100 80 50\narch 3 1\n" + D3 + "lin s0.qkv_mlp 1 0 0 1 1\n", True),
    ("negative: 3 double + 1 single block with empty weights_1", "sizes 100 0 50\narch 3 1\n" + D3 + "lin s0.qkv_mlp 1 0 0 1 1\n", False),
    ("negative: arch 2 0 but plan has s0", "sizes 100 0 50\narch 2 0\n" + D + "lin s0.qkv_mlp 0 0 0 1 1\n", False),
    ("negative: arch 2 -1", "sizes 100 10 50\narch 2 -1\n" + D, False),
    ("negative: arch 0 0", "sizes 100 0 50\narch 0 0\n", False),
    ("negative: 2D+0S empty weights_1 but lin in buf 1", "sizes 100 0 50\narch 2 0\n" + D.replace("lin d1.ff_in 0", "lin d1.ff_in 1"), False),
    ("negative: empty weights_0", "sizes 0 0 50\narch 2 0\n" + D, False),
]
for name, plan, want in cases:
    got, why = load_decision(plan, None)
    check(f"case {name} -> {'accept' if got else 'reject'} ({why})", got == want)

for pkg in sys.argv[1:]:
    plan = open(os.path.join(pkg, "plan_diffuser.txt"), encoding="utf-8").read()
    fs = {f: os.path.getsize(os.path.join(pkg, f + ".bin")) for f in ("weights_0", "weights_1", "weights_aux")}
    got, why = load_decision(plan, fs)
    arch = [l for l in plan.splitlines() if l.startswith(("arch", "sizes"))]
    check(f"package {os.path.basename(pkg.rstrip(os.sep))} {arch} files={fs} -> {why}", got)

print("ZERO_SINGLE_BLOCKS", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
