r"""Regression test: verify C++ BuildFocalPlan matches window_attn.py::focal_plan across all 6 presets."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import math, os, subprocess, sys
sys.path.insert(0, os.environ.get("OPENNR_FOCAL_REF_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "focal_ref"))
import window_attn as WA

EXE = sys.argv[1]

def fnv_init(): return 14695981039346656037
def fnv_add(h, v): return ((h ^ (v & 0xFFFFFFFFFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF

def flux2_rope_sum(centers):
    sc, ss = 0.0, 0.0
    for t in (0.0, 10.0):
        for cy, cx in centers:
            for c in (t, cy, cx, 0.0):
                for i in range(16):
                    ang = c / (2000.0 ** (2.0 * i / 32.0))
                    sc += 2.0 * math.cos(ang)
                    ss += 2.0 * math.sin(ang)
    return sc, ss

presets = [
    ("360p", 23, 40),
    ("480p", 30, 54),
    ("540p", 34, 60),
    ("576p", 36, 64),
    ("720p", 45, 80),
    ("1080p", 68, 120),
]

ok = True
for name, gh, gw in presets:
    plan = WA.focal_plan(gh, gw, txt=512, tile=8, windows=None)
    P = plan["P"]
    S = 512 + 2 * gh * gw
    # Reconstruct pool hash
    src = plan["src"].tolist()
    dst = plan["dst"].tolist()
    by_p = [[] for _ in range(P)]
    for s_, d_ in zip(src, dst):
        by_p[d_].append(s_)
    hPool = fnv_init()
    sumCnt = 0
    for lst in by_p:
        sumCnt += len(lst)
        hPool = fnv_add(hPool, len(lst))
        for v in lst: hPool = fnv_add(hPool, v)
    # Reconstruct tile hashes
    hQ, hK = fnv_init(), fnv_init()
    nTiles = 0
    totalQ = 0
    for q0 in range(0, 512, 64):
        cnt = min(64, 512 - q0)
        nTiles += 1; totalQ += cnt
        hQ = fnv_add(hQ, cnt)
        for i in range(q0, q0 + cnt): hQ = fnv_add(hQ, i)
        hK = fnv_add(hK, S)
    for b in plan["blocks"]:
        qi = b["q"].tolist()
        ki = b["k"].tolist()
        for off in range(0, len(qi), 64):
            sub = qi[off:off+64]
            nTiles += 1; totalQ += len(sub)
            hQ = fnv_add(hQ, len(sub))
            for v in sub: hQ = fnv_add(hQ, v)
            hK = fnv_add(hK, len(ki))
            for v in ki: hK = fnv_add(hK, v)
    sumCos, sumSin = flux2_rope_sum(plan["centers"])

    out = subprocess.check_output([EXE, str(gh), str(gw), "512", "8"], text=True).strip()
    kv = dict(tok.split("=") for tok in out.split())
    mismatches = []
    if int(kv["P"]) != P: mismatches.append(f"P {kv['P']}!={P}")
    if int(kv["nTiles"]) != nTiles: mismatches.append(f"nTiles {kv['nTiles']}!={nTiles}")
    if int(kv["sumCnt"]) != sumCnt: mismatches.append(f"sumCnt {kv['sumCnt']}!={sumCnt}")
    if int(kv["totalQ"]) != totalQ: mismatches.append(f"totalQ {kv['totalQ']}!={totalQ}")
    if int(kv["hPool"]) != hPool: mismatches.append(f"hPool {kv['hPool']}!={hPool}")
    if int(kv["hQ"]) != hQ: mismatches.append(f"hQ {kv['hQ']}!={hQ}")
    if int(kv["hK"]) != hK: mismatches.append(f"hK {kv['hK']}!={hK}")
    if abs(float(kv["sumCos"]) - sumCos) > 1e-2: mismatches.append(f"sumCos {kv['sumCos']}!={sumCos:.6f}")
    if abs(float(kv["sumSin"]) - sumSin) > 1e-2: mismatches.append(f"sumSin {kv['sumSin']}!={sumSin:.6f}")
    status = "PASS" if not mismatches else ("FAIL: " + ", ".join(mismatches))
    print(f"{name:5s} ({gh}x{gw}): {status}  [P={P}, nTiles={nTiles}, blob={int(kv['blobBytes'])//1024}KB]")
    if mismatches: ok = False

print("FOCAL_PLAN_PARITY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
