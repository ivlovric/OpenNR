
# analysis: per-dispatch profile -> per-kernel table, hotspots, XMX utilization
import csv, sys, os
from collections import defaultdict, OrderedDict

PEAK_I8 = 233.0    # TOPS INT8 XMX, Intel ARK B580 "GPU Peak TOPS (Int8)"
PEAK_F16 = 117.0   # TFLOPS FP16, Tom's Hardware B580 table "TFLOPS FP16 (INT8 TOPS) 117 (233)"
BW = 456.0         # GB/s, Intel ARK B580

def acct(r):
    """returns (kind, ops, bytes, note) kind in gemm_i8, gemm_f16, attn, mem, other"""
    k = r["kernel"]; a, b, c, d, e, f, g, h = (int(r.get(x) or 0) for x in "abcdefgh")
    if k in ("linear_w8a8", "linear_w4a8"):
        M, N, K = a, b, c
        ops = 2.0 * M * N * K
        wb = N * K * (0.5 if k == "linear_w4a8" else 1.0)
        by = M * K + wb + 2.0 * M * N + (2.0 * M * N if d == 1 else 0.0)  # int8 A, W, fp16 C (+ residual read)
        return "gemm_i8", ops, by, ""
    if k == "linear_fp16":
        M, N, K = a, b, c
        return "gemm_f16", 2.0 * M * N * K, 2.0 * (M * K + N * K + M * N), ""
    if k.startswith("flash_attn") or k.startswith("vae_mid_attn"):
        if k.startswith("vae_mid_attn"):
            S, Dm = a, b; heads = 1
        else:
            S, heads, hd = a, b, c; Dm = heads * hd
        ops = 4.0 * S * S * Dm   # QK^T + PV, full (non-causal) attention
        by = 3.0 * S * Dm * 2 + S * Dm * 2
        return "attn", ops, by, ""
    if k == "quant_a":
        M, K = a, b; return "mem", 0, M * K * 2 + M * K + 4.0 * M, ""
    if k == "quant_qkv":
        S, heads, hd = a, b, c; Dm = heads * hd
        return "mem", 0, 3.0 * (S * Dm * 2 + S * Dm + 4.0 * S), ""
    if k in ("ln_adaln", "ln_adaln_quant"):
        M, D, q = a, b, c
        return "mem", 0, M * D * 2 * 2 + (M * D if q else 0) + 4.0 * M, ""
    if k == "qknorm_rope":
        S, heads, hd = a, b, c; D = heads * hd
        return "mem", 0, S * D * 2 * 2 + S * hd * 4 * 2, ""
    if k == "elem_ops":
        mode, M = a, b
        per = {0: (18432 + 9216) * 2, 1: (12288 + 12288) * 2, 2: (9216 + 9216) * 2, 3: (27648 + 9216 + 9216) * 2, 4: 8}
        return "mem", 0, M * per.get(mode, 0), "elem%d" % mode
    if k in ("conv2d_sm610", "conv2d_c64", "conv2d_cs62", "gn_stats", "gn_apply", "groupnorm"):
        op, Cin, Cout, Hin, Win, Hout, Wout, flags = a, b, c, d, e, f, g, h
        inp = Cin * Hin * Win * 2.0; outp = Cout * Hout * Wout * 2.0
        if k in ("gn_stats",):
            return "mem", 0, inp, ""
        if k in ("gn_apply", "groupnorm"):
            return "mem", 0, (inp if k == "gn_apply" else 2 * inp) + outp, ""
        if op == 0:
            ks = 9
        elif op == 1:
            ks = 1
        elif op in (2, 3):
            return "mem", 0, Cin * Hin * Win * 2.0 + outp, ""
        else:
            return "other", 0, 0, ""
        ops = 2.0 * Cout * Hout * Wout * Cin * ks
        wbytes = Cin * Cout * ks * (2.0 if (flags & 16) else 4.0)
        by = inp + outp + wbytes + ((Cout * Hout * Wout * 2.0) if (flags & 2) else 0.0)
        return "gemm_f16", ops, by, "conv%dx%d" % (ks, ks)
    return "other", 0, 0, ""

def load(pfx, label):
    rows = list(csv.DictReader(open(pfx + "_" + label + "_avg.csv")))
    return rows

def analyze(pfx, label, ceil_tops, out):
    rows = load(pfx, label)
    total = sum(float(r["avg_ms"]) for r in rows)
    gap = sum(float(r["gap_before_avg_ms"]) for r in rows)
    stage_tot = defaultdict(float)
    groups = OrderedDict()
    hot = []
    for r in rows:
        ms = float(r["avg_ms"]); stage_tot[r["stage"]] += ms
        kind, ops, by, note = acct(r)
        key = (r["stage"], r["kernel"] + ((" " + note) if note and note.startswith("elem") else ""))
        gkey = groups.setdefault(key, dict(n=0, ms=0.0, ops=0.0, by=0.0, kind=kind))
        gkey["n"] += 1; gkey["ms"] += ms; gkey["ops"] += ops; gkey["by"] += by
        nm = r["name"] or r["kernel"]
        hot.append((ms, r["stage"], r["block"], r["kernel"], nm, r["a"], r["b"], r["c"], kind, ops, by))
    p = lambda s: print(s, file=out)
    p("=== %s : dispatches=%d, sum of dispatch spans=%.2f ms, sum of gaps between dispatches=%.2f ms" % (label, len(rows), total, gap))
    p("stage spans (sum of dispatch spans): " + ", ".join("%s=%.2f" % (s, v) for s, v in stage_tot.items()))
    p("")
    p("| stage | kernel | # | ms | % of total | achieved | % of peak | % of kernel ceiling |")
    p("|---|---|---|---|---|---|---|---|")
    for (stage, kern), v in groups.items():
        ms = v["ms"]; t = ms / 1000.0
        if v["kind"] in ("gemm_i8",):
            tops = v["ops"] / t / 1e12
            ach = "%.1f TOPS" % tops; pk = "%.1f%% of 233" % (100 * tops / PEAK_I8); cl = ("%.1f%%" % (100 * tops / ceil_tops)) if ceil_tops else "-"
        elif v["kind"] in ("gemm_f16", "attn"):
            tf = v["ops"] / t / 1e12
            ach = "%.2f TFLOPS" % tf; pk = "%.1f%% of 117 FP16" % (100 * tf / PEAK_F16); cl = "-"
        elif v["kind"] == "mem":
            gb = v["by"] / t / 1e9
            ach = "%.1f GB/s" % gb; pk = "%.1f%% of 456" % (100 * gb / BW); cl = "-"
        else:
            ach = "-"; pk = "-"; cl = "-"
        p("| %s | %s | %d | %.2f | %.1f%% | %s | %s | %s |" % (stage, kern, v["n"], ms, 100 * ms / total, ach, pk, cl))
    p("")
    # per-kernel totals across stages
    kt = defaultdict(lambda: [0, 0.0])
    for (stage, kern), v in groups.items():
        kt[kern][0] += v["n"]; kt[kern][1] += v["ms"]
    p("kernel totals: " + "; ".join("%s %.1f ms (%.1f%%)" % (k, v[1], 100 * v[1] / total) for k, v in sorted(kt.items(), key=lambda x: -x[1][1])))
    p("")
    # DiT GEMM summary
    dg = [v for (s, k), v in groups.items() if s == "DiT" and k == "linear_w8a8"]
    if dg:
        ms = sum(v["ms"] for v in dg); ops = sum(v["ops"] for v in dg); tops = ops / (ms / 1000) / 1e12
        dit = stage_tot.get("DiT", 0)
        p("DiT W8A8 GEMMs: %.2f ms (%.1f%% of all, %.1f%% of DiT), %.1f TOPS avg = %.1f%% of 233 INT8 peak%s" % (
            ms, 100 * ms / total, 100 * ms / dit, tops, 100 * tops / PEAK_I8, (", %.1f%% of microbenchmark ceiling %.1f TOPS" % (100 * tops / ceil_tops, ceil_tops)) if ceil_tops else ""))
    # per GEMM shape
    shp = defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        if r["kernel"] == "linear_w8a8":
            M, N, K = int(r["a"]), int(r["b"]), int(r["c"])
            key = (r["name"].split(".", 1)[-1], M, N, K)
            s = shp[key]; s[0] += 1; s[1] += float(r["avg_ms"]); s[2] += 2.0 * M * N * K
    p("")
    p("| GEMM | M | N | K | # | ms | TOPS | % of 233 |")
    p("|---|---|---|---|---|---|---|---|")
    for (nm, M, N, K), (n, ms, ops) in sorted(shp.items(), key=lambda x: -x[1][1]):
        tops = ops / (ms / 1000) / 1e12
        p("| %s | %d | %d | %d | %d | %.2f | %.1f | %.1f%% |" % (nm, M, N, K, n, ms, tops, 100 * tops / PEAK_I8))
    # block costs
    bt = defaultdict(float)
    for r in rows:
        if r["stage"] == "DiT": bt[r["block"]] += float(r["avg_ms"])
    p("")
    p("per-block ms: " + ", ".join("%s=%.2f" % (b, v) for b, v in bt.items()))
    p("")
    p("top 10 dispatches:")
    for ms, stage, block, kern, nm, a, b, c, kind, ops, by in sorted(hot, key=lambda x: -x[0])[:10]:
        extra = ""
        if kind == "gemm_i8": extra = " M=%s N=%s K=%s %.1f TOPS" % (a, b, c, ops / (ms / 1000) / 1e12)
        elif kind in ("gemm_f16", "attn"): extra = " %.2f TFLOPS" % (ops / (ms / 1000) / 1e12)
        elif kind == "mem": extra = " %.1f GB/s" % (by / (ms / 1000) / 1e9)
        p("  %.3f ms (%.2f%%) %s %s %s %s%s" % (ms, 100 * ms / total, stage, block, kern, nm, extra))
    # top 10 grouped hotspots by (stage, kernel, name)
    gh = defaultdict(float)
    for ms, stage, block, kern, nm, a, b, c, kind, ops, by in hot:
        gh[(stage, kern, nm)] += ms
    p("top 10 grouped (stage,kernel,name) summed over blocks:")
    for (stage, kern, nm), ms in sorted(gh.items(), key=lambda x: -x[1])[:10]:
        p("  %.2f ms (%.1f%%) %s %s %s" % (ms, 100 * ms / total, stage, kern, nm))
    return total

if __name__ == "__main__":
    pfx = sys.argv[1]; labels = sys.argv[2:]
    ceil = 0.0
    for label in labels:
        mf = pfx + "_" + label + "_micro.csv"
        if os.path.exists(mf):
            for r in csv.DictReader(open(mf)):
                if r["M"] == r["N"] == r["K"]:
                    ceil = max(ceil, float(r["gemm_tops_avg"]))
    out = open(pfx + "_report.txt", "w")
    print("microbenchmark ceiling (best square INT8 GEMM avg TOPS): %.1f" % ceil, file=out)
    for label in labels:
        if os.path.exists(pfx + "_" + label + "_avg.csv"):
            analyze(pfx, label, ceil, out); print("", file=out)
    out.close()
    print(open(pfx + "_report.txt").read())
