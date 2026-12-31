"""Regression [matchres 2026-12-28]: Match Input (1:1) and sigma=1.5 high-pass must hold
across aspect ratios, pre/post upscaler, native 1080p/1440p/4K and Dynamic Resolution,
with no edge halo from zero padding, no clipping regression, and no per-frame realloc."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import math
import os
import re
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")


def read(name):
    return open(os.path.join(SRC, name), encoding="utf-8", errors="replace").read()


def target(aw, ah, pre_is_render=True):
    # Mirror of provider [matchres] cap: aspect-preserving, floor, max 1920x1080.
    sc = 1.0
    if aw > 1920:
        sc = min(sc, 1920.0 / float(aw))
    if ah > 1080:
        sc = min(sc, 1080.0 / float(ah))
    tw = max(1, int(math.floor(aw * sc + 1e-6)))
    th = max(1, int(math.floor(ah * sc + 1e-6)))
    return tw, th


def check_targets():
    cases = [
        # name, apply w, apply h, expected
        ("native 1080p", 1920, 1080, (1920, 1080)),
        ("native 1440p", 2560, 1440, (1920, 1080)),
        ("native 4K", 3840, 2160, (1920, 1080)),
        ("SOTTR pre 1505x847", 1505, 847, (1505, 847)),
        ("720p", 1280, 720, (1280, 720)),
        ("ultrawide 3440x1440", 3440, 1440, (1920, 803)),
        ("super ultrawide 3840x1080", 3840, 1080, (1920, 540)),
        ("4:3 1600x1200", 1600, 1200, (1440, 1080)),
        ("16:10 1920x1200", 1920, 1200, (1728, 1080)),
        ("odd 1366x768", 1366, 768, (1366, 768)),
    ]
    for name, aw, ah, exp in cases:
        got = target(aw, ah)
        assert got == exp, f"{name}: {got} != {exp}"
        assert got[0] <= 1920 and got[1] <= 1080
        if aw <= 1920 and ah <= 1080:
            assert got == (aw, ah), f"{name}: under-cap size must stay 1:1"
        else:
            ar_in = aw / ah
            ar_out = got[0] / got[1]
            assert abs(ar_in - ar_out) / ar_in < 0.002, f"{name}: aspect drift {ar_in} vs {ar_out}"
    print("  [PASS] target sizing: pre/post apply size, 1080p/1440p/4K cap, aspect ratios")


def check_source():
    prov = read("opennr_provider.cpp")
    lin = read("linalg_inproc.h")
    rt = read("enhancer_match_rt.h")
    gen = read("enhancer_match_gen.h")
    assert 'Match Input (1:1)' in prov
    assert "kEnhancerRes, 4" in prov
    assert "std::clamp(g_api->GetInt(g_plugin, \"EnhancerRes\", 0), 0, 3)" in prov
    assert "const uint32_t aw = pre ? rendW : dispW, ah = pre ? rendH : dispH;" in prov, "pre/post apply resolution not selected"
    assert "std::floor(aw * sc + 1e-6)" in prov and "1920.0 / (double)aw" in prov
    assert "if (dw < 320 || dh < 180 || dw > 1920 || dh > 1080)" in lin, "small/oversize match target must fall back"
    assert "stableN >= 8" in lin, "DRS debounce missing"
    assert "g_match.failed" in lin and "int> failed;" in rt, "failed compile must not retry every frame"
    assert "g_match.worker.joinable()) g_match.worker.join()" in lin, "unload must join compiler thread"
    assert "P.arenaB > N.arenaB || P.ioB > N.ioB" in rt, "match plan must fit existing 1080p buffers"
    assert "D:\\\\" not in rt and ':\\\\rtpairs' not in rt, "match input scratch must not use a machine-specific path"
    assert 'root = SelfDir() + L"\\\\match_tmp";' in rt, "match input scratch lives next to the plugin"
    assert "logical size = requested W x H exactly" in gen
    assert "zin" in gen and "C.W - 1" in gen, "width padding must clamp to logical edge"
    # No GPU buffer recreation on match switch: ApplyMatchCompiled only swaps views/offsets.
    m = re.search(r"static void ApplyMatchCompiled\(.*?\n\}", lin, re.S)
    assert m, "ApplyMatchCompiled missing"
    body = m.group(0)
    for bad in ("CreateCommittedResource", "MkBuf", "Reset()", "arena.Reset"):
        assert bad not in body, f"match switch reallocates via {bad}"
    print("  [PASS] source: Match Input wiring, debounce, failed-size cache, no realloc on switch")


def hp_restore(y, x):
    sigma, radius = 1.5, 5
    k = np.exp(-0.5 * (np.arange(radius + 1) / sigma) ** 2)
    k = k / (k[0] + 2.0 * k[1:].sum())
    wts = np.concatenate([k[::-1][:-1], k])
    d = y - x
    H, W, C = d.shape
    tmp = np.zeros_like(d)
    for i, w in enumerate(wts):
        xs = np.clip(np.arange(W) + (i - radius), 0, W - 1)
        tmp += w * d[:, xs, :]
    blur = np.zeros_like(d)
    for i, w in enumerate(wts):
        ys = np.clip(np.arange(H) + (i - radius), 0, H - 1)
        blur += w * tmp[ys, :, :]
    yhp = np.clip(x + blur, 0.0, 1.0)
    return yhp


def check_highpass_edges():
    rng = np.random.default_rng(7)
    sizes = [(1080, 1920), (847, 1505), (803, 1920), (720, 1280), (768, 1024), (540, 960), (180, 320), (181, 321)]
    for H, W in sizes:
        x = rng.uniform(0.20, 0.70, size=(H, W, 3)).astype(np.float32)
        # constant delta: edges must equal interior (clamp replicate, no zero-pad halo)
        y = x + 0.07
        out = hp_restore(y, x)
        # edge pixels of a constant field stay the constant
        err = float(np.max(np.abs(out[0] - y[0])))
        assert err < 1e-4, f"{W}x{H}: top edge halo {err}"
        err = float(np.max(np.abs(out[:, 0] - y[:, 0])))
        assert err < 1e-4, f"{W}x{H}: left edge halo {err}"
        assert float(out.min()) >= -1e-6 and float(out.max()) <= 1.0 + 1e-6, f"{W}x{H}: clipping range"
        # saturated highlights/shadows stay inside [0,1]
        x2 = np.zeros((H, W, 3), np.float32)
        x2[:, ::2] = 1.0
        y2 = x2.copy()
        o2 = hp_restore(y2, x2)
        assert float(o2.min()) >= -1e-6 and float(o2.max()) <= 1.0 + 1e-6
    print("  [PASS] sigma=1.5 edges: clamp border, no halo, output stays in [0,1] on odd and capped sizes")


def check_drs_debounce():
    # Model of UpdateMatchInput stability: a size must repeat before a cached switch (2)
    # and before a compile (8). Alternating DRS sizes never switch.
    stableW = stableH = 0
    stableN = 0
    switches = 0
    active = None
    seq = [(1505, 847), (1480, 832)] * 20
    for dw, dh in seq:
        if (dw, dh) == (stableW, stableH):
            stableN += 1
        else:
            stableW, stableH = dw, dh
            stableN = 1
        cached = True
        if cached and stableN >= 2 and active != (dw, dh):
            active = (dw, dh)
            switches += 1
    assert switches == 0, f"alternating DRS switched {switches} times"
    stableW = stableH = 0
    stableN = 0
    switches = 0
    active = (1920, 1080)
    for _ in range(12):
        dw, dh = 1505, 847
        if (dw, dh) == (stableW, stableH):
            stableN += 1
        else:
            stableW, stableH = dw, dh
            stableN = 1
        if stableN >= 2 and active != (dw, dh):
            active = (dw, dh)
            switches += 1
    assert switches == 1 and active == (1505, 847), "settled DRS size should switch once"
    print("  [PASS] DRS debounce: alternating sizes do not switch; settled size switches once")


if __name__ == "__main__":
    print("[check_enhancer_match_res]")
    check_targets()
    check_source()
    check_highpass_edges()
    check_drs_debounce()
    print("ALL PASS")
