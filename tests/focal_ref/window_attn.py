r"""window_attn.py - offline windowed / adaptive attention for the OpenNR Diffuser.

Runtime monkeypatch only; nothing in diffusers or the training code is edited.

Attention sequence layout inside every Flux2 block (double and single stream), as built by the processors:
    [ text (512) | target image tokens (N = gh*gw, carry xt + warped history + has in channels) | reference tokens (N) ]
  target ids: (T=0, h, w, 0); reference ids: (T=10, h, w, 0); text ids: (T=0, 0, 0, l).
  History is NOT a separate token set: it is concatenated in the channel dim of the target tokens (260 = 128 xt + 128 hist + 4 has).

Modes (STATE["mode"]):
  full            original dispatch_attention_fn (baseline)
  one_window      one window covering the whole grid (equivalence check)
  window          plain windows (wh, ww) tokens, target + spatially matching reference tokens together, text visible to all
  window_shift    same, windows shifted by (wh//2, ww//2) on odd-numbered attention blocks (non-cyclic, smaller edge windows)
  mixed           block 0 windowed (wh, ww), all later blocks global (full)
  local_global    every image query: its local window (target+ref) + text + pooled global K/V (4x4 merge of target and of ref,
                  pooled BEFORE RoPE, RoPE re-applied at cell centres)
  freq_adaptive   tiles (8x8 tokens) classified by high-frequency energy of the game input (2 classes, threshold = median tile
                  energy of the first frame of the sequence, then fixed): HF tiles -> small full-res window (16x16);
                  LF tiles -> large window (34x60) with 2x2-pooled K/V. Text always visible.
  focal           8x8 query blocks: full-res 24x24 keys, 2x2 pooled ring to 48x48, 4x4 pooled ring to 96x96, 8x8 pooled beyond;
                  non-overlapping, fixed in screen space
Text queries always use full attention over all text + target + reference tokens.
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import math
import numpy as np
import torch
import torch.nn.functional as F

TXT_DEFAULT = 512

STATE = {
    "mode": "full",
    "wh": 34, "ww": 60,
    "pool": 4,             # local_global pooled global merge factor
    "lg_pool": 2,          # freq_adaptive LF large-window pooling factor
    "small": (16, 16),     # freq_adaptive HF window
    "large": (34, 60),     # freq_adaptive LF window
    "tile": 8,
    "gh": None, "gw": None, "txt": None,
    "block": 0,
    "rope": None,          # (cos, sin) for [txt, target, ref], captured by the rope hook
    "cls_map": None,       # freq_adaptive: (gh, gw) int tensor 1 = HF, 0 = LF
    "installed": False,
    "calls": 0,
    "time_attn": False,
    "attn_ms": 0.0,
    "attn_calls_timed": 0,
}

_TF = None
_EMB = None
_ORIG_DISPATCH = None
_ORIG_ROPE = None


# ----------------------------------------------------------------------------- geometry helpers
def partition_1d(n, w, shift=0):
    """Split [0, n) into segments of length w, first boundary at (w - shift) if shift>0 (non-cyclic)."""
    if w >= n and shift == 0:
        return [(0, n)]
    bounds = [0]
    x = (w - shift) if shift > 0 else w
    while x < n:
        if x > bounds[-1]:
            bounds.append(x)
        x += w
    bounds.append(n)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def windows_partition(gh, gw, wh, ww, shift=False):
    """List of (h0, h1, w0, w1) windows covering the grid exactly once."""
    sh = (wh // 2) if shift else 0
    sw = (ww // 2) if shift else 0
    out = []
    for h0, h1 in partition_1d(gh, wh, sh):
        for w0, w1 in partition_1d(gw, ww, sw):
            out.append((h0, h1, w0, w1))
    return out


def centered_window(th0, th1, tw0, tw1, wh, ww, gh, gw):
    """Window of size (wh, ww) centred on the tile, clipped to the grid (shifted inward at borders)."""
    ch = (th0 + th1) / 2.0
    cw = (tw0 + tw1) / 2.0
    h0 = int(round(ch - wh / 2.0)); w0 = int(round(cw - ww / 2.0))
    h0 = max(0, min(h0, gh - wh)); w0 = max(0, min(w0, gw - ww))
    h1 = min(gh, h0 + wh); w1 = min(gw, w0 + ww)
    return h0, h1, w0, w1


def rect_indices(h0, h1, w0, w1, gw):
    hs = torch.arange(h0, h1)
    ws = torch.arange(w0, w1)
    return (hs[:, None] * gw + ws[None, :]).reshape(-1)


def pool_cells(gh, gw, f):
    """Non-overlapping f x f cells (last row/col cell may be smaller). Returns list of (idx tensor, (ch, cw) centre)."""
    cells = []
    for h0 in range(0, gh, f):
        for w0 in range(0, gw, f):
            h1 = min(gh, h0 + f); w1 = min(gw, w0 + f)
            cells.append((rect_indices(h0, h1, w0, w1, gw), ((h0 + h1 - 1) / 2.0, (w0 + w1 - 1) / 2.0), (h0, h1, w0, w1)))
    return cells


# ----------------------------------------------------------------------------- RoPE helpers
def rope_apply(x, cos, sin):
    """Flux real RoPE, interleaved pairs (use_real_unbind_dim=-1). x [..., S, D], cos/sin [S, D]."""
    cos = cos.to(x.device)[None, :, None, :].float()
    sin = sin.to(x.device)[None, :, None, :].float()
    xf = x.float()
    xr, xi = xf.reshape(*xf.shape[:-1], -1, 2).unbind(-1)
    rot = torch.stack([-xi, xr], dim=-1).flatten(-2)
    return (xf * cos + rot * sin).to(x.dtype)


def rope_inverse(xr_, cos, sin):
    """Inverse rotation (rotation by -angle)."""
    return rope_apply(xr_, cos, -sin)


def rope_tables(ids, pos_embed):
    return pos_embed(ids.float())


# ----------------------------------------------------------------------------- core attention
def _sdpa(q, k, v):
    # q,k,v [B, S, H, D] -> SDPA wants [B, H, S, D]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return o.transpose(1, 2)


def _layout(S):
    txt = STATE["txt"]
    gh, gw = STATE["gh"], STATE["gw"]
    N = gh * gw
    assert txt is not None and gh is not None, "window attention: layout not set (call set_layout before forward)"
    assert S == txt + 2 * N, f"window attention: sequence {S} != txt {txt} + 2*N {2 * N}"
    return txt, gh, gw, N


def _gather_groups(groups):
    """groups: list of (q_idx, k_idx). Bucket by (len q, len k) and pad. Returns list of (q_pad, k_pad, q_mask, k_mask, q_orig)."""
    buckets = {}
    for qi, ki in groups:
        buckets.setdefault((int(qi.numel()), int(ki.numel())), []).append((qi, ki))
    return list(buckets.values())


def _run_groups(q, k, v, groups, out, extra_k=None, extra_v=None):
    """q,k,v [B,S,H,D] post-RoPE. groups: list of (query index tensor, key index tensor) into S.
    extra_k/extra_v: optional [B, P, H, D] appended to every group's keys."""
    for bucket in [[g] for g in groups]:  # one window group per SDPA call: bounds memory at 1080p
        qi = torch.stack([g[0] for g in bucket]).to(q.device)
        ki = torch.stack([g[1] for g in bucket]).to(q.device)
        G = qi.shape[0]
        qq = q[:, qi]            # [B, G, Lq, H, D]
        kk = k[:, ki]
        vv = v[:, ki]
        if extra_k is not None:
            ek = extra_k[:, None].expand(-1, G, -1, -1, -1)
            kk = torch.cat([kk, ek], dim=2)
            vv = torch.cat([vv, extra_v[:, None].expand(-1, G, -1, -1, -1)], dim=2)
        B, _, Lq, H, D = qq.shape
        Lk = kk.shape[2]
        qq = qq.reshape(B * G, Lq, H, D)
        kk = kk.reshape(B * G, Lk, H, D)
        vv = vv.reshape(B * G, Lk, H, D)
        oo = _sdpa(qq, kk, vv).reshape(B, G, Lq, H, D).to(out.dtype)
        for g in range(G):
            out[:, qi[g]] = oo[:, g]


def _pooled_tokens(k_pre, v, idx_cells, centers, t_coord, pos_embed):
    """Average pre-RoPE K and raw V over each cell, then apply RoPE to pooled K at the cell centre."""
    kp = torch.stack([k_pre[:, idx.to(k_pre.device)].float().mean(dim=1) for idx, _, _ in idx_cells], dim=1)
    vp = torch.stack([v[:, idx.to(v.device)].float().mean(dim=1) for idx, _, _ in idx_cells], dim=1)
    ids = torch.tensor([[t_coord, ch, cw, 0.0] for ch, cw in centers], dtype=torch.float32)
    cos, sin = rope_tables(ids, pos_embed)
    kp = rope_apply(kp.to(k_pre.dtype), cos, sin)
    return kp, vp.to(v.dtype)


def windowed_attention(q, k, v, k_pre=None):
    """q,k,v [B, S, H, D] post-RoPE; k_pre = keys BEFORE RoPE (needed for pooled variants)."""
    B, S, H, D = q.shape
    txt, gh, gw, N = _layout(S)
    mode = STATE["mode"]
    dev = q.device
    out = torch.empty_like(q)
    txt_idx = torch.arange(0, txt)
    all_idx = torch.arange(0, S)
    tgt_off = txt
    ref_off = txt + N

    # text queries: full attention
    out[:, :txt] = _sdpa(q[:, :txt], k, v)

    blk = STATE["block"]
    groups = []
    extra_k = extra_v = None

    if mode == "one_window":
        wins = [(0, gh, 0, gw)]
    elif mode in ("window", "window_shift", "mixed"):
        if mode == "mixed" and blk > 0:
            out[:, txt:] = _sdpa(q[:, txt:], k, v)
            return out
        shift = (mode == "window_shift") and (blk % 2 == 1)
        wins = windows_partition(gh, gw, STATE["wh"], STATE["ww"], shift)
    elif mode == "local_global":
        wins = None
    elif mode in ("freq_adaptive", "focal"):
        wins = None
    else:
        raise ValueError("unknown mode " + str(mode))

    if wins is not None:
        for (h0, h1, w0, w1) in wins:
            loc = rect_indices(h0, h1, w0, w1, gw)
            qi = torch.cat([loc + tgt_off, loc + ref_off])
            ki = torch.cat([txt_idx, loc + tgt_off, loc + ref_off])
            groups.append((qi, ki))
        _run_groups(q, k, v, groups, out)
        return out

    assert k_pre is not None, "pooled variants need pre-RoPE keys"
    if mode == "focal":
        return _focal_attention(q, k, v, k_pre, out)
    pos_embed = STATE["pos_embed"]

    if mode == "local_global":
        cells = pool_cells(gh, gw, STATE["pool"])
        pt_k, pt_v = _pooled_tokens(k_pre[:, tgt_off:tgt_off + N], v[:, tgt_off:tgt_off + N], cells, [c[1] for c in cells], 0.0, pos_embed)
        pr_k, pr_v = _pooled_tokens(k_pre[:, ref_off:ref_off + N], v[:, ref_off:ref_off + N], cells, [c[1] for c in cells], 10.0, pos_embed)
        extra_k = torch.cat([pt_k, pr_k], dim=1)
        extra_v = torch.cat([pt_v, pr_v], dim=1)
        wh, ww = STATE["wh"], STATE["ww"]
        tile = STATE["tile"]
        cache = {}
        for th0, th1, tw0, tw1 in windows_partition(gh, gw, tile, tile, False):
            win = centered_window(th0, th1, tw0, tw1, wh, ww, gh, gw)
            loc_t = rect_indices(th0, th1, tw0, tw1, gw)
            key = win
            if key not in cache:
                cache[key] = rect_indices(*win, gw)
            loc_w = cache[key]
            qi = torch.cat([loc_t + tgt_off, loc_t + ref_off])
            ki = torch.cat([txt_idx, loc_w + tgt_off, loc_w + ref_off])
            groups.append((qi, ki))
        _run_groups(q, k, v, groups, out, extra_k, extra_v)
        return out

    if mode == "freq_adaptive":
        cls = STATE["cls_map"]
        assert cls is not None, "freq_adaptive needs cls_map"
        tile = STATE["tile"]
        f = STATE["lg_pool"]
        # pooled grid (2x2) for LF keys, computed once
        cells = pool_cells(gh, gw, f)
        pt_k, pt_v = _pooled_tokens(k_pre[:, tgt_off:tgt_off + N], v[:, tgt_off:tgt_off + N], cells, [c[1] for c in cells], 0.0, pos_embed)
        pr_k, pr_v = _pooled_tokens(k_pre[:, ref_off:ref_off + N], v[:, ref_off:ref_off + N], cells, [c[1] for c in cells], 10.0, pos_embed)
        pooled_k = torch.cat([q[:, :txt], pt_k, pr_k], dim=1)   # text full-res + pooled target + pooled ref
        pooled_v = torch.cat([v[:, :txt], pt_v, pr_v], dim=1)
        ncell_w = math.ceil(gw / f)
        hf_groups, lf_groups = [], []
        for th0, th1, tw0, tw1 in windows_partition(gh, gw, tile, tile, False):
            c = int(cls[th0, tw0])
            loc_t = rect_indices(th0, th1, tw0, tw1, gw)
            qi = torch.cat([loc_t + tgt_off, loc_t + ref_off])
            if c == 1:
                win = centered_window(th0, th1, tw0, tw1, STATE["small"][0], STATE["small"][1], gh, gw)
                loc_w = rect_indices(*win, gw)
                ki = torch.cat([txt_idx, loc_w + tgt_off, loc_w + ref_off])
                hf_groups.append((qi, ki))
            else:
                win = centered_window(th0, th1, tw0, tw1, STATE["large"][0], STATE["large"][1], gh, gw)
                sel = []
                for ci, (_, _, (ch0, ch1, cw0, cw1)) in enumerate(cells):
                    if ch0 >= win[0] and ch1 <= win[1] and cw0 >= win[2] and cw1 <= win[3]:
                        sel.append(ci)
                sel = torch.tensor(sel, dtype=torch.long)
                P = len(cells)
                ki = torch.cat([txt_idx, sel + txt, sel + txt + P])
                lf_groups.append((qi, ki))
        if hf_groups:
            _run_groups(q, k, v, hf_groups, out)
        if lf_groups:
            _run_groups(q, pooled_k, pooled_v, lf_groups, out)
        return out
    raise RuntimeError("unreachable")


# ----------------------------------------------------------------------------- focal attention
_FOCAL_CACHE = {}


def focal_plan(gh, gw, txt=TXT_DEFAULT, tile=8, windows=None):
    """Fixed screen-space focal layout. Each image token is represented exactly once per query block.
    A pooled cell that straddles a ring boundary is split so that only tokens in that ring are averaged."""
    windows = tuple(tuple(x) for x in windows) if windows is not None else ((24,24),(48,48),(96,96))
    key = (gh, gw, txt, tile, windows)
    if key in _FOCAL_CACHE:
        return _FOCAL_CACHE[key]
    N = gh * gw
    yy, xx = np.mgrid[0:gh, 0:gw]
    pools = []          # (flat token indices, centre)
    pool_lookup = {}

    def pool_id(f, cell, idx):
        k_ = (f, cell, idx.tobytes())
        if k_ not in pool_lookup:
            pool_lookup[k_] = len(pools)
            cy = float((idx // gw).mean()); cx = float((idx % gw).mean())
            pools.append((idx.astype(np.int64), (cy, cx)))
        return pool_lookup[k_]

    raw_blocks = []
    for th0, th1, tw0, tw1 in windows_partition(gh, gw, tile, tile, False):
        wins = [centered_window(th0, th1, tw0, tw1, s[0], s[1], gh, gw) for s in windows]
        level = np.full((gh, gw), 3, dtype=np.int64)
        for li in (2, 1, 0):
            h0, h1, w0, w1 = wins[li]
            level[h0:h1, w0:w1] = li
        query = np.arange(N).reshape(gh, gw)[th0:th1, tw0:tw1].reshape(-1)
        fine = np.flatnonzero(level.reshape(-1) == 0).astype(np.int64)
        parts = [fine]
        # guard: exact partition is checked below
        used = np.zeros(N, dtype=np.int32)
        used[fine] += 1
        for li, f in ((1, 2), (2, 4), (3, 8)):
            idx = np.flatnonzero(level.reshape(-1) == li).astype(np.int64)
            used[idx] += 1
            if idx.size == 0:
                parts.append(np.zeros(0, dtype=np.int64))
                continue
            cells = (idx // gw // f) * math.ceil(gw / f) + (idx % gw) // f
            cuts = np.flatnonzero(cells[1:] != cells[:-1])  # cells are not necessarily contiguous in raster order
            order = np.argsort(cells, kind="stable")
            idx_s = idx[order]; cells_s = cells[order]
            cuts = np.flatnonzero(cells_s[1:] != cells_s[:-1]) + 1
            starts = np.concatenate([[0], cuts]); ends = np.concatenate([cuts, [len(idx_s)]])
            ids = [pool_id(f, int(cells_s[a]), idx_s[a:b]) for a, b in zip(starts.tolist(), ends.tolist())]
            parts.append(np.asarray(ids, dtype=np.int64))
        assert np.all(used == 1), "focal rings overlap or leave gaps"
        assert np.all(level.reshape(-1)[query] == 0), "query block outside its fine window"
        raw_blocks.append((query, parts))

    P = len(pools)
    blocks = []
    for query, parts in raw_blocks:
        fine, *coarse = parts
        co = np.concatenate(coarse).astype(np.int64)
        base = txt + N + 2 * 0
        # combined key tensor: [original S] + [pooled target P] + [pooled reference P]
        S = txt + 2 * N
        qi = np.concatenate([query + txt, query + txt + N])
        ki = np.concatenate([
            np.arange(txt),
            fine + txt, fine + txt + N,
            co + S, co + S + P,
        ]).astype(np.int64)
        blocks.append(dict(q=torch.from_numpy(qi), k=torch.from_numpy(ki), nq=int(len(query)),
                           levels=[int(len(p)) for p in parts]))

    src, dst, counts = [], [], []
    for i, (idx, _) in enumerate(pools):
        src.append(idx)
        dst.append(np.full(len(idx), i, dtype=np.int64))
        counts.append(len(idx))
    if P:
        src = np.concatenate(src); dst = np.concatenate(dst)
    else:
        src = np.zeros(0, np.int64); dst = np.zeros(0, np.int64)
    plan = dict(blocks=blocks, P=P,
                src=torch.from_numpy(src), dst=torch.from_numpy(dst),
                inv=torch.tensor([1.0 / c for c in counts], dtype=torch.float32).reshape(1, P, 1, 1),
                centers=[c for _, c in pools], rope={})
    _FOCAL_CACHE[key] = plan
    return plan


def focal_stats(gh, gw, txt=TXT_DEFAULT, wh=24, ww=24, pool=4, tile=8, windows=None):
    N = gh * gw
    S = txt + 2 * N
    plan = focal_plan(gh, gw, txt, tile, windows)
    P = len(pool_cells(gh, gw, pool))
    res = {}
    for name in ("local24_global", "focal"):
        counts, weights, levels = [], [], []
        if name == "focal":
            for b in plan["blocks"]:
                counts.append(int(b["k"].numel())); weights.append(b["nq"]); levels.append(b["levels"])
        else:
            for th0, th1, tw0, tw1 in windows_partition(gh, gw, tile, tile, False):
                h0, h1, w0, w1 = centered_window(th0, th1, tw0, tw1, wh, ww, gh, gw)
                counts.append(txt + 2 * (h1 - h0) * (w1 - w0) + 2 * P)
                weights.append((th1 - th0) * (tw1 - tw0))
        c = np.asarray(counts, dtype=np.float64); w = np.asarray(weights, dtype=np.float64)
        avg = float((c * w).sum() / w.sum())
        d = dict(keys_mean=round(avg, 1), keys_min=int(c.min()), keys_max=int(c.max()), full_keys=S,
                 image_fraction=round(avg / S, 4),
                 total_fraction=round(float((txt * S + 2 * (c * w).sum()) / (S * S)), 4))
        if name == "focal":
            lv = (np.asarray(levels, dtype=np.float64) * w[:, None]).sum(0) / w.sum()
            d["levels_per_stream"] = {n: round(float(x), 1) for n, x in zip(("1x1", "2x2", "4x4", "8x8"), lv)}
        res[name] = d
    return res


def _focal_attention(q, k, v, k_pre, out):
    B, S, H, D = q.shape
    txt, gh, gw, N = _layout(S)
    plan = focal_plan(gh, gw, txt, STATE["tile"], STATE.get("focal_windows"))
    dev = q.device
    P = plan["P"]
    pos_embed = STATE["pos_embed"]
    ks = [k]; vs = [v]
    if P:
        src = plan["src"].to(dev); dst = plan["dst"].to(dev); inv = plan["inv"].to(dev)
        for stream, (off, t_coord) in enumerate(((txt, 0.0), (txt + N, 10.0))):
            kp = k_pre[:, off:off + N]
            vv = v[:, off:off + N]
            pk = torch.zeros((B, P, H, D), device=dev, dtype=torch.float32)
            pv = torch.zeros((B, P, H, D), device=dev, dtype=torch.float32)
            pk = pk.index_add(1, dst, kp.index_select(1, src).float()) * inv
            pv = pv.index_add(1, dst, vv.index_select(1, src).float()) * inv
            # RoPE table depends on this module; cache only under inference is unnecessary, compute per call.
            ids = torch.tensor([[t_coord, ch, cw, 0.0] for ch, cw in plan["centers"]], dtype=torch.float32)
            ck = (stream, id(pos_embed))
            if ck not in plan["rope"]:
                with torch.no_grad():
                    plan["rope"][ck] = rope_tables(ids, pos_embed)
            cos, sin = plan["rope"][ck]
            ks.append(rope_apply(pk.to(k_pre.dtype), cos, sin).to(k.dtype))
            vs.append(pv.to(v.dtype))
    kk = torch.cat(ks, dim=1) if P else k
    vv = torch.cat(vs, dim=1) if P else v
    groups = [(b["q"], b["k"]) for b in plan["blocks"]]
    _run_groups(q, kk, vv, groups, out)
    return out


# ----------------------------------------------------------------------------- installation
def set_layout(gh, gw, txt=TXT_DEFAULT):
    STATE["gh"], STATE["gw"], STATE["txt"] = int(gh), int(gw), int(txt)


def set_mode(mode, **kw):
    STATE["mode"] = mode
    for k_, v_ in kw.items():
        STATE[k_] = v_


def install(model):
    """Patch dispatch + RoPE capture + block counting. Idempotent."""
    global _TF, _EMB, _ORIG_DISPATCH, _ORIG_ROPE
    import diffusers.models.transformers.transformer_flux2 as TF
    import diffusers.models.embeddings as EMB
    _TF, _EMB = TF, EMB
    if STATE["installed"]:  # still wrap THIS model forward so the block counter resets per forward
        _wrap_forward(model)
        return
    _ORIG_DISPATCH = TF.dispatch_attention_fn
    _ORIG_ROPE = TF.apply_rotary_emb
    STATE["pos_embed"] = model.pos_embed

    def rope_hook(x, freqs_cis, *a, **kw):
        res = _ORIG_ROPE(x, freqs_cis, *a, **kw)
        if STATE["mode"] in ("local_global", "freq_adaptive", "focal") and isinstance(freqs_cis, tuple):
            STATE["rope"] = freqs_cis
            STATE["pre_rope_k"] = None
            rope_hook.last_in = x
        return res

    def dispatch_hook(query, key, value, attn_mask=None, **kw):
        mode = STATE["mode"]
        if mode == "full" or attn_mask is not None:
            return _ORIG_DISPATCH(query, key, value, attn_mask=attn_mask, **kw)
        STATE["calls"] += 1
        k_pre = None
        if mode in ("local_global", "freq_adaptive", "focal"):
            cos, sin = STATE["rope"]
            k_pre = rope_inverse(key, cos.to(key.device), sin.to(key.device))
        out = windowed_attention(query, key, value, k_pre)
        STATE["block"] += 1
        return out

    _wrap_forward(model)
    TF.apply_rotary_emb = rope_hook
    TF.dispatch_attention_fn = dispatch_hook
    STATE["installed"] = True


def _wrap_forward(model):
    if getattr(model, "_window_attn_wrapped", False):
        return
    # block counter reset at each transformer forward
    orig_forward = model.forward

    def fwd(*a, **kw):
        STATE["block"] = 0
        return orig_forward(*a, **kw)

    model.forward = fwd
    model._window_attn_wrapped = True


def uninstall():
    if STATE["installed"]:
        _TF.dispatch_attention_fn = _ORIG_DISPATCH
        _TF.apply_rotary_emb = _ORIG_ROPE
        STATE["installed"] = False


# ----------------------------------------------------------------------------- frequency classification
def tile_hf_energy(img_chw, gh, gw, tile=8):
    """img_chw float [0,1] at the model input resolution (padded). Returns (gh, gw) energy map, constant per tile.
    Energy = mean |Laplacian| of luminance inside each tile (tile x tile tokens, 16 px per token)."""
    import cv2
    x = np.asarray(img_chw, dtype=np.float32)
    lum = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]
    lap = np.abs(cv2.Laplacian(lum, cv2.CV_32F, ksize=3))
    H, W = lum.shape
    out = np.zeros((gh, gw), dtype=np.float32)
    for th0 in range(0, gh, tile):
        for tw0 in range(0, gw, tile):
            th1 = min(gh, th0 + tile); tw1 = min(gw, tw0 + tile)
            y0 = int(round(th0 * H / gh)); y1 = int(round(th1 * H / gh))
            x0 = int(round(tw0 * W / gw)); x1 = int(round(tw1 * W / gw))
            out[th0:th1, tw0:tw1] = float(lap[y0:y1, x0:x1].mean())
    return out


def classify_tiles(energy, threshold):
    return (energy >= threshold).astype(np.int64)


def tile_threshold(energy, tile=8):
    vals = energy[::tile, ::tile]
    return float(np.median(vals))


# ----------------------------------------------------------------------------- theoretical cost
def theoretical_pairs(mode, gh, gw, txt=TXT_DEFAULT, wh=34, ww=60, shift_block=False, pool=4, tile=8,
                      small=(16, 16), large=(34, 60), lg_pool=2, hf_share=0.5):
    """Attention query-key pairs for ONE attention block (sum over queries of keys attended), and ratio to full."""
    N = gh * gw
    S = txt + 2 * N
    full = S * S
    text_q = txt * S
    pairs = text_q
    if mode == "full":
        pairs = full
    elif mode == "one_window":
        for (h0, h1, w0, w1) in [(0, gh, 0, gw)]:
            n = (h1 - h0) * (w1 - w0)
            pairs += 2 * n * (txt + 2 * n)
    elif mode in ("window", "window_shift", "mixed"):
        for (h0, h1, w0, w1) in windows_partition(gh, gw, wh, ww, shift_block and mode == "window_shift"):
            n = (h1 - h0) * (w1 - w0)
            pairs += 2 * n * (txt + 2 * n)
    elif mode == "local_global":
        P = len(pool_cells(gh, gw, pool))
        cache = {}
        for th0, th1, tw0, tw1 in windows_partition(gh, gw, tile, tile, False):
            win = centered_window(th0, th1, tw0, tw1, wh, ww, gh, gw)
            if win not in cache:
                cache[win] = (win[1] - win[0]) * (win[3] - win[2])
            nt = (th1 - th0) * (tw1 - tw0)
            pairs += 2 * nt * (txt + 2 * cache[win] + 2 * P)
    elif mode == "focal":
        plan = focal_plan(gh, gw, txt, tile, STATE.get("focal_windows"))
        pairs += sum(2 * b["nq"] * int(b["k"].numel()) for b in plan["blocks"])
    elif mode == "freq_adaptive":
        f = lg_pool
        cells = pool_cells(gh, gw, f)
        for th0, th1, tw0, tw1 in windows_partition(gh, gw, tile, tile, False):
            nt = (th1 - th0) * (tw1 - tw0)
            win = centered_window(th0, th1, tw0, tw1, small[0], small[1], gh, gw)
            n_hf = (win[1] - win[0]) * (win[3] - win[2])
            winl = centered_window(th0, th1, tw0, tw1, large[0], large[1], gh, gw)
            n_lf = sum(1 for _, _, (a0, a1, b0, b1) in cells if a0 >= winl[0] and a1 <= winl[1] and b0 >= winl[2] and b1 <= winl[3])
            pairs += hf_share * 2 * nt * (txt + 2 * n_hf) + (1 - hf_share) * 2 * nt * (txt + 2 * n_lf)
    return pairs, full, pairs / full
