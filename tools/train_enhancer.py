#!/usr/bin/env python3
r"""train_enhancer.py - train, fine-tune and export the OpenNR Enhancer.

The OpenNR Enhancer is a temporal neural lighting / GI enhancer:
  * a 5-level convolutional U-Net (channels 16/32/48/64/96, about 627k parameters) that predicts a
    per-channel gain and bias for the current frame, plus a temporal blend with the motion-warped
    previous enhancer output;
  * a 1/8-resolution 9-channel voxel GI probe injected at 1/8 resolution;
  * a small coloured-bounce gate (3,937 parameters) that adds voxel bounce colour on top.

Inputs per frame (display domain, sRGB 0..1):
  rgb      current raster frame, (B,3,H,W)
  gdepth   log-linearized depth, (B,1,H,W)
  vox      optional voxel GI probe at 1/8 resolution, (B,9,H/8,W/8); zeros when missing
  prev     optional (history_warped, has_history): previous enhancer output warped to the current
           frame with the game motion vectors, and a validity mask in {0,1}

Checkpoint format (same as the released OpenNR Enhancer v1 .pt):
  {"net": state_dict, "cfg": {...}, "step": int, ...}
  state_dict keys are "base.<layer>" for the U-Net and "vox_rgb_gate.<n>" for the bounce gate.

Runtime export (.linalg package, placed in models/ without recompiling OpenNR.dll):
  weights.bin        U-Net weights in the GPU buffer layout (FP16 conv tiles, FP32 others)
  vox_rgb_gate.bin   "VRG1" header + 3,937 FP32 gate weights
  plan_linalg.txt, plan_plain.txt, io_layout.txt, cso/, cso_cs62/   copied from a template package
  <name>.linalg      descriptor

Examples:
  python tools/train_enhancer.py --data dataset --out runs/enhancer --steps 4000
  python tools/train_enhancer.py --data dataset --out runs/ft --finetune opennr_enhancer_v1.pt --lr 5e-5
  python tools/train_enhancer.py --export-only --ckpt runs/ft/ckpt_last.pt --out export/my_enhancer --name my_enhancer --template models/linalg/opennr_enhancer_v1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG_V1 = {"arch": "mul22", "ch": [16, 32, 48, 64, 96], "k": 13, "mlp": 4, "nblk": 2, "dp": 0.05,
          "vox": True, "rays": False, "use_albedo": True, "bmax": 1.0, "nscale": 600.0, "vox_ch": 9}
LWT = (0.2126, 0.7152, 0.0722)
GATE_PARAMS = 3937
WEIGHTS_BYTES = 1406684
GATE_BYTES = 16 + GATE_PARAMS * 4
V1_BLEND_SCALE = 0.4617418944835663  # blend_scale baked into the released v1 head shader


# ----------------------------------------------------------------------------------------------
# Architecture
# ----------------------------------------------------------------------------------------------
def zconv(ci, co, k=1):
    c = nn.Conv2d(ci, co, k, padding=k // 2)
    nn.init.zeros_(c.weight)
    nn.init.zeros_(c.bias)
    return c


def _stochastic_depth(y, p, training):
    if not training or p <= 0:
        return y
    keep = (torch.rand(y.shape[0], *([1] * (y.dim() - 1)), device=y.device) > p).to(y.dtype) / (1 - p)
    return y * keep


class CA(nn.Sequential):
    def __init__(s, ci, co, st=1, k=3):
        super().__init__(nn.Conv2d(ci, co, k, st, k // 2), nn.GELU())


class ResA(nn.Module):
    def __init__(s, c, dp=0.0):
        super().__init__()
        s.a = nn.Conv2d(c, c, 3, 1, 1)
        s.b = zconv(c, c, 3)
        s.dp = dp

    def forward(s, x):
        return x + _stochastic_depth(s.b(F.gelu(s.a(x))), s.dp, s.training)


class ChanLN(nn.Module):
    """LayerNorm over channels of an NCHW tensor."""
    def __init__(s, c, eps=1e-5):
        super().__init__()
        s.w = nn.Parameter(torch.ones(1, c, 1, 1))
        s.b = nn.Parameter(torch.zeros(1, c, 1, 1))
        s.eps = eps

    def forward(s, x):
        xf = x.float()
        u = xf.mean(1, keepdim=True)
        d = xf - u
        v = (d * d).mean(1, keepdim=True)
        return (d * torch.rsqrt(v + s.eps)).to(x.dtype) * s.w + s.b


class ConvNeXt(nn.Module):
    def __init__(s, c, k=13, mlp=4, dp=0.0):
        super().__init__()
        s.dw = nn.Conv2d(c, c, k, 1, k // 2, groups=c)
        s.ln = ChanLN(c)
        s.p1 = nn.Conv2d(c, mlp * c, 1)
        s.p2 = zconv(mlp * c, c, 1)
        s.dp = dp

    def forward(s, x):
        return x + _stochastic_depth(s.p2(F.gelu(s.p1(s.ln(s.dw(x))))), s.dp, s.training)


def depth_normals_s(z, scale=600.0):
    k = torch.tensor([1., 4., 6., 4., 1.], device=z.device, dtype=z.dtype)
    k = ((k[:, None] * k[None]) / 256.0)[None, None]
    zb = F.conv2d(F.pad(z, (2, 2, 2, 2), mode="replicate"), k)
    zp = F.pad(zb, (1, 1, 1, 1), mode="replicate")
    gx = (zp[:, :, 1:-1, 2:] - zp[:, :, 1:-1, :-2]) * 0.5
    gy = (zp[:, :, 2:, 1:-1] - zp[:, :, :-2, 1:-1]) * 0.5
    n = torch.cat([-gx * scale, -gy * scale, torch.ones_like(gx)], 1)
    n = n * torch.rsqrt((n * n).sum(1, keepdim=True))
    return n * 0.5 + 0.5


class EnhancerUNet(nn.Module):
    """Temporal U-Net of the OpenNR Enhancer (history input on the stem, blend head, voxel probe)."""
    def __init__(s, ch=(16, 32, 48, 64, 96), k=13, mlp=4, nblk=2, dp=0.05, vox=True,
                 use_albedo=True, bmax=1.0, nscale=600.0):
        super().__init__()
        c0, c1, c2, c3, c4 = ch
        s.vox = bool(vox)
        s.use_albedo = bool(use_albedo)
        s.PAD = 16
        s.bmax = float(bmax)
        s.nscale = float(nscale)
        cin = 4 + 2 + 3 + (4 if use_albedo else 0)          # rgb, z, gx, gy, normals(3), [albedo 3 + flag]
        s.E0 = nn.Sequential(CA(cin, c0), CA(c0, c0))
        s.E1 = nn.Sequential(CA(c0, c1, 2), ResA(c1, dp))
        s.E2 = nn.Sequential(CA(c1, c2, 2), ResA(c2, dp))
        s.E3 = nn.Sequential(CA(c2, c3, 2), ResA(c3, dp))
        if s.vox:
            s.aux = nn.Sequential(nn.Conv2d(7, 32, 1), nn.GELU(), nn.Conv2d(32, 32, 1), nn.GELU())
            s.ae3 = zconv(32, c3, 1)
            s.ad3 = zconv(32, c3, 1)
        s.down4 = CA(c3, c4, 2)
        s.B = nn.Sequential(*[ConvNeXt(c4, k, mlp, dp) for _ in range(nblk)])
        s.gctx = nn.Sequential(nn.Linear(c4, c4 // 2), nn.GELU(), nn.Linear(c4 // 2, c4))
        nn.init.zeros_(s.gctx[2].weight); nn.init.zeros_(s.gctx[2].bias)
        CD = 64
        s.cemb = nn.Sequential(nn.Linear(3, CD), nn.GELU(), nn.Linear(CD, CD))
        s.fg = nn.Linear(CD, c4)
        s.fb = nn.Linear(CD, c4)
        for l in (s.fg, s.fb):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        nn.init.ones_(s.fg.bias)
        s.p3 = nn.Conv2d(c4, c3, 1); s.D3 = ResA(c3, dp)
        s.p2 = nn.Conv2d(c3, c2, 1); s.D2 = ResA(c2, dp)
        s.p1 = nn.Conv2d(c2, c1, 1); s.D1 = ResA(c1, dp)
        s.p0 = nn.Conv2d(c1, c0, 1); s.D0 = ResA(c0, dp)
        s.head = zconv(c0, 6, 3)
        s.register_buffer("lw", torch.tensor(LWT).view(1, 3, 1, 1), persistent=False)
        s.cat1 = CA(2 * c1, c1)
        s.cat0 = CA(2 * c0, c0)
        # temporal history: 3 extra stem channels, blend head, learned blend scale
        c = s.E0[0][0]
        s.cin0 = c.in_channels
        nc = nn.Conv2d(c.in_channels + 3, c.out_channels, c.kernel_size, c.stride, c.padding)
        with torch.no_grad():
            nc.weight.zero_()
            nc.weight[:, :c.in_channels] = c.weight
            nc.bias.copy_(c.bias)
        s.E0[0][0] = nc
        s.bhead = zconv(s.p0.out_channels, 1, 3)
        s.blend_scale = nn.Parameter(torch.zeros(()))
        s._hin = None
        s._logit = None

    def core(s, x, z, al, af_map, strength, shadow, af, vox8):
        f = s.features(x, z, al, af_map, strength, shadow, af, vox8)
        gb = s.head(f)
        s._logit = s.bhead(f)
        return gb[:, :3], gb[:, 3:]

    def features(s, x, z, al, af_map, strength, shadow, af, vox8):
        B, _, Hp, Wp = x.shape
        h = s._hin
        if h is None:
            h = x
        else:
            h = h.to(x.dtype)
            if h.shape[2:] != x.shape[2:]:
                h = F.pad(h, (0, Wp - h.shape[3], 0, Hp - h.shape[2]), mode="replicate")
        zp = F.pad(z, (1, 1, 1, 1), mode="replicate")
        gx = torch.tanh((zp[:, :, 1:-1, 2:] - zp[:, :, 1:-1, :-2]) * 30.0)
        gy = torch.tanh((zp[:, :, 2:, 1:-1] - zp[:, :, :-2, 1:-1]) * 30.0)
        parts = [x, z, gx, gy, depth_normals_s(z, s.nscale)]
        if s.use_albedo:
            parts += [al, af_map]
        parts.append(h)
        f0 = s.E0(torch.cat(parts, 1)); f1 = s.E1(f0); f2 = s.E2(f1); f3 = s.E3(f2)
        a = None
        if s.vox:
            E = vox8[:, :3].clamp(0, 1e4)
            a = s.aux(torch.cat([E / (1 + E), vox8[:, 3:]], 1).to(f3.dtype))
            f3 = f3 + s.ae3(a)
        f4 = s.B(s.down4(f3))
        f4 = f4 + s.gctx(f4.mean((2, 3)))[:, :, None, None]
        hh = s.cemb(torch.stack([strength, shadow, af], 1).to(f4.dtype))
        f4 = f4 * s.fg(hh)[:, :, None, None] + s.fb(hh)[:, :, None, None]
        up = lambda t, ref: F.interpolate(t, size=(int(ref.shape[2]), int(ref.shape[3])), mode="bilinear", align_corners=False)
        y = up(s.p3(f4), f3) + f3
        if a is not None:
            y = y + s.ad3(a)
        y = s.D3(y)
        y = s.D2(up(s.p2(y), f2) + f2)
        y = s.D1(s.cat1(torch.cat([up(s.p1(y), f1), f1], 1)))
        return s.D0(s.cat0(torch.cat([up(s.p0(y), f0), f0], 1)))

    def forward(s, rgb, gdepth, albedo=None, strength=None, shadow=None, rays=None, vox=None, hist=None, return_ao=False, prev=None):
        B, _, H, W = rgb.shape
        P = s.PAD
        ph = (P - H % P) % P
        pw = (P - W % P) % P
        pad = (lambda t: F.pad(t, (0, pw, 0, ph), mode="replicate")) if (ph or pw) else (lambda t: t)
        dt = rgb.dtype
        af = torch.zeros(B, device=rgb.device, dtype=dt) if albedo is None else (albedo.flatten(1).abs().amax(1) > 0).to(dt)
        if strength is None:
            strength = torch.ones(B, device=rgb.device, dtype=dt)
        if shadow is None:
            shadow = torch.zeros(B, device=rgb.device, dtype=dt)
        x = pad(rgb); z = pad(gdepth.to(dt))
        Hp, Wp = x.shape[2], x.shape[3]
        al = x.new_zeros(B, 3, Hp, Wp) if albedo is None else pad(albedo.to(dt))
        af_map = af[:, None, None, None].expand(B, 1, Hp, Wp)
        v8 = None
        if s.vox:
            h8, w8 = Hp // 8, Wp // 8
            if vox is None:
                v8 = x.new_zeros(B, 9, h8, w8)
            else:
                vv = pad(vox.to(dt)) if vox.shape[2:] == rgb.shape[2:] else vox.to(dt)
                v8 = vv if tuple(vv.shape[2:]) == (h8, w8) else F.interpolate(vv, size=(h8, w8), mode="bilinear", align_corners=False)
                v8 = torch.nan_to_num(v8.float(), 0.0, 1e4, -1e4).to(dt)
        if prev is None:
            s._hin = None; hw = None; has = None
        else:
            hw, has = prev
            hw = hw.to(rgb.dtype); has = has.to(rgb.dtype)
            s._hin = torch.where(has > 0.5, hw, rgb)
        try:
            g, b = s.core(x, z, al, af_map, strength.to(dt), shadow.to(dt), af, v8)
        finally:
            s._hin = None
        sv = strength.float()[:, None, None, None]
        g = g.float().clamp(-3.0, 1.0) * sv
        bb = (s.bmax * torch.tanh(b.float()) * sv) if s.bmax > 0 else torch.zeros_like(g)
        out = (x.float() * torch.exp(g) + bb)[:, :, :H, :W]
        lg = s._logit[:, :, :H, :W].float()
        s._logit = None
        if hw is None:
            disp = out
        else:
            w = (torch.sigmoid(lg) * s.blend_scale.float()).clamp(0, 1) * has.float()
            disp = out + w * (hw.float() - out)
        if return_ao:
            gl = (g * s.lw).sum(1, keepdim=True)
            ao = torch.exp(gl.clamp(max=0.0))
            gi = x.float() * torch.exp(g - gl.clamp(max=0.0)) + bb
            return disp, ao[:, :, :H, :W], gi[:, :, :H, :W]
        return disp


class OpenNREnhancer(nn.Module):
    """OpenNR Enhancer = temporal U-Net + direct voxel RGB bounce gate."""
    def __init__(s, cfg=None):
        super().__init__()
        cfg = dict(CFG_V1 if cfg is None else cfg)
        base = EnhancerUNet(ch=tuple(cfg.get("ch", (16, 32, 48, 64, 96))), k=int(cfg.get("k", 13)),
                            mlp=int(cfg.get("mlp", 4)), nblk=int(cfg.get("nblk", 2)), dp=float(cfg.get("dp", 0.05)),
                            vox=bool(cfg.get("vox", True)), use_albedo=bool(cfg.get("use_albedo", True)),
                            bmax=float(cfg.get("bmax", 1.0)), nscale=float(cfg.get("nscale", 600.0)))
        if int(cfg.get("vox_ch", 9)) > 7:
            c = base.aux[0]
            nc = int(cfg.get("vox_ch", 9))
            if c.in_channels < nc:
                nc_ = nn.Conv2d(nc, c.out_channels, 1)
                with torch.no_grad():
                    nc_.weight.zero_()
                    nc_.weight[:, :c.in_channels] = c.weight
                    nc_.bias.copy_(c.bias)
                base.aux[0] = nc_
        s.base = base
        # 11-ch gate input: x_lum, depth, dx(depth), dy(depth), voxel channels 3..8, log1p(voxel luminance)
        s.vox_rgb_gate = nn.Sequential(
            nn.Conv2d(11, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.zeros_(s.vox_rgb_gate[-1].weight)
        nn.init.constant_(s.vox_rgb_gate[-1].bias, -1.5)
        s.register_buffer("_lw", torch.tensor(LWT).view(1, 3, 1, 1), persistent=False)

    def forward(s, rgb, gdepth, albedo=None, strength=None, shadow=None, rays=None, vox=None, hist=None, return_ao=False, prev=None):
        # The base network receives the geometric voxel channels only; bounce colour goes through the gate.
        v_base = None
        if vox is not None:
            v_base = vox.clone()
            v_base[:, :3] = 0.0
        y_base = s.base(rgb, gdepth, albedo, strength, shadow, rays, v_base, hist, return_ao, prev)
        if vox is None:
            return y_base
        H, W = rgb.shape[2], rgb.shape[3]
        lw = s._lw.to(device=rgb.device, dtype=torch.float32)
        v = torch.nan_to_num(vox.float(), 0.0, 1e4, -1e4)
        E_lin = torch.expm1(v[:, :3].clamp(0.0, 5.0)).clamp(min=0.0)
        E_lum = (E_lin * lw).sum(1, keepdim=True)
        E_col_8 = E_lin / (1.0 + 0.35 * E_lum)
        log_Elum_8 = torch.log1p(E_lum)
        E_col = F.interpolate(E_col_8, size=(H, W), mode="bilinear", align_corners=False)
        v_geom = F.interpolate(torch.cat([v[:, 3:9], log_Elum_8], dim=1), size=(H, W), mode="bilinear", align_corners=False)
        x_f = rgb.float().clamp(0.0, 1.0)
        x_lum = (x_f * lw).sum(1, keepdim=True)
        d_f = gdepth.float()
        dp = F.pad(d_f, (1, 1, 1, 1), mode="replicate")
        gx = torch.tanh((dp[:, :, 1:-1, 2:] - dp[:, :, 1:-1, :-2]) * 30.0)
        gy = torch.tanh((dp[:, :, 2:, 1:-1] - dp[:, :, :-2, 1:-1]) * 30.0)
        gate_in = torch.cat([x_lum, d_f, gx, gy, v_geom], dim=1)
        g = F.softplus(s.vox_rgb_gate(gate_in.to(s.vox_rgb_gate[0].weight.dtype)).float())
        if strength is not None:
            g = g * strength.float().view(-1, 1, 1, 1)
        delta_vox = g * (0.15 + 0.85 * x_f) * E_col
        if return_ao:
            out, ao, gi = y_base
            return (out.float() + delta_vox).clamp(0.0, 1.0), ao, gi
        return (y_base.float() + delta_vox).clamp(0.0, 1.0)


def build_model(cfg=None):
    return OpenNREnhancer(cfg)


def catmull_rom_warp(img, flow):
    """5-tap Catmull-Rom sample of img (t-1) at the current pixel + flow. flow: (B,2,H,W) current->previous, pixels."""
    B, C, H, W = img.shape
    img = img.float()
    yy, xx = torch.meshgrid(torch.arange(H, device=img.device, dtype=torch.float32),
                            torch.arange(W, device=img.device, dtype=torch.float32), indexing="ij")
    px = xx[None] + flow[:, 0].float()
    py = yy[None] + flow[:, 1].float()

    def wts(f):
        w0 = f * (-0.5 + f * (1.0 - 0.5 * f))
        w1 = 1.0 + f * f * (-2.5 + 1.5 * f)
        w2 = f * (0.5 + f * (2.0 - 1.5 * f))
        w3 = f * f * (-0.5 + 0.5 * f)
        return w0, w1, w2, w3

    fx0 = torch.floor(px); fy0 = torch.floor(py)
    fx = px - fx0; fy = py - fy0
    wx0, wx1, wx2, wx3 = wts(fx)
    wy0, wy1, wy2, wy3 = wts(fy)
    wx12 = wx1 + wx2; wy12 = wy1 + wy2
    ox12 = wx2 / wx12.clamp_min(1e-6)
    oy12 = wy2 / wy12.clamp_min(1e-6)

    def samp(sx, sy):
        g = torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)
        return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)

    cx = fx0 + ox12; cy = fy0 + oy12
    taps = [(cx, cy, wx12 * wy12), (fx0 - 1, cy, wx0 * wy12), (fx0 + 2, cy, wx3 * wy12),
            (cx, fy0 - 1, wx12 * wy0), (cx, fy0 + 2, wx12 * wy3)]
    acc = 0; wsum = 0
    for sx, sy, w in taps:
        acc = acc + samp(sx, sy) * w[:, None]
        wsum = wsum + w
    return acc / wsum[:, None]


def warp_bilinear(img, flow):
    B, C, H, W = img.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=img.device, dtype=torch.float32),
                            torch.arange(W, device=img.device, dtype=torch.float32), indexing="ij")
    sx = xx[None] + flow[:, 0].float()
    sy = yy[None] + flow[:, 1].float()
    g = torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)
    return F.grid_sample(img.float(), g, mode="bilinear", padding_mode="border", align_corners=True)


# ----------------------------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------------------------
def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "net" in ck:
        sd = ck["net"]
        cfg = ck.get("cfg") or CFG_V1
        step = int(ck.get("step", 0) or 0)
    elif isinstance(ck, dict) and any(k.startswith("base.") for k in ck):
        sd, cfg, step = ck, CFG_V1, 0
    else:
        raise SystemExit(f"{path}: not an OpenNR Enhancer checkpoint (expected a dict with 'net')")
    return sd, dict(cfg), step


def load_model_from_checkpoint(path):
    sd, cfg, step = load_checkpoint(path)
    net = build_model(cfg)
    res = net.load_state_dict(sd, strict=True)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    if missing or unexpected:
        raise SystemExit(f"{path}: checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return net, cfg, step, missing, unexpected


# ----------------------------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------------------------
def pack_weights(sd):
    """Pack base U-Net weights into the runtime weights.bin layout (256-byte aligned records)."""
    def T(k):
        return sd[k].detach().float().cpu().numpy()

    def cw(p):
        return T(p + ".weight"), T(p + ".bias")

    blob = bytearray()

    def wput(arr):
        while len(blob) % 256:
            blob.append(0)
        blob.extend(np.ascontiguousarray(arr).tobytes())

    def conv(srcs, bias):
        cout = bias.shape[0]
        ntot = cout // 16
        for w in srcs:
            co, ci, k, _ = w.shape
            cip = (ci + 15) // 16 * 16
            kc_n = cip // 16
            wp = np.zeros((co, cip, k, k), np.float32)
            wp[:, :ci] = w
            tiles = np.zeros((k * k, kc_n, ntot, 16, 16), np.float16)   # [tap][k_in/16][n_out/16][k_in 16][n_out 16]
            for tap in range(k * k):
                ky, kx = divmod(tap, k)
                for kc in range(kc_n):
                    for n in range(ntot):
                        tiles[tap, kc, n] = wp[n * 16:(n + 1) * 16, kc * 16:(kc + 1) * 16, ky, kx].T
            wput(tiles)
        bt = np.zeros((ntot, 8, 16), np.float16)
        bt[:] = np.asarray(bias, np.float32).reshape(ntot, 1, 16)
        wput(bt)

    def C(p):
        w, b = cw("base." + p)
        conv([w], b)

    def enc(lv, extra=None):
        C(f"E{lv}.0.0")
        C(f"E{lv}.1.a")
        wb, bb = cw(f"base.E{lv}.1.b")
        srcs = [wb]
        if extra:
            we, be = cw("base." + extra)
            srcs.append(we)
            bb = bb + be
        conv(srcs, bb)

    def dec(lv):
        C(f"D{lv}.a")
        C(f"D{lv}.b")

    w = sd["base.E0.0.0.weight"].detach().float()
    if w.shape[1] != 16:
        raise SystemExit(f"unexpected stem input channels {w.shape[1]} (expected 16)")
    # remove the albedo (3) + albedo flag (1) lanes, which are always zero in the plugin
    w00 = torch.cat([w[:, :9], w[:, 13:]], 1).numpy()
    conv([w00], cw("base.E0.0.0")[1])
    C("E0.1.0")
    enc(1)
    enc(2)
    w, b = cw("base.aux.0")
    wput(np.concatenate([w.reshape(32, 9), b.reshape(32, 1)], 1).astype(np.float32))
    C("aux.2")
    enc(3, "ae3")
    C("down4.0")
    for i in range(2):
        dwm = np.concatenate([T(f"base.B.{i}.dw.weight").reshape(96, 169), T(f"base.B.{i}.dw.bias").reshape(96, 1)], 1).astype(np.float32)
        wput(dwm.T.copy())
        wput(np.stack([T(f"base.B.{i}.ln.w").reshape(96), T(f"base.B.{i}.ln.b").reshape(96)]).astype(np.float32))
        C(f"B.{i}.p1")
        C(f"B.{i}.p2")

    def lin(p):
        w, b = cw("base." + p)
        return np.concatenate([w, b[:, None]], 1).astype(np.float32)

    for p in ["gctx.0", "gctx.2", "cemb.0", "cemb.2", "fg", "fb"]:
        wput(lin(p))
    C("p3")
    C("ad3")
    dec(3)
    C("p2")
    dec(2)
    C("p1")
    w, b = cw("base.cat1.0")
    conv([w[:, :32], w[:, 32:]], b)
    dec(1)
    C("p0")
    w, b = cw("base.cat0.0")
    conv([w[:, :16], w[:, 16:]], b)
    dec(0)
    hw = np.concatenate([T("base.head.weight"), T("base.bhead.weight")], 0)
    hb = np.concatenate([T("base.head.bias"), T("base.bhead.bias")], 0)
    wput(np.concatenate([hw.transpose(2, 3, 1, 0).reshape(144 * 7), hb]).astype(np.float32))
    return bytes(blob)


def pack_gate(sd):
    parts = []
    for k in ["vox_rgb_gate.0.weight", "vox_rgb_gate.0.bias", "vox_rgb_gate.2.weight",
              "vox_rgb_gate.2.bias", "vox_rgb_gate.4.weight", "vox_rgb_gate.4.bias"]:
        parts.append(sd[k].detach().float().cpu().numpy().reshape(-1))
    g = np.concatenate(parts).astype("<f4")
    if g.size != GATE_PARAMS:
        raise SystemExit(f"gate has {g.size} parameters, expected {GATE_PARAMS}")
    if not np.isfinite(g).all():
        raise SystemExit("gate contains NaN/Inf")
    return b"VRG1" + struct.pack("<III", 1, GATE_PARAMS, 0) + g.tobytes()


HEAD_HLSL = r"""
ByteAddressBuffer WB : register(t0);
RWByteAddressBuffer AR : register(u0);
RWByteAddressBuffer IO : register(u1);
float gelu(float x) { float z = abs(x) * 0.70710678118654752f; float t = 1.0f / (1.0f + 0.3275911f * z);
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-z * z);
  return 0.5f * x * (1.0f + (x >= 0 ? y : -y)); }
float ldh(uint a) { return (float)AR.Load<float16_t>(a); }
float lda(uint a) { return asfloat(AR.Load(a)); }
float ldf(uint a) { return asfloat(IO.Load(a)); }
#define FLATID(id) ((id).y * 4194240u + (id).x)

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
  uint fi = FLATID(id); uint x = fi % 1920u, y = fi / 1920u; if (y >= 1080u) return;
  float o[7]; [unroll] for (uint q = 0; q < 7; q++) o[q] = asfloat(WB.Load(1402624u + (1008u + q) * 4u));
  [unroll] for (uint tap = 0; tap < 9; tap++) { uint ky = tap / 3u, kx = tap % 3u; uint ab = (67039488u + ((y + ky - 1u) + 1u) * 61504u + ((x + kx - 1u) + 1u) * 32u);
    [unroll] for (uint c4 = 0; c4 < 4; c4++) { float4 v = (float4)AR.Load<vector<float16_t, 4> >(ab + c4 * 8u);
      [unroll] for (uint j = 0; j < 4; j++) { uint wr = 1402624u + ((tap * 16u + c4 * 4u + j) * 7u) * 4u;
        [unroll] for (uint q = 0; q < 7; q++) o[q] += v[j] * asfloat(WB.Load(wr + q * 4u)); } } }
  float sv = ldf(67521792u); uint pi = y * 1920u + x; float hs = ldf(58060800u + pi * 4u);
  float w = clamp((1.0f / (1.0f + exp(-o[6]))) * BLEND_SCALE, 0.0f, 1.0f) * hs;
  [unroll] for (uint c = 0; c < 3; c++) { float xc = ldf(0u + (c * 2073600u + pi) * 4u); float hc = ldf(33177600u + (c * 2073600u + pi) * 4u);
    float g = clamp(o[c], -3.0f, 1.0f) * sv; float b = tanh(o[3 + c]) * sv * 1.0f;
    float neural = xc * exp(g) + b; float disp = neural + w * (hc - neural);
    IO.Store(67522048u + (c * 2073600u + pi) * 4u, asuint(disp - xc)); }
}
"""


def _dxc_candidates(explicit=None):
    out = []
    if explicit:
        if os.path.isfile(explicit):
            out.append(explicit)
        return out
    p = shutil.which("dxc")
    if p:
        out.append(p)
    kits = r"C:\Program Files (x86)\Windows Kits\10\bin"
    if os.path.isdir(kits):
        for v in sorted(os.listdir(kits), reverse=True):
            c = os.path.join(kits, v, "x64", "dxc.exe")
            if os.path.isfile(c):
                out.append(c)
    return out


def find_dxc(explicit=None, work_dir=None):
    """Return a dxc that can compile Shader Model 6.10, or None."""
    import subprocess, tempfile
    for c in _dxc_candidates(explicit):
        try:
            with tempfile.TemporaryDirectory(dir=work_dir) as td:
                hp = os.path.join(td, "probe.hlsl")
                cp = os.path.join(td, "probe.cso")
                with open(hp, "w") as f:
                    f.write("[numthreads(1,1,1)] void CSMain() {}\n")
                r = subprocess.run([c, "-nologo", "-T", "cs_6_10", "-E", "CSMain", hp, "-Fo", cp], capture_output=True, text=True)
                if r.returncode == 0 and os.path.isfile(cp):
                    return c
        except Exception:
            continue
    return None


def export_package(ckpt, out_dir, name, template=None, dxc=None, step=None):
    import subprocess
    sd, cfg, ck_step = load_checkpoint(ckpt)
    net = build_model(cfg)
    res = net.load_state_dict(sd, strict=True)
    print(json.dumps({"load": ckpt, "missing": len(res.missing_keys), "unexpected": len(res.unexpected_keys)}), flush=True)
    sd = net.state_dict()
    bad = [k for k, v in sd.items() if torch.is_tensor(v) and not torch.isfinite(v.float()).all()]
    if bad:
        raise SystemExit("checkpoint contains NaN/Inf: " + ", ".join(bad))
    weights = pack_weights(sd)
    gate = pack_gate(sd)
    if len(weights) != WEIGHTS_BYTES:
        raise SystemExit(f"weights.bin size {len(weights)} != {WEIGHTS_BYTES}")
    blend = float(sd["base.blend_scale"])
    pkg = os.path.join(out_dir, "linalg", name)
    pub = os.path.join(out_dir, "public")
    os.makedirs(pkg, exist_ok=True)
    os.makedirs(pub, exist_ok=True)
    notes = []
    if template:
        if not os.path.isfile(os.path.join(template, "plan_linalg.txt")):
            raise SystemExit(f"--template {template} is not an enhancer package folder (plan_linalg.txt missing)")
        for entry in os.listdir(template):
            src = os.path.join(template, entry)
            dst = os.path.join(pkg, entry)
            if entry in ("weights.bin", "vox_rgb_gate.bin"):
                continue
            if os.path.isdir(src):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        # blend_scale is a literal in the head shader. Keep the template shaders when it is unchanged
        # (released v1), otherwise recompile the head shader with the checkpoint value.
        if abs(blend - V1_BLEND_SCALE) > 1e-7:
            dxc_path = find_dxc(dxc, pkg)
            if dxc_path is None:
                raise SystemExit("blend_scale %.9g differs from the released v1 head shader, and no dxc that supports Shader Model 6.10 was found. "
                                 "Pass --dxc <path to dxc.exe from a recent DirectX Shader Compiler>." % blend)
            else:
                src = HEAD_HLSL.replace("BLEND_SCALE", "%.17gf" % blend)
                hp = os.path.join(pkg, "head_export.hlsl")
                with open(hp, "w", newline="\n") as f:
                    f.write(src)
                for sub, prof in (("cso", "cs_6_10"), ("cso_cs62", "cs_6_2")):
                    cp = os.path.join(pkg, sub, "43_head.cso")
                    if not os.path.isdir(os.path.join(pkg, sub)):
                        continue
                    r = subprocess.run([dxc_path, "-nologo", "-T", prof, "-E", "CSMain", "-enable-16bit-types", "-HV", "2021", "-O3", hp, "-Fo", cp],
                                       capture_output=True, text=True)
                    if r.returncode:
                        raise SystemExit("dxc failed for %s: %s %s" % (sub, r.stdout, r.stderr))
                os.remove(hp)
                notes.append("head shader recompiled with blend_scale %.9g" % blend)
        info_p = os.path.join(pkg, "model_info.json")
        info = {}
        if os.path.isfile(info_p):
            try:
                info = json.load(open(info_p, encoding="utf-8"))
            except Exception:
                info = {}
        info.pop("ckpt", None)
        info.update({"model": "OpenNR Enhancer", "step": int(step if step is not None else ck_step), "cfg": cfg,
                     "params": sum(p.numel() for p in net.base.parameters()), "blend_scale": blend,
                     "bmax": float(net.base.bmax), "nscale": float(net.base.nscale), "plan": name})
        json.dump(info, open(info_p, "w", encoding="utf-8"), indent=1)
    else:
        notes.append("no --template given: only weights.bin, vox_rgb_gate.bin and the descriptor were written; "
                     "copy plan_linalg.txt, plan_plain.txt, io_layout.txt, cso/ and cso_cs62/ from the released OpenNR Enhancer v1 package")
    with open(os.path.join(pkg, "weights.bin"), "wb") as f:
        f.write(weights)
    with open(os.path.join(pkg, "vox_rgb_gate.bin"), "wb") as f:
        f.write(gate)
    desc = os.path.join(pub, f"{name}.linalg")
    with open(desc, "w", newline="\n", encoding="utf-8") as f:
        f.write("# OpenNR Enhancer (temporal neural lighting / GI enhancer with voxel GI probe and coloured bounce gate)\n")
        f.write(f"plan=..\\linalg\\{name}\n")
        f.write(f"tag={name}\n")
        f.write("vox_rgb_gate=vox_rgb_gate.bin\n")
        f.write(f"step={int(step if step is not None else ck_step)}\n")
    for n in notes:
        print(n, flush=True)
    print(json.dumps({"export": pkg, "descriptor": desc, "weights_bytes": len(weights), "gate_bytes": len(gate),
                      "blend_scale": blend, "template": bool(template)}), flush=True)
    return pkg, desc


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def _load_array(path):
    if path.lower().endswith(".npy"):
        return np.load(path).astype(np.float32)
    try:
        import cv2
    except ImportError:
        from PIL import Image
        im = np.asarray(Image.open(path)).astype(np.float32)
        if im.ndim == 3:
            im = im[..., :3]
        return im / 255.0 if im.max() > 1.5 else im
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"cannot read {path}")
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
    im = im.astype(np.float32)
    return im / (65535.0 if im.max() > 255 else 255.0) if im.max() > 1.5 else im


def _chw(a, c):
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[-1] == c and (a.ndim == 3 and a.shape[0] != c or c == 1):
        a = np.transpose(a, (2, 0, 1))
    elif a.shape[0] != c:
        a = np.transpose(a, (2, 0, 1))
    return np.ascontiguousarray(a[:c])


class Sequence:
    """One temporal sequence. Either a folder with <frame>_<channel>.npy|png files, or one .npz."""
    def __init__(self, frames):
        self.frames = frames  # list of dicts

    def __len__(self):
        return len(self.frames)


def _find(folder, idx, names):
    for nm in names:
        for ext in (".npy", ".png", ".exr", ".tif", ".tiff"):
            p = os.path.join(folder, f"{idx:04d}_{nm}{ext}")
            if os.path.isfile(p):
                return p
            p = os.path.join(folder, f"{nm}_{idx:04d}{ext}")
            if os.path.isfile(p):
                return p
    return None


def load_sequences(root):
    seqs = []
    entries = sorted(os.listdir(root))
    npzs = [e for e in entries if e.endswith(".npz")]
    dirs = [e for e in entries if os.path.isdir(os.path.join(root, e))]
    if not dirs and not npzs:
        dirs = ["."]
    for e in npzs:
        z = np.load(os.path.join(root, e))
        keys = set(z.files)
        xk = "rgb" if "rgb" in keys else "x"
        tk = "target" if "target" in keys else "tgt"
        dk = "depth" if "depth" in keys else "gdepth"
        n = z[xk].shape[0]
        frames = []
        for i in range(n):
            fr = {"rgb": _chw(z[xk][i], 3), "depth": _chw(z[dk][i], 1)}
            if tk in keys:
                fr["target"] = _chw(z[tk][i], 3)
            if "mv" in keys:
                fr["mv"] = _chw(z["mv"][i], 2)
            if "vox" in keys:
                fr["vox"] = _chw(z["vox"][i], 9)
            frames.append(fr)
        seqs.append(Sequence(frames))
    for d in dirs:
        folder = os.path.join(root, d)
        frames = []
        i = 0
        while True:
            rp = _find(folder, i, ["rgb", "input", "raster"])
            if rp is None:
                break
            fr = {"rgb": _chw(_load_array(rp), 3)}
            dp = _find(folder, i, ["depth", "gdepth"])
            if dp is None:
                raise SystemExit(f"{folder}: frame {i} has no depth")
            fr["depth"] = _chw(_load_array(dp), 1)
            tp = _find(folder, i, ["target", "tgt"])
            if tp:
                fr["target"] = _chw(_load_array(tp), 3)
            mp = _find(folder, i, ["mv", "motion"])
            if mp:
                fr["mv"] = _chw(np.load(mp) if mp.endswith(".npy") else _load_array(mp), 2)
            vp = _find(folder, i, ["vox", "voxel"])
            if vp:
                fr["vox"] = _chw(np.load(vp), 9)
            frames.append(fr)
            i += 1
        if frames:
            seqs.append(Sequence(frames))
    if not seqs:
        raise SystemExit(f"{root}: no sequences found")
    return seqs


# ----------------------------------------------------------------------------------------------
# Losses and temporal metrics
# ----------------------------------------------------------------------------------------------
def sobel(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3) / 8
    ky = kx.transpose(2, 3)
    c = x.shape[1]
    gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kx.expand(c, 1, 3, 3), groups=c)
    gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), ky.expand(c, 1, 3, 3), groups=c)
    return gx, gy


def blur(x, k=15):
    return F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="replicate"), k, 1)


def lum(x):
    w = torch.tensor(LWT, device=x.device).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


@torch.no_grad()
def flicker_pair(y_prev, y_cur, x_prev, x_cur, flow, valid):
    """T-flicker and D-mutation of the current output vs the warped previous output, minus the same
    quantity of the game input, on valid pixels. Both are mean absolute differences x255."""
    wy = catmull_rom_warp(y_prev, flow)
    wx = catmull_rom_warp(x_prev, flow)
    dy = (y_cur - wy)
    dx = (x_cur - wx)
    t = (blur(lum(dy)) - blur(lum(dx))).abs() + (blur(dy) - blur(dx)).abs().mean(1, keepdim=True)
    t = 0.5 * t
    hy = dy - blur(dy, 5)
    hx = dx - blur(dx, 5)
    d = (hy.abs() - hx.abs()).abs()
    v = valid.float()
    n = v.sum().clamp_min(1.0)
    return float((t * v).sum() / n) * 255.0, float((d.mean(1, keepdim=True) * v).sum() / n) * 255.0


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    return torch.device(name)


def to_t(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a, np.float32))[None].to(dev)


def crop_seq(seq, start, length, crop, rng):
    fr0 = seq.frames[start]
    H, W = fr0["rgb"].shape[1:]
    ch = min(crop, H); cw = min(crop, W)
    y0 = int(rng.integers(0, H - ch + 1)); x0 = int(rng.integers(0, W - cw + 1))
    out = []
    for k in range(start, min(start + length, len(seq))):
        fr = seq.frames[k]
        c = {}
        for key, a in fr.items():
            if key == "vox":
                vy, vx = y0 // 8, x0 // 8
                c[key] = a[:, vy:vy + max(1, ch // 8), vx:vx + max(1, cw // 8)]
            else:
                c[key] = a[:, y0:y0 + ch, x0:x0 + cw]
        out.append(c)
    return out


def run_sequence(net, frames, dev, train, opt, args, scaler_stats):
    h = None; xp = None; dp_prev = None
    losses = []
    tf, dm, nmet = 0.0, 0.0, 0
    prev_y = None
    for i, fr in enumerate(frames):
        x = to_t(fr["rgb"], dev)
        d = to_t(fr["depth"], dev)
        vox = to_t(fr["vox"], dev) if "vox" in fr else None
        prev = None; hw = None; has = None; fl = None
        if h is not None and "mv" in fr:
            fl = to_t(fr["mv"], dev)
            hw = catmull_rom_warp(h, fl)
            H, W = x.shape[2:]
            yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
            sx = xx[None] + fl[:, 0]; sy = yy[None] + fl[:, 1]
            has = ((sx >= 0) & (sx <= W - 1) & (sy >= 0) & (sy <= H - 1)).float()[:, None]
            if dp_prev is not None:
                wd = warp_bilinear(dp_prev, fl)
                has = has * ((wd - d).abs() < 0.05 + 0.05 * d.abs()).float()
            hw = torch.where(has > 0.5, hw, x)
            prev = (hw, has)
        y = net(x, d, None, torch.ones(x.shape[0], device=dev), vox=vox, prev=prev).float()
        if "target" in fr:
            t = to_t(fr["target"], dev).clamp(0, 1)
            l1 = (y - t).abs().mean()
            gy, gx_ = sobel(y); ty, tx_ = sobel(t)
            edge = (gx_ - tx_).abs().mean() + (gy - ty).abs().mean()
            loss = l1 + args.edge * edge
            losses.append(loss)
            scaler_stats["l1"].append(float(l1.detach()))
        if prev_y is not None and fl is not None and hw is not None:
            wy = catmull_rom_warp(prev_y, fl)
            wx = catmull_rom_warp(xp, fl)
            cons = (((y - x) - (wy - wx)).abs().mean(1, keepdim=True) * has).sum() / (has.sum() + 1.0)
            if train:
                losses.append(args.temporal * cons)
            a, b = flicker_pair(prev_y, y.detach(), xp, x, fl, has)
            tf += a; dm += b; nmet += 1
        prev_y = y if train else y.detach()
        h = y.clamp(0, 1)
        if train:
            h = h  # keep graph across the short unroll; detached below by truncation
        xp = x; dp_prev = d
    return losses, (tf / max(1, nmet), dm / max(1, nmet), nmet)


@torch.no_grad()
def validate(net, seqs, dev, args, rng):
    net.eval()
    psnr, tf, dm, n = [], 0.0, 0.0, 0
    for seq in seqs:
        frames = crop_seq(seq, 0, args.seq_len_val, args.crop, rng)
        _, (a, b, m) = run_sequence(net, frames, dev, False, None, args, {"l1": []})
        tf += a * m; dm += b * m; n += m
        h = None
        for fr in frames:
            x = to_t(fr["rgb"], dev); d = to_t(fr["depth"], dev)
            vox = to_t(fr["vox"], dev) if "vox" in fr else None
            y = net(x, d, None, torch.ones(1, device=dev), vox=vox, prev=None).float().clamp(0, 1)
            if "target" in fr:
                t = to_t(fr["target"], dev).clamp(0, 1)
                mse = float(((y - t) ** 2).mean())
                psnr.append(10 * math.log10(1.0 / max(mse, 1e-12)))
    net.train()
    return (float(np.mean(psnr)) if psnr else float("nan"), tf / max(1, n), dm / max(1, n))


def save_ckpt(path, net, cfg, step):
    torch.save({"net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "model": "OpenNR Enhancer", "step": int(step), "cfg": cfg}, path)


def train(args):
    dev = pick_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.finetune:
        net, cfg, step0, missing, unexpected = load_model_from_checkpoint(args.finetune)
        print(json.dumps({"finetune": args.finetune, "missing": len(missing), "unexpected": len(unexpected), "from_step": step0}), flush=True)
    else:
        cfg = dict(CFG_V1)
        net = build_model(cfg)
        step0 = 0
    net.to(dev).train()
    seqs = load_sequences(args.data)
    n_val = max(1, len(seqs) // 10) if len(seqs) > 1 else 0
    val_seqs = seqs[len(seqs) - n_val:] if n_val else seqs
    train_seqs = seqs[:len(seqs) - n_val] if n_val else seqs
    os.makedirs(args.out, exist_ok=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    print(json.dumps({"device": str(dev), "sequences": len(seqs), "params": sum(p.numel() for p in net.parameters()),
                      "steps": args.steps, "lr": args.lr}), flush=True)
    print("| step | loss | l1 | val PSNR | T-flicker | D-mutation | lr |", flush=True)
    print("|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    best = -1e9
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        seq = train_seqs[int(rng.integers(0, len(train_seqs)))]
        start = int(rng.integers(0, max(1, len(seq) - 1)))
        frames = crop_seq(seq, start, args.seq_len, args.crop, rng)
        opt.zero_grad(set_to_none=True)
        stats = {"l1": []}
        losses, _ = run_sequence(net, frames, dev, True, opt, args, stats)
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if step % args.log_every == 0 or step == args.steps or step == 1:
            vp, tf, dm = validate(net, val_seqs, dev, args, np.random.default_rng(args.seed + 1))
            l1 = float(np.mean(stats["l1"])) if stats["l1"] else float("nan")
            print(f"| {step} | {float(loss.detach()):.5f} | {l1:.5f} | {vp:.3f} | {tf:.3f} | {dm:.3f} | {lr:.2e} |", flush=True)
            save_ckpt(os.path.join(args.out, "ckpt_last.pt"), net, cfg, step0 + step)
            if vp == vp and vp > best:
                best = vp
                save_ckpt(os.path.join(args.out, "ckpt_best.pt"), net, cfg, step0 + step)
            elif vp != vp:
                save_ckpt(os.path.join(args.out, "ckpt_best.pt"), net, cfg, step0 + step)
    if not os.path.isfile(os.path.join(args.out, "ckpt_last.pt")):
        save_ckpt(os.path.join(args.out, "ckpt_last.pt"), net, cfg, step0 + args.steps)
    print(json.dumps({"done": True, "seconds": round(time.time() - t0, 1), "ckpt": os.path.join(args.out, "ckpt_last.pt")}), flush=True)
    if args.export:
        export_package(os.path.join(args.out, "ckpt_best.pt" if os.path.isfile(os.path.join(args.out, "ckpt_best.pt")) else "ckpt_last.pt"),
                       args.export, args.name, args.template, args.dxc)


def main():
    ap = argparse.ArgumentParser(description="Train, fine-tune and export the OpenNR Enhancer.")
    ap.add_argument("--data", help="dataset folder of temporal raster/target sequences")
    ap.add_argument("--out", default="runs/enhancer", help="training output folder, or export folder with --export-only")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    ap.add_argument("--finetune", help="checkpoint to continue from, e.g. the released OpenNR Enhancer v1 .pt")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-lr-ratio", type=float, default=0.15)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=4, help="consecutive frames per training step (history rollout)")
    ap.add_argument("--seq-len-val", type=int, default=8)
    ap.add_argument("--edge", type=float, default=0.5)
    ap.add_argument("--temporal", type=float, default=0.3)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--export", help="after training, export the best checkpoint to this folder")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--ckpt", help="checkpoint for --export-only")
    ap.add_argument("--name", default="opennr_enhancer", help="package / descriptor name")
    ap.add_argument("--template", help="released OpenNR Enhancer v1 package folder (plans + compiled shaders)")
    ap.add_argument("--dxc", help="path to dxc.exe, used only if blend_scale changed")
    args = ap.parse_args()
    if args.export_only:
        if not args.ckpt:
            raise SystemExit("--export-only needs --ckpt")
        export_package(args.ckpt, args.out, args.name, args.template, args.dxc)
        return
    if not args.data:
        raise SystemExit("--data is required for training")
    train(args)


if __name__ == "__main__":
    main()
