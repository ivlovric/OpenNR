r"""Scratch buffer bounds regression check across all resolution presets, VAE base channels, and MLP hidden widths."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import sys

def a1(x):
    return (x + (1 << 20) - 1) & ~((1 << 20) - 1)

def check_layout(name, W, H, Hp, S_IMG, S_TOT, vae_ch=128, mlp_h=9216):
    DIM = 3072
    S_TXT = 512
    HEADS = 24
    S = S_TOT
    nImg2 = S - S_TXT
    vaeSz = a1(vae_ch * Hp * W * 2)
    tok = a1(S * DIM * 2)
    qkvI8 = ((S * HEADS * 128) + 255) & ~255
    vI8Pad = ((((S + 31) & ~31) * HEADS * 128) + 255) & ~255
    qkvSc = ((S * HEADS * 4) + 255) & ~255
    attnI8 = (2 * qkvI8 + vI8Pad + 3 * qkvSc) if S <= 5632 else 0
    toOutK = DIM + mlp_h
    qkvMlpN = 9216 + 2 * mlp_h
    aq = a1(max(S * DIM, min(S, 8448) * toOutK, attnI8))
    mlpSz = a1(S * mlp_h * 2)
    ffIn = a1(min(nImg2, 5632) * (2 * mlp_h) * 2)
    toOutIn = a1(min(S, 8448) * toOutK * 2)
    ffSwiglu = a1(min(nImg2, 5632) * mlp_h * 2)
    qkvImg = a1(min(nImg2, 5504) * 9216 * 2)
    qkvMlp = a1(min(S, 1792) * qkvMlpN * 2)
    aGap = max(tok, qkvImg, qkvMlp)
    b3Base = max(tok, ffSwiglu)
    OFF_A = tok
    RGB = tok + aGap
    DEP = RGB + (26 << 20)
    OUT = DEP + (9 << 20)
    b0 = max(vaeSz, tok + aq, 64 << 20)
    b1 = max(vaeSz, tok + mlpSz)
    b2 = max(vaeSz, tok, ffIn, toOutIn)
    b3 = b3Base + (4 << 20)
    b4 = OUT + (27 << 20)
    checks = {
        f"B4 s*.qkv_mlp [<=1792, {qkvMlpN}] fits before RGB_IO": OFF_A + min(S, 1792) * qkvMlpN * 2 <= RGB,
        "B4 d*.qkv_img [<=5504, 9216] fits before RGB_IO": OFF_A + min(nImg2, 5504) * 9216 * 2 <= RGB,
        "B4 attn out [S, 3072] fits before RGB_IO": OFF_A + S * DIM * 2 <= RGB,
        "B4 RGB_IO fits before DEP_IO": RGB + 3 * H * W * 4 <= DEP,
        "B4 DEP_IO fits before OUT_IO": DEP + 1 * H * W * 4 <= OUT,
        "B4 OUT_IO fits inside B4": OUT + 3 * H * W * 4 <= b4,
        f"B0 AQ [<=8448, {toOutK}] inside B0": tok + max(S * DIM, min(S, 8448) * toOutK, attnI8) <= b0,
        f"B1 MLP [S, {mlp_h}] inside B1": tok + S * mlp_h * 2 <= b1,
        f"B2 ff_in/to_out inside B2": max(min(nImg2, 5632) * 2 * mlp_h * 2, min(S, 8448) * toOutK * 2) <= b2,
        f"B3 ffSwiglu [<=5632, {mlp_h}] fits before ASCALE": min(nImg2, 5632) * mlp_h * 2 <= b3Base,
        "hist_warp B0 staging (1080p mv+has = 24.9MB) inside B0": (3 * 1920 * 1080 * 4) <= b0,
        "hist_warp B1 prevLat fits before 4MB auxOff": (32 * (Hp // 8) * (W // 8) * 2) <= (4 << 20),
        "hist_warp B1 aux (mv8+has8+cnt) inside B1": ((4 << 20) + 256 + 3 * (Hp // 8) * (W // 8) * 4) <= b1,
        "hist_warp B3 hist_tok+has_tok [132, S_IMG] inside B3": (132 * S_IMG * 4) <= b3,
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        print(f"FAIL {name} (vae={vae_ch}, mlp={mlp_h}): {bad}")
        return False
    return True

PRESETS = [
    ("540p", 960, 540, 544, 2040, 4592),
    ("576p", 1024, 576, 576, 2304, 5120),
    ("720p", 1280, 720, 720, 3600, 7712),
    ("1080p", 1920, 1080, 1088, 8160, 16832),
    ("480p", 864, 480, 480, 1620, 3752),    # mode 4: 854x480, width reflect-padded to 864 (buffer width)
    ("360p", 640, 360, 368, 920, 2352),     # mode 5: 640x360, height reflect-padded to 368
]

ok = True
for mlp_h in (9216, 4608):
    for vae_ch in (128, 64):
        for p in PRESETS:
            ok &= check_layout(*p, vae_ch=vae_ch, mlp_h=mlp_h)
print("SCRATCH_BOUNDS", "PASS" if ok else "FAIL", f"({len(PRESETS)*4} configs)")
sys.exit(0 if ok else 1)
