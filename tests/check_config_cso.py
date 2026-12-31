"""Regression: required diffuser .cso presence (including d256 for the compact VAE encoder) + config/hotkey sanity."""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import opennr_paths as OP  # portable TMP / MODELS / dxc locations
import glob, os, re, sys
PKGS = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(OP.MODELS, "linalg", "*")) if os.path.isfile(os.path.join(d, "plan_diffuser.txt")))
REQ = ["linear.cso", "ln_adaln.cso", "qknorm_rope.cso", "flash_attn.cso", "elem_ops.cso", "dit_io.cso", "conv2d.cso", "io_prepost.cso"]
REQ610 = ["flash_attn_bq128.cso", "flash_attn_bq128_i8.cso", "flash_attn_bq64_i8_v4_gsq.cso", "quant_qkv.cso", "quant_qkv_colv.cso", "linear_w8a8_final.cso", "linear_w8a8_v3_64x16_colmaj_directb.cso", "conv2d_sm610.cso", "conv2d_sm610_fp16_64x16_directb.cso", "repack_w.cso", "repack_w_colmaj.cso"]
REQ_VH_CS62 = ["vae_mid_attn_d256.cso"]
REQ_VH_610 = ["vae_mid_attn_d256.cso", "vae_mid_attn_d256_sm610.cso", "vae_mid_attn_d256_sm610_nvidia.cso", "vae_mid_attn_d256_sm610_amd.cso"]
ok = True
for p in PKGS:
    if not os.path.exists(p): continue
    plan_txt = open(os.path.join(p, "plan_diffuser.txt"), encoding="utf-8", errors="replace").read()
    is_vh = "enc_type " + "vae" + "_half" in plan_txt
    miss = [f for f in REQ if not os.path.exists(os.path.join(p, "cso", f))] + [f for f in REQ if not os.path.exists(os.path.join(p, "cso_cs62", f))]
    miss += [f for f in REQ610 if not os.path.exists(os.path.join(p, "cso", f))]
    if "\ntaef_skip " in plan_txt:
        miss += [d + "/taef_skip.cso" for d in ("cso", "cso_cs62") if not os.path.exists(os.path.join(p, d, "taef_skip.cso"))]
    if is_vh:
        miss += ["cso/" + f for f in REQ_VH_610 if not os.path.exists(os.path.join(p, "cso", f))]
        miss += ["cso_cs62/" + f for f in REQ_VH_CS62 if not os.path.exists(os.path.join(p, "cso_cs62", f))]
    ok &= not miss
    print(f"cso {os.path.basename(p)} (compact_vae={is_vh}): missing {miss or 'none'} -> {'PASS' if not miss else 'FAIL'}")
# Optional installed-game folders for the hotkey check: OPENNR_HOTKEY_GAME_DIRS="Name=folder;Name=folder".
GAMES = {}
for _item in filter(None, os.environ.get("OPENNR_HOTKEY_GAME_DIRS", "").split(";")):
    _name, _, _dir = _item.partition("=")
    if _dir:
        GAMES[_name.strip()] = _dir.strip()
if not GAMES:
    print("hotkey check skipped: OPENNR_HOTKEY_GAME_DIRS not set")
def val(path, key):
    if not os.path.exists(path): return None
    for line in open(path, encoding="utf-8", errors="replace"):
        mm = re.match(r"\s*" + key + r"\s*=\s*(.*)", line)
        if mm: return mm.group(1).strip()
    return None
for g, d in GAMES.items():
    if not os.path.isdir(d):
        print(f"{g}: game folder not found, hotkey check skipped")
        continue
    sk = val(os.path.join(d, "OptiScaler.ini"), "ShortcutKey")
    tm = val(os.path.join(d, "OptiScaler.ini"), "Tonemap")
    rs = val(os.path.join(d, "ReShade.ini"), "KeyOverlay")
    st = val(os.path.join(d, "OpenNR_Standalone.ini"), "ShortcutKey")
    stm = val(os.path.join(d, "OpenNR_Standalone.ini"), "Tonemap")
    hot_ok = sk is not None and sk.lower() == "0x23" and (rs is None or rs.split(",")[0].strip() == "36") and (st is None or st.lower() == "0x23")
    print(f"{g}: OptiScaler ShortcutKey={sk} Tonemap={tm} | ReShade KeyOverlay={rs} | Standalone ShortcutKey={st} Tonemap={stm} | hotkeys End/Home {'PASS' if hot_ok else 'FAIL'}")
    ok &= hot_ok

# Regression: weights_aux.bin linear s_off must not overlap aux/adapter/vae/taef2 and scales must be finite positive floats
import json, struct
for p in PKGS:
    mp = os.path.join(p, "manifest.json")
    ap = os.path.join(p, "weights_aux.bin")
    if not (os.path.exists(mp) and os.path.exists(ap)): continue
    m = json.load(open(mp, encoding="utf-8"))
    spans = []
    for sec in ("aux", "adapter", "vae", "taef2"):
        for k, v in m.get(sec, {}).items():
            spans.append((v["off"], v["off"] + v["bytes"], f"{sec}.{k}"))
    ov = 0; bad_val = 0
    with open(ap, "rb") as f:
        for k, v in m.get("linear", {}).items():
            s0 = v["s_off"]; s1 = s0 + int(v["N"]) * 4
            for a, b, nm in spans:
                if s0 < b and a < s1: ov += 1; break
            f.seek(s0); vals = struct.unpack("<" + "f"*int(v["N"]), f.read(int(v["N"])*4))
            if any((not (x == x) or x <= 0.0 or x > 10.0) for x in vals): bad_val += 1
    lin_ok = (ov == 0 and bad_val == 0)
    ok &= lin_ok
    print(f"aux_scales {os.path.basename(p)}: overlaps={ov} bad_vals={bad_val} -> {'PASS' if lin_ok else 'FAIL'}")

# Model discovery and display names: fixtures always run; OPENNR_PACKAGE selects a built or packaged release.
import subprocess
if os.environ.get("OPENNR_SKIP_DISCOVERY") != "1":
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_model_discovery.py")]
    if os.environ.get("OPENNR_PACKAGE"):
        cmd.append(os.environ["OPENNR_PACKAGE"])
    disc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    print(disc.stdout, end="")
    ok &= (disc.returncode == 0)

print("CONFIG_CSO", "PASS" if ok else "FAIL")
if not ok: sys.exit(1)