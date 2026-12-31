"""Shared locations for OpenNR test scripts (portable: no machine-specific drive paths).

OPENNR_TMP     scratch directory (default <repo>/tmp, which is gitignored)
OPENNR_MODELS  directory holding exported model packages (default <repo>/models)
DXC            dxc.exe (default: PATH, then the newest installed Windows SDK)
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import glob
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.environ.get("OPENNR_TMP") or os.path.join(REPO, "tmp")
MODELS = os.environ.get("OPENNR_MODELS") or os.path.join(REPO, "models")
DXC_HLSL_INC = os.path.join(REPO, "deps", "dxc", "hlsl")


def tmp_dir(*parts):
    p = os.path.join(TMP, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def find_dxc():
    env = os.environ.get("DXC")
    if env and os.path.isfile(env):
        return env
    w = shutil.which("dxc")
    if w:
        return w
    kits = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Windows Kits", "10", "bin")
    for d in sorted(glob.glob(os.path.join(kits, "*", "x64", "dxc.exe")), reverse=True):
        return d
    return "dxc"
