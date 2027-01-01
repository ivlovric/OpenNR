#!/usr/bin/env python3
"""Regression: release logs must not contain per-second status, voxel-memory pose, or temporal-blend spam."""
import pathlib, sys
REPO = pathlib.Path(__file__).resolve().parent.parent
files = [
    REPO / "src" / "opennr_provider.cpp",
    REPO / "src" / "capture_impl.h",
    REPO / "src" / "standalone" / "plugin_host.cpp",
    REPO / "dlssd" / "src" / "dlssd_stub.cpp",
]
banned = ['Log("stat ctx', 'Log("voxmem ctx', 'Log("tblend ctx']
fails = []
for f in files:
    text = f.read_text(encoding="utf-8", errors="replace")
    for b in banned:
        if b in text:
            fails.append(f"{f.name} still logs {b}")
prov = (REPO / "src" / "opennr_provider.cpp").read_text(encoding="utf-8", errors="replace")
if "dn % 20 == 0" in prov:
    fails.append("diffsync still logs periodically")
if 'Log("voxmem %s' not in prov:
    fails.append("rate-limited voxel reset log missing")
if fails:
    print("LOG_VOLUME FAIL:", "; ".join(fails))
    sys.exit(1)
print("LOG_VOLUME PASS")
