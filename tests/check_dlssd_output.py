#!/usr/bin/env python3
"""Regression: a default OpenNR_dlssd run must not create dlssd_stub_out or write files in the game folder. CPU only."""
import pathlib, sys
REPO = pathlib.Path(__file__).resolve().parent.parent
src = (REPO / "dlssd" / "src" / "dlssd_stub.cpp").read_text(encoding="utf-8", errors="replace")
fails = []
if "dlssd_stub_out" in src:
    fails.append("source still names dlssd_stub_out")
if "int logFrames = 0;" not in src:
    fails.append("logFrames default is not 0")
if "int dumpFrame = 0;" not in src:
    fails.append("dumpFrame default is not 0")
if "if (!FileOutputEnabled() || !g_runDir.empty()) return;" not in src:
    fails.append("EnsureRunDir is not gated on explicit dump/capture")
if "f->logging && FileOutputEnabled() && !g_runDir.empty()" not in src:
    fails.append("session folder creation is not gated")
if "f->dumping && !f->dir.empty()" not in src:
    fails.append("dump recording is not gated on a session directory")
ini = REPO / "OpenNR_dlssd.ini"
cands = list(REPO.glob("**/OpenNR_dlssd.ini"))
for ini in cands:
    text = ini.read_text(encoding="utf-8", errors="replace")
    if "LogFrames" in text or "dlssd_stub" in text:
        fails.append(f"{ini} still enables or names debug output")
if fails:
    print("DLSSD_OUTPUT FAIL:", "; ".join(fails))
    sys.exit(1)
print("DLSSD_OUTPUT PASS")
