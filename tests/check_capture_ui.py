#!/usr/bin/env python3
"""Regression: Capture channels use the same host LEDs as Inputs under OptiScaler and Standalone,
stay inside the window, and the disk readout handles folders that do not exist yet. CPU only."""
import os, pathlib, re, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import opennr_paths as OP

def strip_comments(s):
    pat = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/'
    return re.sub(pat, lambda m: " " if m.group(0).startswith("/") else m.group(0), s, flags=re.S)

def block(s, start):
    a = s.find(start)
    if a < 0:
        raise ValueError("missing source: " + start)
    i = s.index("{", a)
    depth = 0
    for m in re.finditer(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/|[{}]', s[i:], re.S):
        t = m.group(0)
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
            if depth == 0:
                return s[a:i + m.end()]
    raise ValueError("unterminated source: " + start)

def main():
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else REPO
    def rd(rel):
        return (src / rel).read_text(encoding="utf-8-sig")
    cap, prov, host = rd("src/capture_impl.h"), rd("src/opennr_provider.cpp"), rd("src/standalone/plugin_host.cpp")
    try:
        helper = block(prov, "static bool DrawStatusLeds(const OptiPluginApi* a, const char* const* labels, const bool* on, int32_t count, int32_t columns) {")
        api_start = prov.index("static PFN_OptiStatusFlags ApiStatusFlags(const OptiPluginApi* a) {")
        api = block(prov[api_start:], "static PFN_OptiStatusFlags ApiStatusFlags")
        inputs = block(prov, "static void DrawInputLeds(")
        a = cap.index("auto drawChCell = [&](int i) {")
        marker = 'drawChGroup("Ray reconstruction G-buffer:", "##capch_gb", CH_DIFF, CH_COUNT);'
        b = cap.index(marker, a) + len(marker)
        capture = cap[a:b]
        clean = strip_comments(capture)
        if "DrawStatusLeds(" not in strip_comments(inputs) or "DrawStatusLeds(" not in clean:
            raise ValueError("Inputs and Capture must use the shared DrawStatusLeds helper")
        standalone = block(host, "static void Api_StatusFlags(")
        da = cap.index("static double DiskFreeGB(")
        de = cap.index("static double RamFreeGB(", da)
        disk = cap[da:de]
    except ValueError as e:
        print("CAPTURE_UI FAIL:", e)
        return 1
    if "disk: unknown" not in cap:
        print("CAPTURE_UI FAIL: status does not show disk: unknown")
        return 1

    out = pathlib.Path(OP.tmp_dir("capture_ui"))
    text = (HERE / "capture_ui_test.cpp").read_text(encoding="utf-8")
    text = text.replace("@HELPERS@", api + "\n" + helper).replace("@STANDALONE@", standalone)
    # The test adapter adds UI methods; its base is the C-style host API.
    capture = re.sub(r"\b(DrawStatusLeds|ApiStatusFlags)\(a\b", r"\1(&a->base", capture)
    text = text.replace("@CAPTURE@", capture).replace("@DISK@", disk)
    gen = out / "capture_ui_gen.cpp"
    gen.write_text(text, encoding="utf-8")
    imgui = REPO / "deps" / "imgui"
    exe = out / "capture_ui_test.exe"
    if exe.exists():
        exe.unlink()
    # Standalone may use the same ImGui build repeatedly; compile objects only when needed.
    sources = [str(imgui / n) for n in ("imgui.cpp", "imgui_draw.cpp", "imgui_tables.cpp", "imgui_widgets.cpp")]
    vc = REPO / "tools" / "opennr_vcvars.bat"
    lines = ["@echo off", f'call "{vc}" >nul || exit /b 1', f'cd /d "{out}"']
    if not (out / "imgui_widgets.obj").exists():
        lines.append("cl /nologo /c /O1 /EHsc /std:c++17 /I\"" + str(imgui) + "\" " + " ".join('"' + s + '"' for s in sources) + " || exit /b 1")
    lines.append(f'cl /nologo /O1 /EHsc /std:c++17 /I"{imgui}" "{gen}" imgui.obj imgui_draw.obj imgui_tables.obj imgui_widgets.obj /Fe:"{exe}"')
    bat = out / "build.bat"
    bat.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    env = os.environ.copy()
    env["TEMP"] = env["TMP"] = str(out)
    r = subprocess.run(["cmd", "/c", str(bat)], cwd=out, env=env)
    if r.returncode or not exe.exists():
        print("CAPTURE_UI FAIL: build failed")
        return 1
    r = subprocess.run([str(exe)], cwd=out, env=env)
    print("CAPTURE_UI PASS" if r.returncode == 0 else "CAPTURE_UI FAIL")
    return r.returncode

if __name__ == "__main__":
    sys.exit(main())
