#!/usr/bin/env python3
"""Regression: out-of-box defaults.
Network=auto/empty/unknown selects the first Enhancer, not scan order.
DiffuserRes defaults to 2 (540p). VoxelMemory and SyncEval default on.
UseMotionVectors defaults off.
"""
import pathlib, shutil, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import opennr_paths as OP

FAILS = []

def chk(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAILS.append(msg)

def extract_fn(src, sig):
    start = src.index(sig)
    brace = src.index("{", start)
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i+1]
    raise RuntimeError("unclosed " + sig)

def main():
    prov = (REPO / "src" / "opennr_provider.cpp").read_text(encoding="utf-8-sig")
    ini = (REPO / "OpenNR.ini").read_text(encoding="utf-8-sig")
    chk("int net = 0, res = 0, diffuserRes = 2," in prov, "Settings struct DiffuserRes default is 2 (540p)")
    chk('GetInt(g_plugin, "DiffuserRes", 2)' in prov, "LoadSettingsFromApi DiffuserRes default is 2")
    chk('OPENNR_DIFFUSER_RES", "2"' in prov, "LoadSettingsFromEnv DiffuserRes default is 2")
    chk("DiffuserRes = 2" in ini and "DiffuserRes = 0" not in ini, "OpenNR.ini DiffuserRes = 2")
    chk("useMV = false, sync = true" in prov and "voxMem = true" in prov, "Settings struct: UseMotionVectors off, SyncEval on, VoxelMemory on")
    chk('GetBool(g_plugin, "UseMotionVectors", false)' in prov, "LoadSettingsFromApi UseMotionVectors default off")
    chk('GetBool(g_plugin, "SyncEval", true)' in prov, "LoadSettingsFromApi SyncEval default on")
    chk('GetBool(g_plugin, "VoxelMemory", true)' in prov, "LoadSettingsFromApi VoxelMemory default on")
    chk('OPENNR_MV", "0"' in prov, "LoadSettingsFromEnv UseMotionVectors default off")
    chk('OPENNR_SYNC", "1"' in prov, "LoadSettingsFromEnv SyncEval default on")
    chk('OPENNR_VOXMEM", "1"' in prov, "LoadSettingsFromEnv VoxelMemory default on")
    chk("UseMotionVectors = false" in ini, "OpenNR.ini UseMotionVectors = false")
    chk("Enabled = false" in ini and "Enabled = true" not in ini, "OpenNR.ini ships Enabled = false")
    chk("; Enable OpenNR." in ini and ini.index("[Plugin.OpenNR]") < ini.index("; Enable OpenNR.") < ini.index("Enabled = false") < ini.index("Network = auto"), "OpenNR.ini starts [Plugin.OpenNR] with Enabled = false")
    chk("bool enabled = false," in prov, "Settings struct Enabled default is false")
    chk('GetBool(g_plugin, "Enabled", false)' in prov, "LoadSettingsFromApi Enabled default is false")
    chk('OPENNR_ENABLED", "0"' in prov, "LoadSettingsFromEnv Enabled default is false")
    chk("s.net = ResolveNetworkIndex(nn);" in prov, "LoadSettingsFromApi resolves Network through the enhancer default")
    chk("s.net = ResolveNetworkIndex(net);" in prov, "LoadSettingsFromEnv resolves Network through the enhancer default")

    start = prov.index("// Resolution of a .linalg model comes from the package metadata")
    scan_at = prov.index("static void ScanModels() {")
    scan = extract_fn(prov, "static void ScanModels() {")
    resolver = prov[prov.index("static int DefaultEnhancerNetIndex()"):prov.index("static std::vector<const ModelFile*> ResOf(int net)")]
    harness = """
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
namespace fs = std::filesystem;
struct ModelFile { std::string net; int w, h; std::wstring path; bool priv; bool isDiffuserHist = false; bool isDiffuser = false; };
static std::vector<ModelFile> g_models;
static std::vector<std::string> g_netNames;
static std::wstring g_privDir, g_dllDir;
template<class... A> static void Log(const char*, A...) {}
""" + prov[start:scan_at] + scan + "\n" + resolver + """
int main(int argc, char** argv) {
    g_dllDir = fs::path(argv[1]).wstring();
    ScanModels();
    std::string req = argc > 2 ? argv[2] : "";
    int idx = ResolveNetworkIndex(req);
    std::string name = (idx >= 0 && idx < (int)g_netNames.size()) ? g_netNames[idx] : "";
    printf("order:");
    for (auto& n : g_netNames) printf(" %s", n.c_str());
    printf("\\nselected %s\\n", name.c_str());
    return 0;
}
"""
    tmp = pathlib.Path(OP.TMP) / "defaults_test"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    cpp = tmp / "defaults_test.cpp"
    cpp.write_text(harness, encoding="utf-8")
    exe = tmp / "defaults_test.exe"
    vc = REPO / "tools" / "opennr_vcvars.bat"
    bat = tmp / "build.bat"
    bat.write_text("@echo off\r\ncall \"" + str(vc) + "\" >nul\r\ncd /d \"" + str(tmp) + "\"\r\ncl /nologo /EHsc /std:c++20 /MT \"" + str(cpp) + "\" /Fe:\"" + str(exe) + "\"\r\n", encoding="utf-8")
    r = subprocess.run(["cmd", "/c", str(bat)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode or not exe.exists():
        print(r.stdout)
        chk(False, "defaults harness builds")
    else:
        chk(True, "defaults harness builds")
        pub = tmp / "models" / "public"
        dplan = tmp / "models" / "linalg" / "aaa_diffuser"
        eplan = tmp / "models" / "linalg" / "enhancer_v1"
        pub.mkdir(parents=True)
        dplan.mkdir(parents=True)
        eplan.mkdir(parents=True)
        (pub / "aaa_diffuser.linalg").write_text("type=flux2_diffuser_hist\nplan=..\\linalg\\aaa_diffuser\n", encoding="utf-8")
        (dplan / "manifest.json").write_text('{"W": 960, "H": 540}\n', encoding="utf-8")
        (pub / "opennr_enhancer_v1.linalg").write_text("plan=..\\linalg\\enhancer_v1\ntag=enhancer_v1\n", encoding="utf-8")
        (eplan / "io_layout.txt").write_text("size 1920 1080\n", encoding="utf-8")
        def run(req):
            rr = subprocess.run([str(exe), str(tmp), req], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            return rr.stdout
        out_auto = run("auto")
        out_empty = run("")
        out_unknown = run("no_such_network")
        out_diff = run("aaa_diffuser")
        print(out_auto.strip())
        chk("aaa_diffuser" in out_auto and "opennr_enhancer_v1" in out_auto and out_auto.index("aaa_diffuser") < out_auto.index("opennr_enhancer_v1"), "scan order lists the diffuser before the enhancer")
        chk("selected opennr_enhancer_v1" in out_auto, "Network=auto selects the enhancer")
        chk("selected opennr_enhancer_v1" in out_empty, "empty Network selects the enhancer")
        chk("selected opennr_enhancer_v1" in out_unknown, "unknown Network selects the enhancer")
        chk("selected aaa_diffuser" in out_diff, "explicit diffuser Network stays the diffuser")
    print("DEFAULTS", "FAIL" if FAILS else "PASS")
    return 1 if FAILS else 0

if __name__ == "__main__":
    sys.exit(main())
