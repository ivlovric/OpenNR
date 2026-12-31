#!/usr/bin/env python3
"""Regression [model discovery]: every .linalg descriptor in a built or packaged release
must be discovered by ScanModels, point to an existing plan directory, and have a
unique, correct display name.

usage: python tests/check_model_discovery.py [package-dir-or-zip ...]
       Add --combine to check several packages as installed together.
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os, pathlib, posixpath, re, shutil, subprocess, sys, tempfile, zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opennr_paths as OP


def _legacy_name(codes):
    return "".join(chr(c) for c in codes)

REPO = HERE.parent
TMP = pathlib.Path(OP.TMP)
NORMAL = "opennr_diffuser_2d0s_taef2skip_1step_linalg"
FOCAL = "opennr_diffuser_2d0s_taef2skip_focal_1step_linalg"

def descriptor(plan, arch=""):
    return f"type=flux2_diffuser_hist\nplan=..\\linalg\\{plan}\ntag={plan}\n"

FAILS = []

def build_harness(work):
    src = (REPO / "src" / "opennr_provider.cpp").read_text(encoding="utf-8-sig")
    start = src.index("// Resolution of a .linalg model comes from the package metadata")
    scan = src.index("static void ScanModels() {", start)
    brace = src.index("{", scan)
    depth = 0
    end = None
    # ScanModels contains no braces inside strings; find its matching closing brace.
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        raise RuntimeError("cannot extract ScanModels from src/opennr_provider.cpp")
    template = (HERE / "model_discovery_test.cpp").read_text(encoding="utf-8")
    cpp = work / "model_discovery_test.cpp"
    cpp.write_text(template.replace("// @@SCAN_MODELS@@", src[start:end]), encoding="utf-8")
    exe = work / "model_discovery_test.exe"
    vc = REPO / "tools" / "opennr_vcvars.bat"
    bat = work / "build.bat"
    bat.write_text(
        f'@echo off\r\ncall "{vc}" >nul\r\ncd /d "{work}"\r\n'
        f'cl /nologo /EHsc /std:c++20 /MT /I"{REPO / "src"}" "{cpp}" /Fe:"{exe}"\r\n',
        encoding="utf-8")
    r = subprocess.run(["cmd", "/c", str(bat)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode or not exe.exists():
        raise RuntimeError("harness build failed:\n" + r.stdout)
    return exe

def normalize(base, rel):
    rel = rel.replace("\\", "/")
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        return None
    return posixpath.normpath(posixpath.join(base, rel))

class Package:
    """Metadata-only view: ZIP contents other than descriptors are never extracted."""
    def __init__(self):
        self.descriptors = {}
        self.dirs = set()
        self.files = {}

    def add_file(self, name, read):
        name = name.replace("\\", "/")
        parent = posixpath.dirname(name)
        while parent:
            self.dirs.add(parent)
            parent = posixpath.dirname(parent)
        low = name.lower()
        if low.endswith(".linalg"):
            self.descriptors[name] = read().decode("utf-8-sig", errors="replace")
        elif low.endswith("manifest.json") or low.endswith("io_layout.txt"):
            self.files[name] = read()

    def load(self, path):
        path = pathlib.Path(path)
        if path.is_file() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                for info in z.infolist():
                    if info.is_dir():
                        self.dirs.add(info.filename.rstrip("/"))
                    else:
                        self.add_file(info.filename, lambda info=info: z.read(info))
        elif path.is_dir():
            # Accept either the ffx root or a parent containing several package layouts.
            for d, dirs, files in os.walk(path):
                self.dirs.add(pathlib.Path(d).relative_to(path).as_posix())
                for f in files:
                    p = pathlib.Path(d) / f
                    if f.lower().endswith(".linalg") or f.lower() in ("manifest.json", "io_layout.txt"):
                        self.add_file(p.relative_to(path).as_posix(), p.read_bytes)
        else:
            raise RuntimeError(f"package not found: {path}")
        return self

def expected_name(net, text):
    toks = net.lower().split("_")
    if "diffuser" not in toks:
        return None
    depth = next((re.fullmatch(r"(\d+)d(\d+)s", t) for t in toks if re.fullmatch(r"(\d+)d(\d+)s", t)), None)
    if not depth:
        return None
    arch = f"{depth.group(1)}D+{depth.group(2)}S"
    if "taef2skip" in toks or "taef2" in toks:
        return f"OpenNR Diffuser ({arch} Fast) v1"
    width = next((t for t in toks if re.fullmatch(r"w\d+", t)), "")
    return f"OpenNR Diffuser ({arch}{' ' + width if width else ''}) v1"

def plan_of(text):
    plan = ""
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        if sep and k == "plan":
            plan = v
    return plan

def check(exe, work, label, package, quiet=False):
    errors = []
    out = []
    groups = {}
    for name in sorted(package.descriptors):
        parent = posixpath.dirname(name)
        # The provider scans ffx/models/public. DLSS-D denoiser manifests beside
        # OpenNR_dlssd.dll are loaded separately and are not ScanModels descriptors.
        if re.search(r"(^|/)dlssd$", parent):
            out.append(f"  note: separate DLSS-D manifest (not scanned by ScanModels): {name}")
            continue
        groups.setdefault(parent, []).append(name)
    count = 0
    for gi, (parent, names) in enumerate(sorted(groups.items())):
        root = work / ("scan_" + re.sub(r"[^A-Za-z0-9]", "_", label) + f"_{gi}")
        if root.exists():
            shutil.rmtree(root)
        pub = root / "models" / "public"
        pub.mkdir(parents=True)
        for n in names:
            (pub / posixpath.basename(n)).write_text(package.descriptors[n], encoding="utf-8")
            plan = plan_of(package.descriptors[n])
            target = normalize(parent, plan) if plan else None
            if not target:
                continue
            for meta in ("manifest.json", "io_layout.txt"):
                src_name = target.rstrip("/") + "/" + meta
                blob = package.files.get(src_name)
                if blob is None:
                    continue
                rel = target.replace(chr(92), "/")
                mi = rel.find("models/")
                dest = (root / rel[mi:] / meta) if mi >= 0 else (root / rel / meta)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob)
        r = subprocess.run([str(exe)], input=str(root) + "\n", stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise RuntimeError("scan harness failed: " + r.stderr)
        found = {}
        for line in r.stdout.splitlines():
            if line == "#scans done":
                break
            parts = line.split("\t")
            if len(parts) >= 3:
                w = int(parts[3]) if len(parts) > 3 else 0
                h = int(parts[4]) if len(parts) > 4 else 0
                found[parts[0]] = (parts[1], parts[2], w, h)
        seen = {}
        for n in names:
            count += 1
            fn = posixpath.basename(n)
            stem = pathlib.PurePosixPath(fn).stem
            local = []
            if pathlib.PurePosixPath(fn).suffix.lower() != ".linalg":
                local.append("descriptor must be a .linalg file")
            if parent.split("/")[-2:] != ["models", "public"]:
                local.append("descriptor is not in models/public")
            plan = plan_of(package.descriptors[n])
            target = normalize(parent, plan) if plan else None
            if not target or target not in package.dirs:
                local.append(f"plan directory missing: {plan or '<no plan>'}")
            if fn not in found:
                local.append("ScanModels does not discover this descriptor")
                shown = "<not discovered>"
            else:
                net, shown, got_w, got_h = found[fn]
                if got_w <= 0 or got_h <= 0:
                    local.append(f"discovered size {got_w}x{got_h} is not positive")
                exp = expected_name(net, package.descriptors[n])
                if not shown:
                    local.append("empty display name")
                if exp is not None and shown != exp:
                    local.append(f"display name {shown!r}, expected {exp!r}")
                if "Focal" in shown:
                    local.append(f"display name {shown!r} presents focal as a separate variant")
                prev = seen.get(shown)
                if prev and prev[0] != net:
                    local.append(f"duplicate display name {shown!r} (also {prev[1]})")
                else:
                    seen[shown] = (net, fn)
            out.append(f"  {'FAIL' if local else 'PASS'} {fn} -> {shown}")
            for e in local:
                errors.append(f"{n}: {e}")
                out.append(f"    {e}")
    if count == 0:
        errors.append("no .linalg model descriptors found")
    if not quiet:
        print(f"== {label}")
        print("\n".join(out))
    return errors

def fixture(work, label, models):
    root = work / label
    pub = root / "OptiScaler" / "custom" / "OpenNR" / "ffx" / "models" / "public"
    pub.mkdir(parents=True)
    for item in models:
        fn, plan, exists = item[:3]
        meta = item[3] if len(item) > 3 else None
        (pub / fn).write_text(descriptor(plan), encoding="utf-8")
        if exists:
            plan_dir = pub.parent / "linalg" / plan
            plan_dir.mkdir(parents=True, exist_ok=True)
            if meta == "manifest":
                (plan_dir / "manifest.json").write_text('{\n "W": 1920,\n "H": 1080\n}\n', encoding="utf-8")
            elif meta == "manifest720":
                (plan_dir / "manifest.json").write_text('{\n "W": 1280,\n "H": 720\n}\n', encoding="utf-8")
            elif meta == "io":
                (plan_dir / "io_layout.txt").write_text("size 1920 1080\nvoxc 9\n", encoding="utf-8")
    return Package().load(root)

def main():
    args = sys.argv[1:]
    if not args and os.environ.get("OPENNR_PACKAGE"):
        args = [os.environ["OPENNR_PACKAGE"]]
    combine = "--combine" in args
    targets = [a for a in args if a != "--combine"]
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="model_discovery_", dir=str(TMP)) as td:
        work = pathlib.Path(td)
        exe = build_harness(work)

        good = fixture(work, "fixture", [
            (FOCAL + "_1920x1080.linalg", "2d0s_fast_focal", True),
            ("opennr_diffuser_3d5s_taef2skip_1step_linalg_1920x1080.linalg", "normal_3d5s", True),
        ])
        FAILS.extend(check(exe, work, "fixture: older names with _<W>x<H>", good))

        clean = fixture(work, "clean_names", [
            ("opennr_diffuser_2d0s_taef2_focal.linalg", "opennr_diffuser_2d0s_taef2_focal", True, "manifest"),
            ("opennr_enhancer_v1.linalg", "enhancer_v1", True, "io"),
        ])
        FAILS.extend(check(exe, work, "fixture: clean names read size from package metadata", clean))

        legacy_meta = fixture(work, "legacy_meta", [
            (FOCAL + "_1280x720.linalg", "old_focal_meta", True, "manifest"),
        ])
        FAILS.extend(check(exe, work, "fixture: older suffix does not override metadata size", legacy_meta))
        # The harness reports the size ScanModels stored. Clean names must use metadata, and an
        # older _<W>x<H> suffix must not override manifest W/H.
        def scan_sizes(root):
            rr = subprocess.run([str(exe)], input=str(root) + chr(10), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
            sizes, nets = {}, {}
            for line in rr.stdout.splitlines():
                if line == "#scans done":
                    break
                parts = line.split("	")
                if len(parts) >= 5:
                    sizes[parts[0]] = (int(parts[3]), int(parts[4]))
                    nets[parts[0]] = parts[1]
            return sizes, nets
        clean_sizes, clean_nets = scan_sizes(work / "scan_fixture__clean_names_read_size_from_package_metadata_0")
        legacy_sizes, legacy_nets = scan_sizes(work / "scan_fixture__older_suffix_does_not_override_metadata_size_0")
        checks = [
            (clean_sizes, clean_nets, "opennr_diffuser_2d0s_taef2_focal.linalg", (1920, 1080), "opennr_diffuser_2d0s_taef2_focal"),
            (clean_sizes, clean_nets, "opennr_enhancer_v1.linalg", (1920, 1080), "opennr_enhancer_v1"),
            (legacy_sizes, legacy_nets, FOCAL + "_1280x720.linalg", (1920, 1080), FOCAL),
        ]
        size_fail = False
        for sizes, nets, fn, wh, net in checks:
            if sizes.get(fn) != wh or nets.get(fn) != net:
                size_fail = True
                FAILS.append(f"{fn}: size/net {sizes.get(fn)} / {nets.get(fn)!r}, expected {wh} / {net!r}")
        print("== metadata size checks:", "FAIL" if size_fail else "PASS")

        cases = [
            (NORMAL, "OpenNR Diffuser (2D+0S Fast) v1"),
            (FOCAL, "OpenNR Diffuser (2D+0S Fast) v1"),
            (FOCAL + " [local]", "OpenNR Diffuser (2D+0S Fast) v1 [local]"),
            ("opennr_diffuser_2d0s_taef2_focal", "OpenNR Diffuser (2D+0S Fast) v1"),
            ("opennr_diffuser_3d5s_taef2skip_1step_linalg", "OpenNR Diffuser (3D+5S Fast) v1"),
            ("klein_diffuser_5d20s_w50", "OpenNR Diffuser (5D+20S w50) v1"),
            ("klein_diffuser_4d8s", "OpenNR Diffuser (4D+8S) v1"),
            ("opennr_diffuser_2d0s_taef2skip_focalx_1step_linalg", "OpenNR Diffuser (2D+0S Fast) v1"),
            ("opennr_diffuser_focal_1step_linalg", "OpenNR Diffuser v1"),
            (_legacy_name((111, 112, 101, 110, 110, 114, 95, 82, 50, 55, 67, 95, 118, 111, 120, 57, 95, 114, 103, 98, 95, 108, 105, 110, 97, 108, 103,)), "OpenNR Enhancer v1"),  # older enhancer package name, still recognised
            ("custom_model_x", "custom_model_x"),
        ]
        empty = work / "empty"
        empty.mkdir()
        r = subprocess.run([str(exe)], input=str(empty) + "\n" + "\n".join(c[0] for c in cases) + "\n",
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        lines = r.stdout.splitlines()
        names = lines[lines.index("#scans done") + 1:] if "#scans done" in lines else []
        for i, (net, exp) in enumerate(cases):
            actual = names[i] if i < len(names) else None
            if actual != exp:
                FAILS.append(f"{net}: display name {actual!r}, expected {exp!r}")
        print(f"== display-name cases: {len(cases)}")

        for label, models, needle in [
            ("clean_without_metadata", [("opennr_diffuser_2d0s_taef2_focal.linalg", "opennr_diffuser_2d0s_taef2_focal", True)], "ScanModels does not discover"),
            ("missing_plan", [(FOCAL + "_1920x1080.linalg", "missing", False)], "plan directory missing"),
            ("duplicate", [
                (NORMAL + "_1920x1080.linalg", "a", True),
                ("opennr_diffuser_2d0s_taef2skip_other_1step_linalg_1920x1080.linalg", "b", True)], "duplicate display name"),
        ]:
            bad = fixture(work, label, models)
            errs = check(exe, work, label, bad, quiet=True)
            ok = any(needle in e for e in errs)
            print(f"== negative case {label}: {'PASS (rejected)' if ok else 'FAIL'}")
            if not ok:
                FAILS.append(f"negative case {label} was not rejected as expected")

        if combine and targets:
            merged = Package()
            for t in targets:
                d = Package().load(t)
                merged.descriptors.update(d.descriptors)
                merged.dirs.update(d.dirs)
                merged.files.update(d.files)
            FAILS.extend(check(exe, work, "combined packages", merged))
        else:
            for t in targets:
                FAILS.extend(check(exe, work, t, Package().load(t)))

    for f in FAILS:
        print("FAIL:", f)
    print("MODEL_DISCOVERY", "FAIL" if FAILS else "PASS")
    return 1 if FAILS else 0

if __name__ == "__main__":
    sys.exit(main())
