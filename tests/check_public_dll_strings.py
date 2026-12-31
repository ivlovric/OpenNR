#!/usr/bin/env python3
"""Regression: shipped OpenNR DLLs must not contain internal model or style names.

Scans ASCII and UTF-16LE, case-insensitively.
usage: python tests/check_public_dll_strings.py [dll-or-zip ...]
       python tests/check_public_dll_strings.py --require-build
       python tests/check_public_dll_strings.py --package <release-zip-or-dir>
"""
import argparse
from collections import Counter
import pathlib
import re
import sys
import zipfile

REPO = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN = tuple("".join(chr(c) for c in codes) for codes in (
    (82, 50, 55, 67,),
    (86, 65, 69, 95, 72, 97, 108, 102,),
    (112, 97, 115, 115, 45, 49,),
    (112, 97, 115, 115, 45, 50,),
    (104, 105, 115, 116, 95, 102, 105, 120, 101, 100,),
    (115, 116, 100, 50,),
    (119, 53, 48, 115,),
    (95, 100, 101, 102, 97, 117, 108, 116, 95,),
    (72, 111, 114, 114, 111, 114,),
    (79, 87, 82, 45,),
    (82, 50, 55, 65,),
    (118, 111, 120, 57, 95, 114, 103, 98,),
    (118, 54, 45, 100, 101, 101, 112,),
))
# Old user-facing denoiser names. Model files, config keys and the binary
# format identifier retain their technical names for compatibility.
_KPCN = "".join(chr(c) for c in (107, 112, 99, 110))
_NEURAL = "".join(chr(c) for c in (110, 101, 117, 114, 97, 108))
OLD_DENOISER = re.compile(
    "(" + _NEURAL + r"[ _-]*" + _KPCN + "|" + _KPCN + r"[ _-]*v[ _-]*[0-9]+"
    + "|open" + r"nr[ _-]*" + _KPCN + r"[ _-]*denoiser)",
    re.IGNORECASE,
)

OWN_DLLS = {"opennr.dll", "winmm.dll", "dxgi.dll", "version.dll", "opennr_dlssd.dll"}
REQUIRED = ("OpenNR.dll", "OpenNR_dlssd.dll")


def scan(data):
    hits = []
    lower = data.lower()
    for term in FORBIDDEN:
        for encoding in ("ascii", "utf-16le"):
            count = lower.count(term.lower().encode(encoding))
            if count:
                hits.append((term, encoding, count))
    # Include both byte alignments for UTF-16LE strings.
    texts = [
        ("ascii", data.decode("latin-1")),
        ("utf-16le", data.decode("utf-16le", errors="replace")),
        ("utf-16le", data[1:].decode("utf-16le", errors="replace")),
    ]
    # The shipped model filename is a compatibility identifier, not a display name.
    model_file = re.compile(re.escape("opennr_" + _KPCN + "_v1." + _KPCN), re.IGNORECASE)
    texts = [(encoding, model_file.sub(" ", text)) for encoding, text in texts]
    for encoding, text in texts:
        for match in OLD_DENOISER.finditer(text):
            hits.append((match.group(0), encoding, 1))
    counts = Counter()
    for term, encoding, count in hits:
        counts[(term, encoding)] += count
    return [(term, encoding, count) for (term, encoding), count in counts.items()]


def self_test():
    for term in FORBIDDEN:
        for value in (term.lower(), term.upper()):
            for encoding in ("ascii", "utf-16le"):
                for prefix in (b"\x00", b"\xff\x00"):
                    if not scan(prefix + value.encode(encoding) + b"\x00"):
                        raise AssertionError("scanner missed a forbidden string")
    for n in range(1, 10):
        versioned = _KPCN + " v" + str(n)
        for suffix in ("", "-deep", "_deep"):
            for value in (versioned + suffix, _NEURAL + " " + versioned + suffix):
                for encoding in ("ascii", "utf-16le"):
                    for prefix in (b"\x00", b"\xff"):
                        if not scan(prefix + value.encode(encoding) + b"\x00"):
                            raise AssertionError("scanner missed an old denoiser name")
    for value in (_NEURAL + " " + _KPCN, "OpenNR " + _KPCN + " Denoiser"):
        for encoding in ("ascii", "utf-16le"):
            for prefix in (b"\x00", b"\xff"):
                if not scan(prefix + value.encode(encoding) + b"\x00"):
                    raise AssertionError("scanner missed an old denoiser name")
    compatible = b"OpenNR Denoiser\x00opennr_kpcn_v1.kpcn\x00Kpcn\x00KPCN\x00"
    if scan(compatible):
        raise AssertionError("scanner rejected compatible denoiser identifiers")
    if scan(b"OpenNR Enhancer v1\x00" + "Game faithful".encode("utf-16le")):
        raise AssertionError("scanner rejected public names")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--package")
    ap.add_argument("--require-build", action="store_true")
    a = ap.parse_args()
    self_test()
    paths = [pathlib.Path(p) for p in a.paths]
    if a.package:
        paths.append(pathlib.Path(a.package))
    if not paths or a.require_build:
        build = REPO / "build" / "Release"
        for name in REQUIRED + ("dxgi.dll", "version.dll", "winmm.dll"):
            p = build / name
            if p.exists() or (a.require_build and name in REQUIRED):
                paths.append(p)

    files = []
    failed = False
    for p in paths:
        if p.is_dir():
            found = [f for f in sorted(p.rglob("*")) if f.is_file() and f.name.lower() in OWN_DLLS]
            if not found:
                print(f"FAIL {p}: no OpenNR DLLs found")
                failed = True
            for f in found:
                files.append((str(f), f.read_bytes()))
        elif not p.is_file():
            print(f"FAIL {p}: file not found")
            failed = True
        elif zipfile.is_zipfile(p):
            found = []
            with zipfile.ZipFile(p) as z:
                names = [e.filename.replace(chr(92), "/") for e in z.infolist()]
                is_standalone = p.name.lower().startswith("opennr_") and p.name.lower().endswith("_standalone.zip")
                if not is_standalone and "README.txt" in names:
                    is_standalone = z.read("README.txt").startswith(b"OpenNR v1 - Standalone package")
                if is_standalone:
                    proxies = [n for n in names if n.lower().endswith(".dll")
                               and (n.lower() in ("dxgi.dll", "version.dll", "winmm.dll", "opennr.dll")
                                    or n.split("/")[-1].lower() in ("dxgi.dll", "version.dll", "winmm.dll"))]
                    if proxies != ["dxgi.dll"]:
                        print(f"FAIL {p}: Standalone package must contain only dxgi.dll as its root proxy DLL (found: {proxies})")
                        failed = True
                for e in z.infolist():
                    if e.filename.replace(chr(92), "/").split("/")[-1].lower() in OWN_DLLS:
                        found.append((f"{p}!{e.filename}", z.read(e)))
            if not found:
                print(f"FAIL {p}: no OpenNR DLLs found")
                failed = True
            files.extend(found)
        else:
            files.append((str(p), p.read_bytes()))

    for label, data in files:
        if not data.startswith(b"MZ"):
            print(f"FAIL {label}: not a Windows binary")
            failed = True
            continue
        hits = scan(data)
        if hits:
            failed = True
            for term, encoding, count in hits:
                print(f"FAIL {label}: {term} ({encoding}, {count})")
        else:
            print(f"PASS {label}: no internal names")
    if not paths:
        print("PUBLIC_DLL_STRINGS: scanner self-test passed; no built DLLs yet")
    print("PUBLIC_DLL_STRINGS", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
