"""Regression [static-crt 2026-12-31]: OpenNR binaries must not depend on the dynamic MSVC runtime.

A game that ships an old msvcp140.dll / vcruntime140.dll in its own folder (for example Achilles Legends
Untold) makes our DLL load that old runtime. A DLL built with a newer Visual Studio then crashes inside
msvcp140 (std::mutex lock in DllMain): OpenNR.dll failed to load with error 1114 and OpenNR_dlssd.dll
crashed the game with an access violation reading 0x0. The fix links the static runtime (/MT, CMake
CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>").

CPU only, no dumpbin needed: parses the PE import and delay-load import tables directly.

usage: python tests/check_static_crt.py <binary> [<binary> ...]
       python tests/check_static_crt.py --build-dir <cmake build dir> [--config RelWithDebInfo]

With --build-dir the script checks <dir>/<config>/OpenNR.dll, OpenNR_dlssd.dll, OpenNR_LinAlgHost.exe and
OpenNR_DmlHost.exe (missing optional files are reported, missing OpenNR.dll fails).
Fails if any checked binary imports MSVCP140*, VCRUNTIME140*, MSVCR*, CONCRT*, or api-ms-win-crt-*.
ucrtbase.dll is reported; it fails unless --allow-ucrtbase is given.
Also checks that CMakeLists.txt still requests the static runtime.
"""
import sys as _sys
if __name__ == "__main__" and any(a in ("-h", "--help") for a in _sys.argv[1:]):
    print(__doc__.strip())
    raise SystemExit(0)
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAD_PREFIXES = ("msvcp", "vcruntime", "msvcr", "concrt", "api-ms-win-crt-")


def _rva_to_off(sections, rva):
    for va, vsize, raw_size, raw_ptr in sections:
        if va <= rva < va + max(vsize, raw_size):
            return raw_ptr + (rva - va)
    return None


def _cstr(data, off):
    end = data.index(b"\0", off)
    return data[off:end].decode("ascii", "replace")


def pe_imports(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"MZ":
        raise ValueError("not a PE file")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("bad PE signature")
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic == 0x20B:
        dd = opt + 112
    elif magic == 0x10B:
        dd = opt + 96
    else:
        raise ValueError("unknown optional header magic")
    sections = []
    sec = opt + opt_size
    for i in range(nsec):
        vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", data, sec + i * 40 + 8)
        sections.append((va, vsize, raw_size, raw_ptr))
    names = []
    # directory 1 = import table (20-byte descriptors, name RVA at +12)
    imp_rva, imp_size = struct.unpack_from("<II", data, dd + 1 * 8)
    if imp_rva:
        off = _rva_to_off(sections, imp_rva)
        while True:
            desc = struct.unpack_from("<IIIII", data, off)
            if not any(desc):
                break
            names.append(("import", _cstr(data, _rva_to_off(sections, desc[3]))))
            off += 20
    # directory 13 = delay-load import table (32-byte descriptors, name RVA at +4)
    d_rva, d_size = struct.unpack_from("<II", data, dd + 13 * 8)
    if d_rva:
        off = _rva_to_off(sections, d_rva)
        while True:
            desc = struct.unpack_from("<IIIIIIII", data, off)
            if not any(desc):
                break
            attrs, name_rva = desc[0], desc[1]
            if not (attrs & 1):  # old format uses VAs; convert assuming image base
                base = struct.unpack_from("<Q" if magic == 0x20B else "<I", data, opt + (24 if magic == 0x20B else 28))[0]
                name_rva -= base
            names.append(("delay", _cstr(data, _rva_to_off(sections, name_rva))))
            off += 32
    return names


def main(argv):
    allow_ucrt = "--allow-ucrtbase" in argv
    argv = [a for a in argv if a != "--allow-ucrtbase"]
    files = []
    missing_required = False
    if "--build-dir" in argv:
        i = argv.index("--build-dir")
        bdir = argv[i + 1]
        config = "RelWithDebInfo"
        if "--config" in argv:
            config = argv[argv.index("--config") + 1]
        for name, required in (("OpenNR.dll", True), ("OpenNR_dlssd.dll", False),
                               ("OpenNR_LinAlgHost.exe", False), ("OpenNR_DmlHost.exe", False),
                               ("OpenNR_DmlHost_ag620.exe", False)):
            p = os.path.join(bdir, config, name)
            if os.path.isfile(p):
                files.append(p)
            elif required:
                print(f"MISSING required {p}")
                missing_required = True
            else:
                print(f"not built (skipped): {p}")
    else:
        files = argv
    if not files:
        print(__doc__)
        return 2

    ok = not missing_required
    cmake = os.path.join(ROOT, "CMakeLists.txt")
    with open(cmake, encoding="utf-8", errors="replace") as f:
        ctext = f.read()
    src_ok = 'set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")' in ctext
    print(f"CMakeLists.txt requests static runtime: {'PASS' if src_ok else 'FAIL'}")
    ok &= src_ok

    for p in files:
        try:
            imps = pe_imports(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p}: FAIL cannot parse ({e})")
            ok = False
            continue
        bad = [n for _, n in imps if n.lower().startswith(BAD_PREFIXES)]
        ucrt = [n for _, n in imps if n.lower().startswith("ucrtbase")]
        status = "PASS"
        if bad or (ucrt and not allow_ucrt):
            status = "FAIL"
            ok = False
        print(f"{os.path.basename(p)} ({p}): {status}")
        print("  imports: " + ", ".join(sorted(set(n for _, n in imps), key=str.lower)))
        if bad:
            print("  dynamic MSVC runtime imports: " + ", ".join(bad))
        if ucrt:
            print("  ucrtbase import: " + ", ".join(ucrt) + ("" if allow_ucrt else " (not allowed)"))
    print("STATIC_CRT " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
