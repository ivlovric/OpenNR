#!/usr/bin/env python3
"""Regression: public repository files and release archives use public denoiser names.

usage: python tests/check_public_names.py [zip-or-directory-or-file ...]
Always checks the repository tree as well as any supplied paths.
"""
import argparse
import io
import pathlib
import re
import subprocess
import sys
import zipfile

REPO = pathlib.Path(__file__).resolve().parent.parent
FULL = "".join(chr(c) for c in (107, 112, 99, 110))
SHORT = "".join(chr(c) for c in (107, 112, 54))


def denoiser_hits(data, short_only=False):
    """Scan text and binaries. The three-character legacy prefix is checked in
    readable strings so incidental bytes in binary weights do not cause failures."""
    hits = []
    lower = data.lower()
    binary = b"\x00" in data
    if not short_only:
        for encoding in ("ascii", "utf-16le"):
            n = lower.count(FULL.encode(encoding))
            if n:
                hits.append((encoding, n))
    return hits + short_hits(data, binary)


def short_hits(data, binary):
    lower = data.lower()
    hits = []
    if not binary:
        n = lower.count(SHORT.encode("ascii"))
        if n:
            hits.append(("ascii", n))
        return hits
    # Binary weights can coincidentally contain three matching bytes.
    def count(text):
        total = 0
        for token in re.findall(r"[A-Za-z0-9_]+", text):
            if SHORT in token.lower() and "_" in token:
                total += token.lower().count(SHORT)
        return total

    ascii_n = sum(count(chunk.decode("ascii"))
                  for chunk in re.findall(rb"[ -~]{3,}", data))
    wide_n = 0
    for offset in (0, 1):
        for chunk in re.findall(rb"(?:[ -~]\x00){3,}", data[offset:]):
            wide_n += count(chunk.decode("utf-16le"))
    if ascii_n:
        hits.append(("ascii", ascii_n))
    if wide_n:
        hits.append(("utf-16le", wide_n))
    return hits


def name_bad(name):
    low = name.lower()
    return FULL in low or SHORT in low


class Checker:
    def __init__(self):
        self.failed = False
        self.count = 0

    def fail(self, label, detail):
        self.failed = True
        print(f"FAIL {label}: {detail}")

    def content(self, label, name, data, depth=0):
        self.count += 1
        if name_bad(name):
            self.fail(label, "internal denoiser name in file name")
        hits = denoiser_hits(data)
        if hits:
            self.fail(label, f"internal denoiser name in contents {hits}")
        if name.lower().endswith((".zip", ".pt", ".npz")):
            stream = io.BytesIO(data)
            if zipfile.is_zipfile(stream):
                if depth >= 4:
                    self.fail(label, "nested archive too deep to inspect")
                    return
                with zipfile.ZipFile(stream) as z:
                    self.archive(label, z, depth + 1)

    def archive(self, label, z, depth=0):
        for e in z.infolist():
            self.content(f"{label}!{e.filename}", e.filename,
                         b"" if e.is_dir() else z.read(e), depth)

    def path(self, p):
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    self.content(str(f), f.relative_to(p).as_posix(), f.read_bytes())
        elif not p.is_file():
            self.fail(str(p), "file not found")
        elif zipfile.is_zipfile(p):
            if name_bad(p.name):
                self.fail(str(p), "internal denoiser name in archive name")
            with zipfile.ZipFile(p) as z:
                self.archive(str(p), z)
        else:
            self.content(str(p), p.name, p.read_bytes())


def self_test():
    for term in (FULL, SHORT + "_weights"):
        for data in (term.encode(), term.upper().encode(),
                     term.encode("utf-16le") + b"\x00\x00",
                     b"\xff" + term.encode("utf-16le") + b"\x00\x00"):
            if not denoiser_hits(data):
                raise AssertionError("public name scanner missed a forbidden string")
        if not name_bad("folder/" + term + ".txt"):
            raise AssertionError("public name scanner missed a forbidden file name")
    if denoiser_hits(b"OpenNR Denoiser\n") or name_bad("opennr_denoiser_v1.onrd"):
        raise AssertionError("public name scanner rejected a public name")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    self_test()
    c = Checker()
    if (REPO / ".git").exists():
        raw = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO)
        files = sorted(set(x for x in raw.decode("utf-8").split("\0") if x))
    else:
        files = [p.relative_to(REPO).as_posix() for p in REPO.rglob("*")
                 if p.is_file() and not any(part in ("build", "tmp", ".git", "__pycache__")
                                            for part in p.relative_to(REPO).parts)]
    for f in files:
        p = REPO / f
        if p.is_file():
            c.content(f, f, p.read_bytes())
    for p in a.paths:
        c.path(pathlib.Path(p))
    print("PUBLIC_NAMES", "FAIL" if c.failed else "PASS", f"({c.count} files)")
    return 1 if c.failed else 0


if __name__ == "__main__":
    sys.exit(main())
