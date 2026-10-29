#!/usr/bin/env python3
"""License gate for Anchora.

Two checks, both must pass for a release:

1. --installed <vcpkg_installed/<triplet>>: every installed package's copyright file is
   scanned for copyleft licenses (GPL, LGPL, AGPL). Hits must be listed in
   scripts/license_allowlist.txt with a reason (for example a dual-licensed package
   that we use under its permissive option).
2. --source <project dir>: our own source tree is scanned for text that suggests code
   was copied from copyleft projects (license headers, author lines of known GPL
   SLAM projects).

Exit code 0 = clean, 1 = findings, 2 = usage error.
"""
import argparse
import pathlib
import re
import sys

COPYLEFT = re.compile(
    r"GNU (LESSER |LIBRARY |AFFERO )?GENERAL PUBLIC LICENSE|\b(A|L)?GPL-?[23]|\bLGPL\b|\bAGPL\b",
    re.IGNORECASE,
)

# Strings that should never appear in Anchora sources. Matching is case-insensitive.
SOURCE_RED_FLAGS = [
    "GNU General Public License",
    "GNU Lesser General Public License",
    "ORB-SLAM",
    "Mur-Artal",
    "University of Zaragoza",
    "VINS-Mono",
    "HKUST Aerial Robotics",
    "Direct Sparse Odometry",
]
SOURCE_SUFFIXES = {".h", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".py", ".cmake", ".txt", ".ps1"}
SOURCE_DIRS = ["include", "src", "apps", "tests", "cmake", "scripts", "CMakeLists.txt"]


def load_allowlist(path: pathlib.Path) -> dict:
    allowed = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, reason = line.partition(" ")
            allowed[name] = reason.strip()
    return allowed


def check_installed(installed: pathlib.Path, allowlist: dict) -> int:
    share = installed / "share"
    if not share.is_dir():
        print(f"error: {share} not found", file=sys.stderr)
        return 2
    findings = 0
    for pkg_dir in sorted(p for p in share.iterdir() if p.is_dir()):
        copyright_file = pkg_dir / "copyright"
        if not copyright_file.exists():
            continue
        text = copyright_file.read_text(encoding="utf-8", errors="replace")
        hits = sorted({m.group(0) for m in COPYLEFT.finditer(text)})
        if not hits:
            continue
        if pkg_dir.name in allowlist:
            print(f"[allowed] {pkg_dir.name}: {', '.join(hits)} -- {allowlist[pkg_dir.name]}")
            continue
        findings += 1
        print(f"[COPYLEFT] {pkg_dir.name}: {', '.join(hits)}  ({copyright_file})")
    return findings


def check_source(root: pathlib.Path) -> int:
    findings = 0
    this_file = pathlib.Path(__file__).resolve()
    for entry in SOURCE_DIRS:
        base = root / entry
        files = [base] if base.is_file() else (base.rglob("*") if base.is_dir() else [])
        for f in files:
            if not f.is_file() or f.suffix not in SOURCE_SUFFIXES or f.resolve() == this_file:
                continue
            text = f.read_text(encoding="utf-8", errors="replace").lower()
            for flag in SOURCE_RED_FLAGS:
                if flag.lower() in text:
                    findings += 1
                    print(f"[SOURCE] {f.relative_to(root)}: contains '{flag}'")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--installed", type=pathlib.Path, help="vcpkg_installed/<triplet> directory")
    parser.add_argument("--source", type=pathlib.Path, help="project root to scan")
    parser.add_argument("--allowlist", type=pathlib.Path,
                        default=pathlib.Path(__file__).with_name("license_allowlist.txt"))
    args = parser.parse_args()
    if not args.installed and not args.source:
        parser.print_usage()
        return 2

    total = 0
    if args.installed:
        result = check_installed(args.installed, load_allowlist(args.allowlist))
        if result == 2 and not (args.installed / "share").is_dir():
            return 2
        total += result
    if args.source:
        total += check_source(args.source)

    print("license check:", "OK" if total == 0 else f"{total} finding(s)")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
