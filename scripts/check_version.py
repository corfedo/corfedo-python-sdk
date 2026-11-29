"""Verifies that the package version is a canonical release or pre-release version, that ``uv.lock``
records it, and, given a release tag, that the tag is ``v`` followed by that version.

Usage: python scripts/check_version.py [tag]
"""

import re
import sys
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def main() -> int:
    version: str = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)((a|b|rc)(0|[1-9][0-9]*))?", version):
        print(f"Version {version} is not a canonical X.Y.Z[aN|bN|rcN] version.", file=sys.stderr)
        return 1
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    locked = [package["version"] for package in lock["package"] if package["name"] == "corfedo"]
    if locked != [version]:
        print(f"uv.lock records corfedo {locked}, not {version}; run uv lock.", file=sys.stderr)
        return 1
    if len(sys.argv) > 1 and sys.argv[1] != f"v{version}":
        print(f"Release tag {sys.argv[1]} does not match version {version}.", file=sys.stderr)
        return 1
    print(f"Version {version} is consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
