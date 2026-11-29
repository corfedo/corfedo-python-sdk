"""Builds a preview package whose version comes from the sources, for testing builds before a release.

The version is the release's X.Y.Z with ``.dev0+s`` and the first 16 hex digits of the source identity, such as
``0.1.0.dev0+s1f0a4a5e5e7d562e``: the SHA-256 over each source file's relative path and SHA-256, in path order. The
sources are the files Git tracks or would track, so the same sources give the same version. The wheel, the sdist and
``manifest.json`` go to ``artifacts/packages/<version>/``. Versions are immutable: a second run with the same sources
checks the files it built and prints them again.

Usage: python3 scripts/prepare_package.py
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def digest(paths: list[str]) -> str:
    value = hashlib.sha256()
    for path in paths:
        value.update(f"{path}\0{hashlib.sha256((root / path).read_bytes()).hexdigest()}\n".encode())
    return value.hexdigest()


def main() -> int:
    listed = (
        subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        .stdout.decode()
        .split("\0")
    )
    files = sorted({path for path in listed if path and (root / path).is_file()})
    identity = digest(files)
    release: str = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    base = re.match(r"\d+\.\d+\.\d+", release)
    if base is None:
        print(f"Version {release} does not start with X.Y.Z.", file=sys.stderr)
        return 1
    version = f"{base.group(0)}.dev0+s{identity[:16]}"
    output = root / "artifacts" / "packages" / version
    manifest_path = output / "manifest.json"
    if output.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        packages: dict[str, str] = manifest["packages"]
        built = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in packages}
        if manifest["sourceIdentity"] != identity or built != packages:
            print(f"{output} does not match its manifest; package versions are immutable.", file=sys.stderr)
            return 1
    else:
        with tempfile.TemporaryDirectory(prefix="corfedo-python-package-") as directory:
            source = Path(directory)
            for path in files:
                (source / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / path, source / path)
            project = source / "pyproject.toml"
            text, count = re.subn(
                r'(?m)^version = "[^"]*"$', f'version = "{version}"', project.read_text(encoding="utf-8")
            )
            if count != 1:
                print("pyproject.toml must have one version line.", file=sys.stderr)
                return 1
            project.write_text(text, encoding="utf-8")
            staging = source / "dist"
            subprocess.run(["uv", "build", "--quiet", "--out-dir", str(staging), str(source)], check=True)
            output.mkdir(parents=True)
            for package in [*staging.glob("*.whl"), *staging.glob("*.tar.gz")]:
                shutil.copy2(package, output / package.name)
        packages = {
            package.name: hashlib.sha256(package.read_bytes()).hexdigest() for package in sorted(output.iterdir())
        }
        manifest = {
            "packageId": "corfedo",
            "version": version,
            "developmentPreview": True,
            "sourceIdentity": identity,
            "sourceIdentityKind": "sha256-of-sorted-relative-path-and-content-hash",
            "contractSha256": hashlib.sha256((root / "contracts" / "api-v1.json").read_bytes()).hexdigest(),
            "packages": packages,
            "sourceFiles": files,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name in packages:
        print(output / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
