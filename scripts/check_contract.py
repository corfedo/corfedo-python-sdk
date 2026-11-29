"""Verifies the pinned public API contract against its lock file and that generated models are current."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def main() -> int:
    lock = json.loads((root / "contracts/api-v1.lock.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256((root / "contracts/api-v1.json").read_bytes()).hexdigest()
    if actual != lock["sha256"]:
        print(f"contracts/api-v1.json SHA-256 {actual} does not match the lock file {lock['sha256']}.", file=sys.stderr)
        return 1
    for name in ("contracts/LICENSE", "contracts/NOTICE"):
        (root / name).read_bytes()
    generator = subprocess.run([sys.executable, str(root / "scripts/generate_contract.py"), "--check"], check=False)
    if generator.returncode != 0:
        return generator.returncode
    print("Contract matches its lock file; generated models are current.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
