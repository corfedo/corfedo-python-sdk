"""Builds the wheel, installs it into clean virtual environments with and without the extras and
runs the smoke script in each. Framework versions are constrained to the locked ones.

Usage: uv run python tests/package/check_wheel.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SMOKE = Path(__file__).with_name("smoke.py")


def run(*command: str | Path, cwd: Path = ROOT) -> str:
    return subprocess.run([str(part) for part in command], cwd=cwd, check=True, capture_output=True, text=True).stdout


def python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        run("uv", "build", "--wheel", "--out-dir", directory / "dist")
        [wheel] = (directory / "dist").glob("corfedo-*.whl")
        # The agentscope and trpc-agent extras cannot share an environment.
        for variant, extras in (
            ("base", ()),
            ("extras", ("pydantic-ai", "langchain", "agent-framework", "agentscope")),
            ("trpc-agent", ("trpc-agent",)),
        ):
            selected = [option for extra in extras for option in ("--extra", extra)]
            constraints = directory / f"{variant}-constraints.txt"
            constraints.write_text(
                run("uv", "export", "--locked", *selected, "--no-dev", "--no-hashes", "--no-emit-project")
            )
            requirement = f"{wheel}[{','.join(extras)}]" if extras else str(wheel)
            venv = directory / variant
            run("uv", "venv", "--quiet", venv)
            run("uv", "pip", "install", "--quiet", "--python", python(venv), "-c", constraints, requirement)
            # The smoke script runs outside the repository so it imports the installed wheel.
            print(run(python(venv), "-I", SMOKE, variant, cwd=directory).strip())


if __name__ == "__main__":
    main()
