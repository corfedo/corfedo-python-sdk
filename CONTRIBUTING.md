# Contributing

The SDK uses [uv](https://docs.astral.sh/uv/) and supports Python 3.11 and later; CI tests 3.11 and 3.14.

```sh
uv sync --locked --extra pydantic-ai --extra langchain --extra agent-framework --extra agentscope
uv run python scripts/check_contract.py
uv run python scripts/check_version.py
uv run ruff check && uv run ruff format --check
uv run pyright
uv run pytest
```

The `trpc-agent` extra cannot share an environment with the `agentscope` extra, so its adapter is checked in a second
environment:

```sh
uv sync --locked --extra trpc-agent
uv run --no-sync pyright -p pyrightconfig.trpc-agent.json
uv run --no-sync pytest -o addopts="" tests/frameworks/trpc_agent
```

Dependencies are locked in `uv.lock`. After changing a dependency in `pyproject.toml`, run `uv lock` and commit the
updated lock file. CI syncs in locked mode and fails on a stale lock file.

The models in `src/corfedo/models/_generated.py` are generated from `contracts/api-v1.json` by
`scripts/generate_contract.py`. Change the contract and regenerate instead of editing generated files.

The package version is `version` in `pyproject.toml`, recorded in `uv.lock` and `CHANGELOG.md`. Releases are built
from `v<version>` tags.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) as described in the
[organization contributing guide](https://github.com/corfedo/.github/blob/main/CONTRIBUTING.md#commit-messages).
Pull requests and security reports follow the same guide.

Contributions are licensed under Apache-2.0, the license of this repository. No contributor license agreement is
required.
