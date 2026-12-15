# Status

## 2026-12-15 17:29 EST — T00 kickoff

- Owner: local Codex session.
- Dependency evidence: specification starter exists; no Git repository or prior status file.
- Scope: initialize a private-ready local repository and fixture-only CLI scaffold.
- Files: `STATUS.md`, `.gitignore`, `pyproject.toml`, `uv.lock`, `src/`, `tests/`, `configs/`, `.github/workflows/`.
- Next checkpoint: verify install, lint, tests, CLI help, ignores, and Git commit. GitHub remote awaits valid authentication.
- Machine: macOS arm64; 808 GiB available at kickoff. Python 3.11 availability to be verified.

## T00 checkpoint

- Python 3.11.17 available through uv. `UV_CACHE_DIR=.uv-cache uv lock --python 3.11` failed because this session cannot resolve pypi.org. There is no verified `uv.lock`; dependency install, Ruff and pytest remain blocked.
- GitHub CLI authentication for `vito-zbw` is invalid. Remote creation and push require reauthentication.
- Next action: reauthenticate `gh`, restore package access, run `UV_CACHE_DIR=.uv-cache uv lock --python 3.11`, `uv sync --frozen`, Ruff and pytest, then create a private empty repository and push the reviewed local commit.
- `git init -b main` failed with `.../.git: Operation not permitted` under this environment's read-only `.git` restriction. No commit or remote exists. This requires a session with Git metadata write access.
- Verified directly with installed CPython 3.11.17: `python -m compileall -q src tests`, `python -m routebench.cli --help`, and `python -m routebench.cli doctor` passed. Doctor reported arm64 and 867325730816 free bytes. No pytest or Ruff test was run.
- Run IDs and measured ETA: none; no empirical run started. Next checkpoint: enable Git metadata writes, package resolution and GitHub authentication, then complete T00 gates. T00 remains open.

## 2026-12-15 17:36 EST — local setup restored

- User initialized Git on `main` and ran `UV_CACHE_DIR="$PWD/.uv-cache" uv lock --python 3.11`, `uv sync --frozen`, `uv run ruff check .`, and `uv run pytest -q -m 'not live'`. Lock resolved 8 packages, lint passed, 1 test passed.
- Ignores verified for environment files, data, artifacts, virtual environment and uv cache. Public CLI currently supports `doctor` only; benchmark tickets remain open.
- GitHub CLI still reports invalid authentication. Next action: local initial commit, then authenticate `gh`, create private remote and push. No experiment run IDs or ETA yet.
