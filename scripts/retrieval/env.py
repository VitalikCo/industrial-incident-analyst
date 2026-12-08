"""Load an optional ``.env`` file into ``os.environ`` (no third-party dependency).

The scripts resolve endpoints in the order CLI flag > environment variable >
``configs/*.yaml``. A ``.env`` file is a convenience for the environment-variable
layer only, so values that are already exported in the process environment are
never overwritten.

The file is optional: a missing ``.env`` is not an error. It is loaded by the
command-line entry points (``scripts/run_answers.py`` and friends) rather than by
the client classes, so library behaviour stays deterministic for tests.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = ROOT / ".env"


def _unquote(value: str) -> str:
    """Strip one layer of matching single or double quotes."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def parse_env_file(path: Path) -> dict[str, str]:
    """Return the ``KEY=VALUE`` pairs of an env file.

    Blank lines and ``#`` comments are skipped, a leading ``export `` is
    tolerated, and one layer of surrounding quotes is removed. Lines without an
    ``=`` are ignored rather than raising, so a stray line never breaks a run.
    """
    values: dict[str, str] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        values[key] = _unquote(value.strip())
    return values


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """Load ``path`` (default ``<project root>/.env``) into ``os.environ``.

    Returns the variables that were applied, which is empty when the file does
    not exist or when every key is already set. Existing environment variables
    keep precedence over the file.
    """
    env_path = Path(path) if path is not None else DEFAULT_ENV_FILE
    if not env_path.is_file():
        return {}
    applied: dict[str, str] = {}
    for key, value in parse_env_file(env_path).items():
        if key in os.environ:
            continue
        os.environ[key] = value
        applied[key] = value
    return applied
