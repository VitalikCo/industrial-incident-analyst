"""Contract for the optional ``.env`` loader (``retrieval/env.py``).

No network access: the loader only touches ``os.environ`` and a temp file.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from retrieval.env import DEFAULT_ENV_FILE, ROOT, load_env_file, parse_env_file


def _register_cleanup(monkeypatch: pytest.MonkeyPatch, *keys: str) -> None:
    """Make sure the loader's writes are removed again after the test."""
    for key in keys:
        monkeypatch.delenv(key, raising=False)


def test_parse_env_file_skips_comments_blanks_and_quotes(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n"
        "\n"
        "PLAIN=value\n"
        "export EXPORTED=value2\n"
        'QUOTED="http://localhost:6333"\n'
        "SINGLE='abc'\n"
        "NO_EQUALS_LINE\n"
        "EMPTY=\n",
        encoding="utf-8",
    )

    assert parse_env_file(env_file) == {
        "PLAIN": "value",
        "EXPORTED": "value2",
        "QUOTED": "http://localhost:6333",
        "SINGLE": "abc",
        "EMPTY": "",
    }


def test_load_env_file_sets_variables_that_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register_cleanup(monkeypatch, "IIA_TEST_URL", "IIA_TEST_MODEL")
    env_file = tmp_path / ".env"
    env_file.write_text("IIA_TEST_URL=http://localhost:7997\nIIA_TEST_MODEL=some-model\n", encoding="utf-8")

    applied = load_env_file(env_file)

    assert os.environ["IIA_TEST_URL"] == "http://localhost:7997"
    assert os.environ["IIA_TEST_MODEL"] == "some-model"
    assert applied == {"IIA_TEST_URL": "http://localhost:7997", "IIA_TEST_MODEL": "some-model"}


def test_load_env_file_never_overrides_the_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IIA_TEST_URL", "http://exported:1234")
    env_file = tmp_path / ".env"
    env_file.write_text("IIA_TEST_URL=http://from-file:7997\n", encoding="utf-8")

    applied = load_env_file(env_file)

    assert os.environ["IIA_TEST_URL"] == "http://exported:1234"
    assert applied == {}


def test_missing_env_file_is_not_an_error(tmp_path: Path) -> None:
    assert load_env_file(tmp_path / "does-not-exist.env") == {}


def test_default_env_file_is_the_project_root() -> None:
    assert DEFAULT_ENV_FILE == ROOT / ".env"


def test_cli_flag_still_wins_over_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented order is CLI flag > environment variable > configs/*.yaml."""
    _register_cleanup(monkeypatch, "LLM_BASE_URL", "LLM_MODEL")
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_BASE_URL=http://from-file/v1\nLLM_MODEL=file-model\n", encoding="utf-8")
    load_env_file(env_file)

    from retrieval.llm import LLMClient

    client = LLMClient(
        base_url="http://from-cli/v1",
        model="cli-model",
        config_path=tmp_path / "nonexistent-llm.yaml",
    )

    assert client.base_url == "http://from-cli/v1"
    assert client.model == "cli-model"


def test_llm_client_reads_the_values_loaded_from_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register_cleanup(monkeypatch, "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_BASE_URL=http://from-file/v1\nLLM_MODEL=file-model\nLLM_API_KEY=secret\n",
        encoding="utf-8",
    )
    load_env_file(env_file)

    from retrieval.llm import LLMClient

    client = LLMClient(config_path=tmp_path / "nonexistent-llm.yaml")

    assert client.base_url == "http://from-file/v1"
    assert client.model == "file-model"
    assert client.api_key == "secret"
