"""OpenAI-compatible chat-completions client for the answer pipeline."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from .tracing import ModelTracer, get_tracer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/llm.yaml"

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(content: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating code fences."""
    text = content.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    block = _JSON_BLOCK_RE.search(text)
    if block:
        try:
            parsed = json.loads(block.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    # Fall back to the first balanced {...} span.
    start = text.find("{")
    if start != -1:
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : index + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"Could not extract a JSON object from the LLM response: {text[:500]!r}")


class LLMClient:
    """Thin wrapper around an OpenAI-compatible chat completions endpoint.

    Configuration resolution order: constructor argument > environment variable
    (``{env_prefix}_BASE_URL``, ``{env_prefix}_MODEL``, ``{env_prefix}_API_KEY``)
    > the ``config_section`` block of ``configs/llm.yaml``.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        config_path: Path = DEFAULT_CONFIG,
        config_section: str = "llm",
        env_prefix: str = "LLM",
        default_temperature: float = 0.2,
        default_max_tokens: int = 3000,
        tracer: ModelTracer | None = None,
    ) -> None:
        config = self._load_config(config_path, config_section)
        self.base_url = (
            base_url or os.environ.get(f"{env_prefix}_BASE_URL") or config.get("base_url") or ""
        )
        self.model = model or os.environ.get(f"{env_prefix}_MODEL") or config.get("model") or ""
        self.api_key = (
            api_key
            or os.environ.get(f"{env_prefix}_API_KEY")
            or config.get("api_key")
            or "not-needed"
        )
        if not self.base_url or not self.model:
            raise ValueError(
                "LLM endpoint is not configured. Set the "
                f"{env_prefix}_BASE_URL and {env_prefix}_MODEL environment variables "
                f"(or fill the '{config_section}' section of {config_path})."
            )
        self.temperature = float(config.get("temperature", default_temperature))
        self.max_tokens = int(config.get("max_tokens", default_max_tokens))
        self.timeout_seconds = float(config.get("timeout_seconds", 180))
        self.max_retries = int(config.get("max_retries", 3))
        self.enable_thinking = bool(config.get("enable_thinking", False))
        # Every chat call is traced: latency, provider token usage and cost.
        self.tracer = tracer if tracer is not None else get_tracer()
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_seconds,
        )

    @staticmethod
    def _load_config(config_path: Path, section: str = "llm") -> dict[str, Any]:
        if not Path(config_path).is_file():
            return {}
        with Path(config_path).open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream) or {}
        return (data.get(section) or {}) if isinstance(data, dict) else {}

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        """Call the chat completions endpoint and return a parsed JSON object.

        Each HTTP attempt is traced separately, so a retried call appears as
        several records with ``attempt`` 1, 2, ... rather than one inflated
        latency. JSON extraction happens outside the span: a malformed reply is
        a parsing failure, not a slow model call.
        """
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                request_options: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                if not self.enable_thinking:
                    # Qwen3 "thinking" models can spend the whole output budget on reasoning
                    # and return an empty content; vLLM disables it per request.
                    request_options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                with self.tracer.model_call(
                    "chat",
                    model=self.model,
                    base_url=self.base_url,
                    attempt=attempt + 1,
                    input_items=2,
                    input_chars=len(system) + len(user),
                ) as span:
                    span.add_details(
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        enable_thinking=self.enable_thinking,
                    )
                    response = self._client.chat.completions.create(**request_options)
                    span.record_usage(getattr(response, "usage", None))
                    span.add_details(
                        response_model=getattr(response, "model", None),
                        finish_reason=getattr(response.choices[0], "finish_reason", None),
                    )
                    content = response.choices[0].message.content or ""
                return _extract_json(content)
            except Exception as exc:  # noqa: BLE001 - retry any transient failure
                last_error = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
        raise RuntimeError(f"LLM request failed after {self.max_retries} attempts: {last_error}") from last_error


class JudgeClient(LLMClient):
    """LLM client for the ``llm_as_a_judge`` section of ``configs/llm.yaml``.

    Defaults differ from the answer pipeline: temperature 0.0 for reproducible
    scoring and a much larger output budget, because reasoning models such as
    gpt-oss-120b spend most of their completion tokens on hidden reasoning and
    return empty content when the budget runs out.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        config_path: Path = DEFAULT_CONFIG,
        tracer: ModelTracer | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            config_path=config_path,
            config_section="llm_as_a_judge",
            env_prefix="JUDGE",
            default_temperature=0.0,
            default_max_tokens=8000,
            tracer=tracer,
        )
