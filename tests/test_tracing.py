"""Unit tests for model-call tracing: latency, token usage and cost.

No network access: the LLM, embedding and reranker HTTP calls are served by
fakes, so these tests need no running Qdrant, Ollama or reranker service.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from retrieval.embeddings import Embedder
from retrieval.llm import JudgeClient, LLMClient
from retrieval.reranker import RerankerClient
from retrieval.tracing import (
    ModelCallRecord,
    ModelPricing,
    ModelTracer,
    PriceTable,
    TokenUsage,
    configure_tracer,
    extract_usage,
    format_trace_line,
    get_tracer,
    reset_tracer,
    summarize,
    trace_scope,
)

RECORD_FIELDS = {
    "trace_id",
    "span_id",
    "parent_id",
    "operation",
    "model",
    "base_url",
    "started_at_utc",
    "finished_at_utc",
    "latency_ms",
    "status",
    "attempt",
    "error_type",
    "error_message",
    "tokens",
    "input_items",
    "input_chars",
    "pricing_known",
    "cost",
    "currency",
    "details",
}


@pytest.fixture(autouse=True)
def _fresh_tracer() -> None:
    """Give every test its own process-wide tracer."""
    reset_tracer()


def _record(
    latency_ms: float,
    *,
    operation: str = "chat",
    model: str = "openai/gpt-oss-120b",
    cost: float = 0.0,
    status: str = "ok",
    tokens: TokenUsage | None = None,
) -> ModelCallRecord:
    return ModelCallRecord(
        trace_id="trace",
        span_id="span",
        operation=operation,
        model=model,
        started_at_utc="2026-01-01T00:00:00+00:00",
        finished_at_utc="2026-01-01T00:00:01+00:00",
        latency_ms=latency_ms,
        status=status,
        cost=cost,
        currency="RUB",
        pricing_known=True,
        tokens=tokens
        or TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110, source="provider"),
    )


def _usage(prompt: int, completion: int, cached: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached) if cached else None,
    )


def _chat_response(content: str, usage: Any = None, model: str = "qwen3.8-27b") -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=usage,
        model=model,
    )


class _FakeCompletions:
    """Serves canned chat replies; an ``Exception`` entry is raised instead."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)

    def create(self, **kwargs: Any) -> Any:
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _patch_openai(monkeypatch: pytest.MonkeyPatch, module: str, fake: Any) -> None:
    """Replace the SDK client constructor used by *module* with *fake*."""
    monkeypatch.setattr(f"{module}.OpenAI", lambda **kwargs: fake)


# --------------------------------------------------------------------------- pricing


def test_pricing_splits_billable_and_cached_input() -> None:
    pricing = ModelPricing(input_per_1m=2.85, output_per_1m=17.77, cached_input_per_1m=2.85)
    tokens = TokenUsage(
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        cached_tokens=400_000,
        total_tokens=2_000_000,
        source="provider",
    )
    # 600k billable input + 400k cached read + 1M output.
    assert pricing.cost(tokens) == pytest.approx(0.6 * 2.85 + 0.4 * 2.85 + 17.77)


def test_judge_model_uses_the_configured_paid_price() -> None:
    pricing, known = PriceTable.load().resolve("openai/gpt-oss-120b")
    assert known is True
    assert pricing.input_per_1m == 2.85
    assert pricing.output_per_1m == 17.77
    assert pricing.cached_input_per_1m == 2.85


def test_local_models_are_priced_at_zero_but_known() -> None:
    prices = PriceTable.load()
    tokens = TokenUsage(
        prompt_tokens=10_000, completion_tokens=10_000, total_tokens=20_000, source="provider"
    )
    for model in ("qwen3.8-27b", "bge-m3", "BAAI/bge-reranker-v2-m3"):
        pricing, known = prices.resolve(model)
        assert known is True, model
        assert pricing.cost(tokens) == 0.0, model


def test_model_tag_resolves_to_its_base_name() -> None:
    # Ollama reports "bge-m3:latest" for the configured "bge-m3".
    pricing, known = PriceTable.load().resolve("bge-m3:latest")
    assert known is True
    assert pricing.input_per_1m == 0.0


def test_unknown_model_is_flagged_instead_of_silently_free() -> None:
    tracer = ModelTracer(prices=PriceTable.load())
    with tracer.model_call("chat", model="mystery-model") as span:
        span.record_usage({"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110})
    (record,) = tracer.records()
    assert record.pricing_known is False
    assert record.cost == 0.0
    assert tracer.summary()["unknown_pricing_models"] == ["mystery-model"]


def test_extract_usage_reads_objects_and_mappings() -> None:
    extracted = extract_usage(_usage(120, 30, cached=40))
    assert (extracted.prompt_tokens, extracted.completion_tokens) == (120, 30)
    assert extracted.cached_tokens == 40
    assert extracted.total_tokens == 150
    assert extracted.source == "provider"
    # The reranker reports prompt tokens only: a cross-encoder has no output tokens.
    reranker = extract_usage({"prompt_tokens": 131, "total_tokens": 131})
    assert (reranker.prompt_tokens, reranker.completion_tokens) == (131, 0)
    assert extract_usage(None).source == "unavailable"


# -------------------------------------------------------------------------- summary


def test_summarize_aggregates_calls_tokens_cost_and_latency() -> None:
    summary = summarize(
        [_record(100.0, cost=0.5), _record(300.0, cost=0.25), _record(200.0, cost=0.25)]
    )
    assert summary["calls"] == 3
    assert summary["failed_calls"] == 0
    assert summary["cost"] == 1.0
    assert summary["currency"] == "RUB"
    assert summary["tokens"] == {"prompt": 300, "completion": 30, "cached": 0, "total": 330}
    assert summary["latency_ms"]["total"] == 600.0
    assert summary["latency_ms"]["mean"] == 200.0
    assert summary["latency_ms"]["max"] == 300.0
    # Sorted latencies [100, 200, 300]: p50 = 200, p95 = 200 + 0.9 * (300 - 200) = 290.
    assert summary["latency_ms"]["p50"] == 200.0
    assert summary["latency_ms"]["p95"] == 290.0


def test_summarize_groups_by_operation_and_model() -> None:
    summary = summarize(
        [
            _record(10.0, operation="chat", model="openai/gpt-oss-120b", cost=0.02),
            _record(5.0, operation="embeddings", model="bge-m3"),
            _record(7.0, operation="rerank", model="BAAI/bge-reranker-v2-m3"),
        ]
    )
    assert set(summary["by_operation"]) == {"chat", "embeddings", "rerank"}
    assert summary["by_operation"]["chat"]["cost"] == 0.02
    assert summary["by_operation"]["embeddings"]["cost"] == 0.0
    assert summary["by_model"]["bge-m3"]["calls"] == 1
    assert summary["by_model"]["openai/gpt-oss-120b"]["currency"] == "RUB"


def test_summarize_of_no_calls_is_empty_but_well_formed() -> None:
    summary = summarize([])
    assert summary["calls"] == 0
    assert summary["cost"] == 0.0
    assert summary["latency_ms"]["total"] == 0.0
    assert summary["by_operation"] == {}
    assert summary["by_model"] == {}


def test_format_trace_line_reports_latency_tokens_and_cost() -> None:
    line = format_trace_line(summarize([_record(250.0, cost=0.0123)]))
    assert "latency=250ms" in line
    assert "tokens=100/10" in line
    assert "cost=0.012300 RUB" in line
    assert "calls=1" in line


# ---------------------------------------------------------------- tracer mechanics


def test_failed_call_is_recorded_and_reraised() -> None:
    tracer = ModelTracer()
    with (
        pytest.raises(RuntimeError, match="boom"),
        tracer.model_call("chat", model="openai/gpt-oss-120b"),
    ):
        raise RuntimeError("boom")
    (record,) = tracer.records()
    assert record.status == "error"
    assert record.error_type == "RuntimeError"
    assert record.error_message == "boom"
    assert record.tokens.source == "unavailable"
    summary = tracer.summary()
    assert summary["failed_calls"] == 1
    assert summary["calls_without_usage"] == 1


def test_sink_writes_one_json_line_per_call_without_prompt_text(tmp_path: Path) -> None:
    sink = tmp_path / "traces" / "run.jsonl"
    tracer = ModelTracer(sink=sink)
    with tracer.model_call("chat", model="openai/gpt-oss-120b", input_chars=42):
        pass
    with tracer.model_call("embeddings", model="bge-m3"):
        pass
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert [row["operation"] for row in rows] == ["chat", "embeddings"]
    assert rows[0]["input_chars"] == 42
    # The record schema cannot carry prompt or completion text.
    assert set(rows[0]) == RECORD_FIELDS


def test_sink_appends_on_resume_and_truncates_otherwise(tmp_path: Path) -> None:
    sink = tmp_path / "traces.jsonl"
    with ModelTracer(sink=sink).model_call("chat", model="bge-m3"):
        pass
    with ModelTracer(sink=sink, append=True).model_call("chat", model="bge-m3"):
        pass
    assert len(sink.read_text(encoding="utf-8").splitlines()) == 2
    with ModelTracer(sink=sink).model_call("chat", model="bge-m3"):
        pass
    assert len(sink.read_text(encoding="utf-8").splitlines()) == 1


def test_trace_scope_groups_calls_under_one_trace_id() -> None:
    tracer = ModelTracer()
    with trace_scope("Q001"):
        with tracer.model_call("chat", model="bge-m3"):
            pass
        with tracer.model_call("rerank", model="BAAI/bge-reranker-v2-m3"):
            pass
    with tracer.model_call("chat", model="bge-m3"):
        pass
    assert len(tracer.records_for("Q001")) == 2
    assert tracer.records()[2].trace_id == tracer.run_id


def test_configure_tracer_installs_the_process_wide_tracer(tmp_path: Path) -> None:
    sink = tmp_path / "global.jsonl"
    tracer = configure_tracer(sink)
    assert get_tracer() is tracer
    with get_tracer().model_call("chat", model="bge-m3"):
        pass
    assert sink.is_file()
    assert tracer.summary()["calls"] == 1


def test_write_summary_writes_the_report(tmp_path: Path) -> None:
    tracer = ModelTracer()
    with tracer.model_call("chat", model="openai/gpt-oss-120b") as span:
        span.record_usage(_usage(1_000, 500))
    destination = tracer.write_summary(tmp_path / "summary.json")
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["calls"] == 1
    assert report["tokens"]["prompt"] == 1_000
    assert report["all_pricing_known"] is True


# ------------------------------------------------------------------ client wiring


def test_llm_client_traces_a_chat_call_with_provider_usage(monkeypatch) -> None:
    completions = _FakeCompletions([_chat_response('{"ok": true}', usage=_usage(1200, 300))])
    _patch_openai(
        monkeypatch, "retrieval.llm", SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )
    tracer = ModelTracer()
    client = LLMClient(
        base_url="http://localhost:8000/v1",
        model="qwen3.8-27b",
        api_key="test",
        config_path=Path("nonexistent-llm.yaml"),
        tracer=tracer,
    )
    assert client.chat_json("system prompt", "user prompt") == {"ok": True}
    (record,) = tracer.records()
    assert record.operation == "chat"
    assert record.status == "ok"
    assert (record.tokens.prompt_tokens, record.tokens.completion_tokens) == (1200, 300)
    assert record.tokens.source == "provider"
    assert record.input_chars == len("system prompt") + len("user prompt")
    assert record.details["response_model"] == "qwen3.8-27b"
    # The answer model is free for this project, but its price is known (0.0).
    assert record.pricing_known is True
    assert record.cost == 0.0


def test_llm_client_traces_every_retry_attempt(monkeypatch) -> None:
    monkeypatch.setattr("retrieval.llm.time.sleep", lambda _seconds: None)
    completions = _FakeCompletions(
        [RuntimeError("connection reset"), _chat_response('{"ok": true}', usage=_usage(10, 5))]
    )
    _patch_openai(
        monkeypatch, "retrieval.llm", SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )
    tracer = ModelTracer()
    client = LLMClient(
        base_url="http://localhost:8000/v1",
        model="qwen3.8-27b",
        api_key="test",
        config_path=Path("nonexistent-llm.yaml"),
        tracer=tracer,
    )
    assert client.chat_json("s", "u") == {"ok": True}
    failed, succeeded = tracer.records()
    assert (failed.status, failed.attempt) == ("error", 1)
    assert failed.error_type == "RuntimeError"
    assert (succeeded.status, succeeded.attempt) == ("ok", 2)


def test_judge_client_is_traced_and_paid(monkeypatch) -> None:
    completions = _FakeCompletions(
        [_chat_response('{"incidents": []}', usage=_usage(1_000_000, 1_000_000))]
    )
    _patch_openai(
        monkeypatch, "retrieval.llm", SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )
    tracer = ModelTracer()
    judge = JudgeClient(
        base_url="https://judge.example/v1",
        model="openai/gpt-oss-120b",
        api_key="test",
        config_path=Path("nonexistent-llm.yaml"),
        tracer=tracer,
    )
    assert judge.chat_json("s", "u") == {"incidents": []}
    (record,) = tracer.records()
    assert record.model == "openai/gpt-oss-120b"
    assert record.pricing_known is True
    # 1M input tokens at 2.85 + 1M output tokens at 17.77.
    assert record.cost == pytest.approx(2.85 + 17.77)


def test_embedder_traces_the_batch_with_provider_usage(monkeypatch) -> None:
    vectors = [[0.1, 0.2], [0.3, 0.4]]

    class _FakeEmbeddings:
        def create(self, model: str, input: list[str]) -> Any:
            assert model == "bge-m3"
            return SimpleNamespace(
                data=[SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vectors)],
                usage=SimpleNamespace(prompt_tokens=15, total_tokens=15),
                model="bge-m3",
            )

    _patch_openai(
        monkeypatch, "retrieval.embeddings", SimpleNamespace(embeddings=_FakeEmbeddings())
    )
    tracer = ModelTracer()
    embedder = Embedder(base_url="http://localhost:11434/v1", model="bge-m3", tracer=tracer)
    assert embedder.embed(["a", "b"]) == vectors
    (record,) = tracer.records()
    assert record.operation == "embeddings"
    assert record.input_items == 2
    assert record.tokens.prompt_tokens == 15
    assert record.tokens.completion_tokens == 0
    assert record.tokens.source == "provider"
    assert record.cost == 0.0


def test_reranker_traces_the_usage_the_service_reports(monkeypatch) -> None:
    payload = {
        "object": "rerank",
        "results": [
            {"relevance_score": 0.98, "index": 0},
            {"relevance_score": 0.05, "index": 1},
        ],
        "model": "BAAI/bge-reranker-v2-m3",
        "usage": {"prompt_tokens": 131, "total_tokens": 131},
        "id": "infinity-test",
    }

    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return payload

    monkeypatch.setattr("retrieval.reranker.requests.post", lambda *args, **kwargs: _FakeResponse())
    tracer = ModelTracer()
    client = RerankerClient(base_url="http://localhost:7997", tracer=tracer)
    results = client.rerank("Why is the sky blue?", ["doc one", "doc two"])
    assert [item["index"] for item in results] == [0, 1]
    (record,) = tracer.records()
    assert record.operation == "rerank"
    assert record.tokens.prompt_tokens == 131
    assert record.tokens.completion_tokens == 0
    assert record.tokens.source == "provider"
    assert record.details["request_id"] == "infinity-test"
    assert record.input_items == 2
    assert record.cost == 0.0
