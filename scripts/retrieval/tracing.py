"""Local-only tracing for every model call: latency, tokens and cost.

Every model call made by this project goes through one of three clients
(``LLMClient``/``JudgeClient``, ``Embedder``, ``RerankerClient``). Each of them
wraps its HTTP request in ``ModelTracer.model_call``, so every call produces one
``ModelCallRecord`` with a measured wall-clock latency, the token usage reported
by the provider, and the cost derived from ``configs/pricing.yaml``.

Design constraints:

- No new dependencies: the tracer is plain stdlib plus the pydantic/yaml stack
  the project already uses.
- Traces never contain prompt text, completion text or API keys. Only counts,
  character lengths, model names, timings and status are recorded.
- Tracing must never break a run: sink failures are reported once and ignored.
- ``chat_json`` keeps returning ``dict``, so tracing is a side channel and the
  existing fake clients in the tests stay valid.

Cost formula (see ``ModelPricing.cost``)::

    billable_input = max(prompt_tokens - cached_tokens, 0)
    cost = billable_input / 1e6 * input_per_1m
         + cached_tokens   / 1e6 * cached_input_per_1m
         + completion_tokens / 1e6 * output_per_1m

Models that are not listed in ``configs/pricing.yaml`` are billed at the
``default`` block (0 for this project) and flagged with
``pricing_known=false`` so a missing price is visible instead of silently free.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRICING_CONFIG = ROOT / "configs/pricing.yaml"
DEFAULT_TRACE_DIR = ROOT / "runs/traces"

Operation = Literal["chat", "embeddings", "rerank"]
CallStatus = Literal["ok", "error"]
UsageSource = Literal["provider", "unavailable"]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _get(raw: Any, key: str) -> Any:
    """Read *key* from a mapping or an object, tolerating ``None``."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw.get(key)
    return getattr(raw, key, None)


class TokenUsage(BaseModel):
    """Token counts for one model call, as reported by the provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    # "unavailable" means the server returned no usage; the counts are then
    # zeros and must not be read as "this call used no tokens".
    source: UsageSource = "unavailable"


def extract_usage(raw: Any) -> TokenUsage:
    """Build a :class:`TokenUsage` from an SDK ``usage`` object or JSON mapping.

    Accepts ``openai`` ``CompletionUsage``/``Usage`` objects (chat completions
    and embeddings) and the plain ``usage`` dict returned by the reranker
    service (``{"prompt_tokens": 131, "total_tokens": 131}``). Cross-encoder
    rerankers report no output tokens, so ``completion_tokens`` stays 0.
    """
    if raw is None:
        return TokenUsage(source="unavailable")
    prompt = int(_get(raw, "prompt_tokens") or 0)
    completion = int(_get(raw, "completion_tokens") or 0)
    total = int(_get(raw, "total_tokens") or 0)
    cached = int(_get(_get(raw, "prompt_tokens_details"), "cached_tokens") or 0)
    return TokenUsage(
        prompt_tokens=max(prompt, 0),
        completion_tokens=max(completion, 0),
        cached_tokens=max(min(cached, prompt), 0),
        total_tokens=max(total or prompt + completion, 0),
        source="provider",
    )


class ModelPricing(BaseModel):
    """Price per 1M tokens for one model, in ``currency`` units."""

    model_config = ConfigDict(extra="forbid")

    input_per_1m: float = Field(default=0.0, ge=0)
    output_per_1m: float = Field(default=0.0, ge=0)
    cached_input_per_1m: float = Field(default=0.0, ge=0)

    def cost(self, tokens: TokenUsage) -> float:
        """Return the cost of *tokens* under this price, in ``currency`` units."""
        cached = min(tokens.cached_tokens, tokens.prompt_tokens)
        billable_input = max(tokens.prompt_tokens - cached, 0)
        return (
            billable_input / 1_000_000 * self.input_per_1m
            + cached / 1_000_000 * self.cached_input_per_1m
            + tokens.completion_tokens / 1_000_000 * self.output_per_1m
        )


class PriceTable:
    """Model name -> :class:`ModelPricing`, loaded from ``configs/pricing.yaml``."""

    def __init__(
        self,
        models: dict[str, ModelPricing] | None = None,
        default: ModelPricing | None = None,
        currency: str = "RUB",
    ) -> None:
        self.models = {self._key(name): price for name, price in (models or {}).items()}
        self.default = default or ModelPricing()
        self.currency = currency

    @staticmethod
    def _key(name: str) -> str:
        return (name or "").strip().casefold()

    @classmethod
    def load(cls, config_path: Path = DEFAULT_PRICING_CONFIG) -> PriceTable:
        """Load the price table, falling back to an all-zero table when absent."""
        data: dict[str, Any] = {}
        path = Path(config_path)
        if path.is_file():
            with path.open("r", encoding="utf-8") as stream:
                loaded = yaml.safe_load(stream) or {}
            if isinstance(loaded, dict):
                data = loaded
        models = {
            name: ModelPricing.model_validate(value or {})
            for name, value in (data.get("models") or {}).items()
        }
        default = ModelPricing.model_validate(data.get("default") or {})
        return cls(models=models, default=default, currency=str(data.get("currency") or "RUB"))

    def resolve(self, model: str) -> tuple[ModelPricing, bool]:
        """Return ``(pricing, known)`` for *model*.

        Lookup order: exact name, case-insensitive name, then the base name
        before a ``:tag`` suffix (Ollama reports ``bge-m3:latest`` for the
        configured ``bge-m3``).
        """
        key = self._key(model)
        if key in self.models:
            return self.models[key], True
        base = key.split(":", 1)[0]
        if base in self.models:
            return self.models[base], True
        return self.default, False


class ModelCallRecord(BaseModel):
    """One traced model call. Contains no prompt, completion or credential text."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    span_id: str
    parent_id: str | None = None
    operation: Operation
    model: str
    base_url: str = ""
    started_at_utc: str
    finished_at_utc: str
    latency_ms: float = Field(ge=0)
    status: CallStatus = "ok"
    attempt: int = Field(default=1, ge=1)
    error_type: str | None = None
    error_message: str | None = None
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    input_items: int = Field(default=0, ge=0)
    input_chars: int = Field(default=0, ge=0)
    pricing_known: bool = False
    cost: float = 0.0
    currency: str = "RUB"
    details: dict[str, Any] = Field(default_factory=dict)


def _percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolated percentile of *values* (no numpy dependency)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _latency_block(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"total": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "total": round(sum(latencies), 1),
        "mean": round(sum(latencies) / len(latencies), 1),
        "p50": round(_percentile(latencies, 0.5), 1),
        "p95": round(_percentile(latencies, 0.95), 1),
        "max": round(max(latencies), 1),
    }


def _block(records: list[ModelCallRecord]) -> dict[str, Any]:
    return {
        "calls": len(records),
        "failed_calls": sum(1 for record in records if record.status == "error"),
        "calls_without_usage": sum(1 for record in records if record.tokens.source != "provider"),
        "latency_ms": _latency_block([record.latency_ms for record in records]),
        "tokens": {
            "prompt": sum(record.tokens.prompt_tokens for record in records),
            "completion": sum(record.tokens.completion_tokens for record in records),
            "cached": sum(record.tokens.cached_tokens for record in records),
            "total": sum(record.tokens.total_tokens for record in records),
        },
        "cost": round(sum(record.cost for record in records), 6),
    }


def summarize(records: list[ModelCallRecord]) -> dict[str, Any]:
    """Aggregate trace records into a cost/latency/token report block."""
    records = list(records)
    summary = _block(records)
    summary["currency"] = records[0].currency if records else "RUB"
    summary["all_pricing_known"] = all(record.pricing_known for record in records)
    summary["unknown_pricing_models"] = sorted(
        {record.model for record in records if not record.pricing_known}
    )
    by_operation: dict[str, Any] = {}
    for operation in ("chat", "embeddings", "rerank"):
        subset = [record for record in records if record.operation == operation]
        if subset:
            by_operation[operation] = _block(subset)
    summary["by_operation"] = by_operation
    by_model: dict[str, Any] = {}
    for model in sorted({record.model for record in records}):
        subset = [record for record in records if record.model == model]
        block = _block(subset)
        block["currency"] = subset[0].currency
        block["pricing_known"] = all(record.pricing_known for record in subset)
        by_model[model] = block
    summary["by_model"] = by_model
    return summary


def format_trace_line(summary: dict[str, Any]) -> str:
    """Render a cost/latency/token summary as one console line."""
    latency = summary.get("latency_ms") or {}
    tokens = summary.get("tokens") or {}
    return (
        f"latency={float(latency.get('total', 0.0)):.0f}ms "
        f"tokens={tokens.get('prompt', 0)}/{tokens.get('completion', 0)} "
        f"cost={float(summary.get('cost', 0.0)):.6f} {summary.get('currency', 'RUB')} "
        f"calls={summary.get('calls', 0)}"
    )


class CallSpan:
    """Mutable handle yielded by :meth:`ModelTracer.model_call`.

    Clients attach the provider-reported usage and a few non-sensitive details
    (response model, finish reason, item counts) before the span closes.
    """

    def __init__(
        self,
        *,
        trace_id: str,
        parent_id: str | None,
        operation: Operation,
        model: str,
        base_url: str,
        attempt: int,
        input_items: int,
        input_chars: int,
    ) -> None:
        self.trace_id = trace_id
        self.parent_id = parent_id
        self.operation = operation
        self.model = model
        self.base_url = base_url
        self.attempt = attempt
        self.input_items = input_items
        self.input_chars = input_chars
        self.usage = TokenUsage(source="unavailable")
        self.details: dict[str, Any] = {}

    def record_usage(self, raw: Any) -> None:
        """Capture provider token usage from an SDK object or JSON mapping."""
        self.usage = extract_usage(raw)

    def add_details(self, **kwargs: Any) -> None:
        """Attach non-sensitive metadata (never prompt or completion text)."""
        self.details.update({key: value for key, value in kwargs.items() if value is not None})


_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "model_trace_id", default=None
)


def current_trace_id() -> str | None:
    """Return the trace id of the enclosing :func:`trace_scope`, if any."""
    return _TRACE_ID.get()


@contextlib.contextmanager
def trace_scope(trace_id: str) -> Iterator[str]:
    """Group every model call inside the block under one ``trace_id``.

    Used to tie all model calls of one query (or one judge task) together. The
    value is a ``contextvars`` variable, so it works for the serial paths and
    must be set inside each worker function for ``ThreadPoolExecutor`` runs.
    """
    token = _TRACE_ID.set(str(trace_id))
    try:
        yield str(trace_id)
    finally:
        _TRACE_ID.reset(token)


class ModelTracer:
    """Thread-safe collector for :class:`ModelCallRecord` rows.

    Records are kept in memory and optionally appended to a JSONL sink (one
    line per call, flushed immediately so a crash keeps the trace). A broken
    sink never interrupts a run: the first failure prints a warning and the
    records stay in memory.
    """

    def __init__(
        self,
        sink: Path | str | None = None,
        *,
        append: bool = False,
        prices: PriceTable | None = None,
        enabled: bool = True,
    ) -> None:
        self.prices = prices or PriceTable.load()
        self.enabled = enabled
        self.run_id = f"run-{uuid.uuid4().hex[:12]}"
        self.sink = Path(sink) if sink else None
        self._records: list[ModelCallRecord] = []
        self._lock = threading.Lock()
        self._sink_warned = False
        if self.sink is not None:
            self.sink.parent.mkdir(parents=True, exist_ok=True)
            if not append:
                self.sink.write_text("", encoding="utf-8")

    @contextlib.contextmanager
    def model_call(
        self,
        operation: Operation,
        model: str,
        *,
        base_url: str = "",
        attempt: int = 1,
        input_items: int = 0,
        input_chars: int = 0,
        parent_id: str | None = None,
    ) -> Iterator[CallSpan]:
        """Trace one model request, recording latency, tokens and cost."""
        span = CallSpan(
            trace_id=current_trace_id() or self.run_id,
            parent_id=parent_id,
            operation=operation,
            model=model,
            base_url=base_url,
            attempt=attempt,
            input_items=input_items,
            input_chars=input_chars,
        )
        started_at = _utc_now()
        started = time.perf_counter()
        status: CallStatus = "ok"
        error: Exception | None = None
        try:
            yield span
        except Exception as exc:  # recorded, then re-raised unchanged
            status = "error"
            error = exc
            raise
        finally:
            self._finish(span, model, base_url, status, error, started, started_at)

    def _finish(
        self,
        span: CallSpan,
        model: str,
        base_url: str,
        status: CallStatus,
        error: Exception | None,
        started: float,
        started_at: str,
    ) -> None:
        latency_ms = max((time.perf_counter() - started) * 1000, 0.0)
        price, pricing_known = self.prices.resolve(model)
        self._emit(
            ModelCallRecord(
                trace_id=span.trace_id,
                span_id=uuid.uuid4().hex,
                parent_id=span.parent_id,
                operation=span.operation,
                model=model,
                base_url=base_url,
                started_at_utc=started_at,
                finished_at_utc=_utc_now(),
                latency_ms=round(latency_ms, 2),
                status=status,
                attempt=span.attempt,
                error_type=type(error).__name__ if error else None,
                error_message=str(error)[:500] if error else None,
                tokens=span.usage,
                input_items=span.input_items,
                input_chars=span.input_chars,
                pricing_known=pricing_known,
                cost=price.cost(span.usage),
                currency=self.prices.currency,
                details=dict(span.details),
            )
        )

    def _emit(self, record: ModelCallRecord) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._records.append(record)
            if self.sink is None:
                return
            try:
                with self.sink.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
            except OSError as exc:
                if not self._sink_warned:
                    self._sink_warned = True
                    print(
                        f"WARNING: trace sink {self.sink} is unwritable ({exc}); "
                        "traces remain available in memory."
                    )

    def records(self) -> list[ModelCallRecord]:
        """Return a snapshot of all recorded calls."""
        with self._lock:
            return list(self._records)

    def records_for(self, trace_id: str) -> list[ModelCallRecord]:
        """Return the calls recorded under one ``trace_id``."""
        return [record for record in self.records() if record.trace_id == trace_id]

    def summary(self) -> dict[str, Any]:
        """Return the cost/latency/token report for all recorded calls."""
        return summarize(self.records())

    def write_summary(self, path: Path | str) -> Path:
        """Write the report as JSON and return the destination path."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return destination


_DEFAULT_TRACER: ModelTracer | None = None


def get_tracer() -> ModelTracer:
    """Return the process-wide tracer used by all model clients by default."""
    global _DEFAULT_TRACER
    if _DEFAULT_TRACER is None:
        _DEFAULT_TRACER = ModelTracer()
    return _DEFAULT_TRACER


def configure_tracer(
    sink: Path | str | None = None,
    *,
    append: bool = False,
    enabled: bool = True,
    prices: PriceTable | None = None,
    config_path: Path | str | None = None,
) -> ModelTracer:
    """Install a new process-wide tracer and return it.

    *append* keeps existing trace rows (used with ``--resume``); otherwise the
    sink is truncated. *config_path* overrides ``configs/pricing.yaml``.
    """
    global _DEFAULT_TRACER
    if prices is None and config_path is not None:
        prices = PriceTable.load(config_path)
    _DEFAULT_TRACER = ModelTracer(sink=sink, append=append, prices=prices, enabled=enabled)
    return _DEFAULT_TRACER


def reset_tracer() -> ModelTracer:
    """Replace the process-wide tracer with a fresh in-memory one (tests)."""
    global _DEFAULT_TRACER
    _DEFAULT_TRACER = ModelTracer()
    return _DEFAULT_TRACER
