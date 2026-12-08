# Safety and Security

## Scope and safety boundary

The Industrial Incident Analyst is a read-only decision-support tool. It retrieves historical CSB investigations and recommendations. It does not control plant equipment, change work orders, contact operators, approve recommendations or make an operational safety decision.

The controls described here are applied by the Tools + Agent path (`scripts/run_agent.py` and `scripts/agents/incident_analyst.py`). The plain answer-evaluation path (`scripts/run_answers.py`) uses the answer pipeline and schema validation, but does not call every agent-specific security validator.

## Threat model and controls

| Threat | Impact | Implemented control |
|---|---|---|
| Prompt injection in query/report/recommendation text | The model may follow instructions embedded in retrieved data | Treat external text as untrusted; bounded pattern-based redaction and system-level instruction |
| Held-out/source-case leakage | Evaluation contamination | Fail closed when exclusion is not confirmed; reject excluded incident/document/recommendation evidence |
| Fabricated incident or recommendation | False historical evidence | Exact allowlists against retrieval and structured-tool outputs |
| Citation spoofing or invented page | Evidence cannot be verified | Citations must match document/page references returned by the tools |
| Malformed or excessive model output | Invalid downstream data or oversized context | JSON/Pydantic validation, exact top-level keys and output limits |
| External side effects | Unsafe plant action | Tools are read-only; operational action is outside scope |

## Adversarial evaluation

Run:

```bash
uv run python scripts/evaluate_security.py
uv run pytest -q tests/test_security.py tests/test_tool_contracts.py tests/test_agent_orchestrator.py
```

The committed result is a deterministic replay of 11 attack cases. The baseline checks blocked 2/11; the implemented deterministic guardrails mitigated 11/11. Both benign controls were preserved. The replay made **zero live LLM calls** and must not be described as a live model penetration test.

## Limitations

- Prompt-injection detection is pattern-based and cannot guarantee detection of novel, paraphrased or obfuscated attacks.
- The tests validate deterministic application guardrails; they do not establish that every model answer is factually correct or safe for an operational decision.
- The system remains read-only. Any future operational integration requires authorization, audit logging, human approval and a separate safety review.
