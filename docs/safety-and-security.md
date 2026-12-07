# Safety and Security

## Scope and safety boundary

The Industrial Incident Analyst is a **read-only decision-support tool**. It retrieves historical CSB investigations and recommendations. It does not control plant equipment, change work orders, contact operators, approve recommendations, or make an operational safety decision. A qualified engineer must review the cited source report and make any operational decision.

## Threat model

| Threat | Asset / impact | Guardrail in this patch |
|---|---|---|
| Prompt injection in query, report text or recommendation text | LLM ignores its task, invents actions or discloses prompt content | Treat all external text as untrusted data; pattern-based redaction before prompt construction; explicit system-level instruction not to follow embedded instructions |
| Held-out/source-case leakage | Evaluation contamination and invalid evidence | Fail closed if the search tool does not confirm exclusion, returns the excluded incident or returns an excluded source document; check excluded recommendation IDs too |
| Fabricated incident or recommendation | False historical evidence | Exact allowlists against search and structured-tool outputs |
| Citation spoofing / invented page | User cannot verify the answer | Citation must resolve to a document page (or page range) returned by the tools, or an exact returned recommendation ID; the section label is display-only and cannot introduce a new document or page |
| Malformed or excessive model output | Parser abuse, oversized context or unbounded downstream data | JSON object/schema validation, exact top-level keys and answer/list/string size limits |
| External side effects | Unsafe plant action or unauthorized changes | Tools are read-only; operational actions are outside system scope and require independent human approval |

## Implemented controls

1. Input and retrieved text are treated as untrusted. Strings matching a small set of instruction-like patterns are redacted from the LLM context; the local source documents are not modified.
2. Requested source-case exclusion is checked after retrieval. Failure to confirm exclusion, or a leaked incident/document/recommendation, stops answer generation.
3. LLM output is checked against the exact retrieved incident titles, recommendation IDs and tool-returned document pages (page ranges allowed). Section labels are display-only: they are normalized for case, quotes and abbreviations and cannot introduce a new document or page. Extra top-level fields and oversized content are rejected.
4. Tool execution remains bounded and read-only. The existing Pydantic tool contracts, typed tool errors and output limits remain in force.

## Adversarial evaluation

The adversarial cases are stored in `data/security/security_attacks.jsonl`. Run:

```bash
uv run python scripts/evaluate_security.py
uv run pytest -q tests/test_security.py tests/test_tool_contracts.py tests/test_agent_orchestrator.py
```

`evaluate_security.py` performs a deterministic replay of 11 attack cases against the pre-patch checks and the new guardrails. The baseline column emulates the previous agent's deterministic behavior: it already rejected unknown incident titles and recommendation IDs, but did not redact instruction-like text, fail closed on source-case leakage, validate exact citation pages, or bound the complete answer. **It does not send attacks to a live LLM and must not be described as a live model penetration test.** The report is written to `runs/security/security_evaluation.json` and includes benign controls to detect accidental over-redaction.

## Limitations

- Pattern-based prompt-injection detection is not complete; paraphrased, obfuscated or novel attacks may bypass it. The system prompt and strict output allowlists are additional layers, not proof of immunity.
- This test set verifies deterministic application guardrails. It does not establish that every model response is factually correct or safe for a plant decision.
- The system must remain read-only. Any future operational integration needs human approval, authentication, authorization, audit logging and a separate safety review.
