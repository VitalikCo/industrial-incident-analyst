# Hybrid Retrieval: BM25 + Dense RRF with Cross-Encoder Reranking

Hybrid retrieval fuses BM25 and dense chunk rankings using Reciprocal Rank Fusion (RRF), aggregates fused scores to incident level, excludes the query's whole source-investigation bundle, and reranks the leading incident candidates with the local cross-encoder.

## Pipeline per query

1. **Chunk-level RRF fusion.** BM25 and dense chunk ranks are combined with `1 / (60 + rank)` per ranking.
2. **Incident aggregation and exclusion.** Fused chunk scores are aggregated by incident. Incidents in the query's source-case exclusion bundle are removed before reranking.
3. **Candidate selection.** The top `2 * top_k` incident candidates are passed to the reranker (20 candidates when `top_k=10`).
4. **Reranker documents.** Up to `MAX_EVIDENCE_CHUNKS` (currently 3) contributing chunks per incident are used. Duplicate chunk IDs are removed across incidents. The full chunk text is sent in one request.
5. **Incident rerank score.** The implementation assigns each incident the **maximum reranker score among its up-to-three candidate chunks**. Incidents without a reranked chunk retain their hybrid score as a fallback.
6. **Final ranking.** Return the top `top_k` incident hits using the shared incident-hit schema.

## Run

```bash
# Hybrid RRF + cross-encoder (default)
uv run python scripts/run_retrieval.py --retriever hybrid

# RRF-only ablation
uv run python scripts/run_retrieval.py --retriever hybrid --no-rerank
```

The `--no-rerank` flag isolates the contribution of cross-encoder reranking. The default `HybridRetriever` constructor uses `rerank=True`.