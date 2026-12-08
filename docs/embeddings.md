# Embedding Generation

The project embeds retrieval-eligible child `text` and `table` chunks from the chunk store and stores their vectors in Qdrant. These vectors are used by Dense-RAG and the dense component of Hybrid-RAG.

## Model and storage

- Embedding model: `bge-m3` served through an Ollama-compatible `/v1/embeddings` endpoint.
- Vector dimension: 1,024.
- Vector store: Qdrant collection `csb_chunks`, Cosine distance.
- Point IDs: deterministic UUID5 values derived from `chunk_id`; the original chunk ID is stored in the payload.
- Section-parent chunks are not embedded; each child chunk retains its `parent_chunk_id`.

## Run

```bash
export OLLAMA_BASE_URL=http://localhost:11434/v1
export OLLAMA_MODEL=bge-m3
export QDRANT_URL=http://localhost:6333

uv run python scripts/embed_chunks.py --limit 2 --batch-size 2
uv run python scripts/embed_chunks.py --resume
```

The command supports `--resume`, `--limit`, `--batch-size`, and endpoint/model overrides. Each Qdrant batch is committed before the next batch, so an interrupted embedding job can be resumed by skipping existing chunk IDs.

The full current chunk store contains 11,266 retrieval-eligible chunks. After a complete embedding run, the Qdrant collection count should match that number.
