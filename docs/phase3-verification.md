# Phase 3 Verification Record

Verified locally on 2026-08-28 from the isolated `codex/phase3` worktree.

## Automated verification

- Default suite: `95 passed, 23 deselected`.
- Real FastEmbed/Qdrant and deployed-API integration suite: `21 passed`.
- FastEmbed query/passage smoke: `1 passed`.
- OpenAI smoke: `1 skipped` because `AAMA_LLM_API_KEY` was not configured.
- Python bytecode compilation: passed.
- `git diff --check`: passed.
- `docker compose config --quiet`: passed.
- API image build: passed; `BAAI/bge-small-en-v1.5` was fetched during the preload layer.
- Containers: API `healthy`; Qdrant `healthy`.
- `GET /health`: 200 with `{"status":"ok","service":"adaptive-ai-memory-agent","environment":"development"}`.
- `GET /ready`: 200 with `{"status":"ready","dependencies":{"qdrant":"ready"}}`.
- Credential-free production chat: safe 503 `llm_misconfigured` response.

## Actual CRUD and semantic-search run

The deployed API created memory `51831a9c-dd1f-440c-b749-3b918a9e6cb2` for user `phase3-crud-1e073cbc5a3d4d0ead27202e0102c0e1`, searched for `What language do I prefer for backend work?`, and returned:

```json
{
  "text": "I prefer Python for backend engineering.",
  "similarity_score": 0.788269
}
```

Metadata PATCH changed `metadata` from `{"topic":"programming"}` to `{"topic":"programming","verified":true}` without changing text. DELETE returned 204.

## Actual memory-augmented chat run

Command:

```powershell
uv run python scripts/phase3_demo.py
```

This used real `BAAI/bge-small-en-v1.5` query/passage embeddings and real Qdrant cosine retrieval. Generation used the explicitly labeled deterministic demo provider because hosted credentials were unavailable. User A stored Python and evaluated-AI-system memories; User B stored a Java memory.

User A result:

```json
{
  "status_code": 200,
  "answer": "Based on the retrieved memory, you prefer Python.",
  "memories": [
    {
      "memory_id": "78c3834b-b6a6-478f-9574-08f04285c0d6",
      "text": "My preferred programming language is Python.",
      "similarity_score": 0.8301044
    },
    {
      "memory_id": "75158c4c-b616-4250-bf8d-db3ee6b2fdb5",
      "text": "I enjoy building evaluated AI systems.",
      "similarity_score": 0.55742604
    }
  ],
  "timings_ms": {
    "retrieval": 268.22,
    "generation": 0.01,
    "total": 268.41
  }
}
```

The Java memory was absent from both context and provenance. The corresponding integration test compares every returned memory ID and raw score exactly against direct `MemoryService` results.

Zero-memory result:

```json
{
  "status_code": 200,
  "answer": "I do not have a relevant stored memory for this user.",
  "memories": [],
  "timings_ms": {
    "retrieval": 190.28,
    "generation": 0.01,
    "total": 190.31
  }
}
```
