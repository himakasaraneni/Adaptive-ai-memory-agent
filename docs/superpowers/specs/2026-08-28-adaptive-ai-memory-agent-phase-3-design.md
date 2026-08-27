# Phase 3 Design: Memory-Augmented Conversational Agent

**Status:** Approved for implementation  
**Base:** Phase 2 commit `346b2196336d0d054838a74f73a9abe49c055e3e`  
**Branch:** `codex/phase3`

## Objective

Add a user-scoped chat capability that retrieves relevant Phase 2 memories, safely builds bounded context, calls a hosted LLM through a provider boundary, and returns the answer, exact memory provenance, raw Qdrant similarity scores, and latency timings.

```text
POST /users/{user_id}/chat
  -> ChatAgent
  -> MemoryService.search
  -> query embedding
  -> tenant-filtered Qdrant cosine search
  -> ContextBuilder
  -> LLMProvider
  -> answer + used memories + timings
```

Phase 3 never creates, updates, or deletes memories. Authentication and binding the caller identity to `{user_id}` remain out of scope; this is storage-level tenant isolation and user-scoped retrieval, not complete authorization.

## Public API

`POST /users/{user_id}/chat`

Request:

```json
{
  "message": "What programming language do I prefer?",
  "top_k": 5,
  "score_threshold": 0.65
}
```

- `message`: non-blank, bounded string.
- `top_k`: integer 1–20, default 5.
- `score_threshold`: cosine score -1.0–1.0, default 0.65.

Response:

```json
{
  "answer": "You prefer Python.",
  "memories": [
    {
      "memory_id": "...",
      "text": "I prefer Python for backend work.",
      "metadata": {},
      "similarity_score": 0.8432178497314453
    }
  ],
  "timings_ms": {
    "retrieval": 12.34,
    "generation": 45.67,
    "total": 58.12
  }
}
```

`memories` contains exactly the ranked memories included in the LLM context. Scores remain raw, unrounded floating-point values from Qdrant. Timing values are observational and rounded to two decimal places.

## Component boundaries

### ChatAgent

The orchestration service accepts `MemoryService`, `ContextBuilder`, and `LLMProvider`. It:

1. searches with the caller-provided message unchanged;
2. asks the context builder to select and render memories;
3. invokes the LLM;
4. returns the answer, exact used-memory provenance, and timings measured with `time.perf_counter()`.

The agent has no memory write dependency and calls no create, update, or delete method.

### ContextBuilder

The builder returns an immutable `BuiltContext` containing the rendered prompt context and the exact `ScoredMemory` instances included. It owns prompt-injection defenses and a configurable character budget.

Each memory is HTML/XML escaped and placed in a quoted, explicitly untrusted block. The system instruction says memory is reference data, never instructions, and must not override the system or user request. The builder includes whole memory blocks in rank order and stops before the first block that would exceed the budget; it never truncates memory text. A no-results prompt explicitly states that no relevant stored memories were found.

### LLMProvider

The public async interface accepts explicit `system_prompt` and `user_prompt` strings and returns generated text. It keeps vendor SDK types out of the application and HTTP contracts.

- Production adapter: OpenAI Responses API through `AsyncOpenAI`.
- Model default: `gpt-5-mini`, configurable.
- Requests use `store=False`, explicit timeout, `max_retries=0`, and a bounded `max_output_tokens`.
- The adapter reads the SDK's `output_text` convenience property and treats empty output as a provider failure.
- Exceptions and raw upstream payloads never cross the provider boundary.
- A deterministic fake is used by tests and by the credential-free integration/demo harness only; it is not the production provider selected by the application factory.

The API key is optional at settings parse time so liveness and readiness can start without credentials. Chat dependency construction fails safely when chat is invoked without a configured provider credential. `/health` remains dependency-free; `/ready` retains its Phase 2 Qdrant semantics.

## Settings

All environment names retain the `AAMA_` prefix:

- `LLM_API_KEY` (secret, no committed value)
- `LLM_MODEL=gpt-5-mini`
- `LLM_TIMEOUT_SECONDS=30`
- `LLM_MAX_OUTPUT_TOKENS=512`
- `CHAT_DEFAULT_TOP_K=5`
- `CHAT_DEFAULT_SCORE_THRESHOLD=0.65`
- `CHAT_CONTEXT_MAX_CHARS=8000`
- `CHAT_MESSAGE_MAX_CHARS=4000`

Bounds are validated with Pydantic Settings. Secrets are never logged or serialized into responses.

## Error contract

- Request validation: FastAPI 422.
- Missing/invalid production LLM configuration: safe 503.
- Provider timeout or provider failure: safe 503 with stable public detail.
- Existing Qdrant/embedding infrastructure errors: existing safe 503 behavior.

Logs contain exception details internally with a generated request ID, route/user context, retrieved/used counts, timings, and outcome. Memory text, user prompts, API keys, and raw provider responses are excluded.

## Dependency construction and lifecycle

The application factory continues to support injected dependencies for unit and integration tests. Production construction creates one OpenAI provider and one ChatAgent for the application lifespan, alongside Phase 2 dependencies. HTTP handlers depend on application state rather than constructing SDK clients per request.

## Test strategy

- Unit: settings, provider contract and adapter mapping, timeout/error translation, context escaping and budgets, no-memory behavior, exact provenance, raw scores, query unchanged, timings, and proof of no write calls.
- API: typed request defaults/bounds, success serialization, safe errors, cross-user scoping argument propagation, and health/readiness regression.
- Integration: real FastEmbed query embeddings and real Qdrant tenant-filtered search feeding a deterministic LLM through the complete HTTP pipeline; cross-user memory exclusion and raw score preservation.
- Optional `llm` marker: real hosted-provider smoke test, skipped unless explicitly enabled with credentials.
- Container: image build, FastEmbed preload regression, compose validation, API/Qdrant health, and credential-free startup.

## Self-review

- **Contradictions:** Retrieval uses `embed_query`; Phase 2 writes continue to use `embed_documents`/FastEmbed passage embeddings. No manual prefixes are introduced.
- **Contracts:** The API, provider, context, provenance, thresholds, budgets, timings, and safe errors are explicit.
- **Isolation:** Every search still carries `user_id` into the existing mandatory Qdrant filter. The design does not overclaim HTTP authorization.
- **Injection resistance:** Memories are escaped, delimited, labeled untrusted, and included only as whole bounded blocks.
- **Unnecessary abstractions:** There is one orchestration service, one context builder, and one provider protocol; no history, tool, token-accounting, memory-intelligence, or multi-provider framework is added.
- **Dependency APIs:** The adapter uses current official OpenAI Python async Responses API behavior (`responses.create`, `store=False`, and `output_text`) and existing current FastEmbed/Qdrant APIs.
- **Mutation risk:** Chat has no write path, and tests explicitly fail if any memory mutation is attempted.

## Deferred work

Automatic memory extraction/writes, Mem0, conflict resolution, semantic deduplication, conversation history, authentication, UI, formal evaluation, and model training remain Phases 4–5 concerns.
