# Phase 4 Design: Intelligent Long-Term Memory Lifecycle

**Status:** Pre-approved for immediate implementation

**Base:** `31883886be07d30bdb3690555f4e7520e6f177f9`

**Branch:** `codex/phase4`

## 1. Goal and invariants

Phase 4 adds an explicit, auditable lifecycle after successful chat generation:

```text
active-memory retrieval -> context -> response generation
  -> user-message candidate extraction -> deterministic policy
  -> active semantic matching -> relationship classification
  -> validated application mutation -> safe action report
```

Generation always completes before automatic writes begin. Candidate source is only the user-authored message. The memory-intelligence model proposes typed data and never receives a store or mutation capability. Normal retrieval, chat context, and candidate matching select active memories inside Qdrant. Superseded points remain persisted and are available only through an owner-scoped history API.

Authentication remains out of scope. `{user_id}` provides storage-level tenant partitioning, not caller authorization.

## 2. Recorded implementation rulings

Ruling: Keep one Qdrant collection and evolve its schema metadata from version 1 to version 2 through an explicit idempotent migration; never recreate or delete the collection.

Ruling: Domain parsing treats a missing `memory_status` as `active` so migration can inspect Phase 3 points, but production readiness requires schema version 2 and the `memory_status` keyword index. Compatibility parsing is not readiness.

Ruling: Migration scrolls all points in bounded pages, sets only missing lifecycle fields with `set_payload`, creates the lifecycle index, verifies the result, and updates collection metadata last. Vectors are never fetched or replaced.

Ruling: Normal `MemoryStore.search` and `list` add `memory_status == active` inside their Qdrant filters. `get` remains able to inspect a known superseded point so history traversal and explicit resource inspection work. Candidate matching reuses `MemoryService.search`.

Ruling: `GET /users/{user_id}/memories/{memory_id}/history` follows both `supersedes` and `superseded_by` links with owner-scoped gets, detects cycles, caps traversal at 100 points, and returns the chain oldest to newest.

Ruling: Supersession uses a non-ACID sequence: create the new active point already linked through `supersedes`; verify it; owner-scope recheck and mark the old point superseded with `superseded_by` and `superseded_at`; verify both. If old-point mutation fails, the linked new point remains available for explicit repair, the request returns degraded, and identifiers are logged. It never claims ACID atomicity or successful supersession.

Ruling: Automatic CREATE uses the existing application-owned `MemoryService.create` path with `source="automatic"`; lifecycle link mutation remains in a dedicated store method because callers cannot set identifiers or system lifecycle fields.

Ruling: Obvious credential intent is checked against the original user message before it is sent to memory intelligence. Matching is case-insensitive for terms such as password, API key, access token, bearer token, client secret, secret key, and private key when paired with assignment/disclosure language. This is an obvious secret/credential guard, not comprehensive PII detection.

Ruling: A sensitive message yields one `IGNORE_SENSITIVE` action without candidate text, skips extraction and all writes, and does not log the message or value.

Ruling: The production adapter uses the current OpenAI Python `AsyncOpenAI.responses.parse` helper with Pydantic response models, `store=False`, explicit timeout, `max_retries=0`, and bounded output. Extraction and relationship classification use separate calls and prompts behind `MemoryIntelligenceProvider`; no hidden conversation state is shared with chat generation.

Ruling: Relationship classification runs only when at least one active match meets `AAMA_MEMORY_MATCH_THRESHOLD`; at most `AAMA_MEMORY_MATCH_TOP_K` matches are sent. Below threshold, a worthy candidate is CREATE without a classifier call.

Ruling: Relationship output is `duplicate`, `supersedes`, or `distinct`. `distinct` maps to CREATE. DUPLICATE and SUPERSEDE must name one of the bounded supplied memory IDs; otherwise validation fails and no mutation occurs.

Ruling: Extraction returns at most `AAMA_MEMORY_MAX_CANDIDATES`; excess provider candidates are rejected as invalid rather than silently truncated.

Ruling: Memory processing failures after successful generation return the answer with `memory_processing.status="degraded"`, truthful actions completed before the failure, and a safe error code. Generation failures still fail the request and perform no lifecycle processing.

Ruling: `total` timing covers retrieval through post-generation lifecycle processing. `retrieval`, `generation`, and `memory_processing` are separately reported in milliseconds.

Ruling: `AAMA_MEMORY_AUTO_WRITE=false` skips provider and storage lifecycle work and returns `disabled`, preserving Phase 3 behavior.

## 3. Domain contracts

`Memory` gains:

- `memory_status`: `active | superseded`, default `active` for legacy parsing;
- `supersedes`, `superseded_by`: optional UUID links;
- `superseded_at`: optional UTC timestamp.

Consistency validators enforce active/superseded link shapes. Manual Phase 2 CRUD cannot set lifecycle fields.

`MemoryCandidate` contains concise standalone `text`, `MemoryType`, and an auditable `reason`. Types are `preference`, `profile_fact`, `long_term_goal`, `persistent_constraint`, `skill_or_expertise`, `project_context`, and `other`.

`MemoryActionType` is CREATE, DUPLICATE, SUPERSEDE, IGNORE, or IGNORE_SENSITIVE. Public `MemoryAction` exposes safe candidate text only for non-sensitive actions and the relevant created/matched/superseded IDs and raw candidate similarity.

`MemoryProcessingResult.status` is `completed`, `no_candidates`, `degraded`, or `disabled`.

## 4. Memory intelligence boundary

```python
class MemoryIntelligenceProvider(Protocol):
    async def extract_candidates(*, user_message: str) -> list[MemoryCandidate]: ...
    async def classify_relationship(
        *, candidate: MemoryCandidate, existing: Sequence[ScoredMemory]
    ) -> MemoryRelationshipDecision: ...
```

Extraction instructions emphasize stable user-grounded information and permit zero candidates. Classification receives only one candidate and a bounded active match list. Pydantic rejects extra fields, invalid enums, unknown IDs, blank text, and overlong fields. Invalid/refused/incomplete responses become stable provider errors and cannot write.

## 5. Lifecycle orchestration

For each safe extracted candidate in order:

1. Validate and apply deterministic worthiness/policy rules.
2. Search active memories using candidate text, match top-k, and configured threshold.
3. With no match, CREATE.
4. With matches, classify relationship.
5. DUPLICATE writes nothing.
6. DISTINCT creates a coexisting active point.
7. SUPERSEDES performs the documented linked two-point sequence.

The lifecycle service has no chat-generation responsibility. ChatAgent invokes it only after generation succeeds and catches its application errors into a degraded processing result.

## 6. HTTP contracts

`POST /users/{user_id}/chat` retains `answer`, exact pre-turn `memories`, and timings, and adds:

```json
{
  "memory_processing": {
    "status": "completed",
    "actions": [{"action": "create", "candidate": "Uses Python.", "created_memory_id": "..."}]
  },
  "timings_ms": {
    "retrieval": 10.0,
    "generation": 20.0,
    "memory_processing": 12.0,
    "total": 42.0
  }
}
```

`GET /users/{user_id}/memories/{memory_id}/history` returns owner-scoped chain items including lifecycle links. Cross-user and unknown roots use the same 404.

Normal memory search/list expose active points only. Direct GET exposes lifecycle status. DELETE remains manual API behavior only; automatic lifecycle never deletes.

## 7. Configuration

- `AAMA_MEMORY_AUTO_WRITE=true`
- `AAMA_MEMORY_MATCH_THRESHOLD=0.70` (documented heuristic)
- `AAMA_MEMORY_MATCH_TOP_K=3`, range 1–10
- `AAMA_MEMORY_INTELLIGENCE_MODEL=gpt-5-mini`
- `AAMA_MEMORY_MAX_CANDIDATES=5`, range 1–10
- `AAMA_MEMORY_INTELLIGENCE_TIMEOUT_SECONDS=30`
- `AAMA_MEMORY_INTELLIGENCE_MAX_OUTPUT_TOKENS=768`

The existing `AAMA_LLM_API_KEY` supplies the same account credential, but the adapter and requests are separate objects/use cases.

## 8. Failure, observability, and safety

Structured logs contain request/user IDs, stage, status, action type, counts, memory IDs, raw candidate similarity, and memory-processing timing. They never contain user messages, prompts, reasons, candidate text, or secret values.

Provider/malformed output, embeddings, matching, and persistence failures after generation produce degraded processing without false action success. Supersession partial failure is explicitly logged and reported degraded. `/health` remains network-free. `/ready` requires the version-2 Qdrant schema.

## 9. Testing and runtime verification

Default tests use deterministic embeddings, store fakes, chat LLM, and memory-intelligence fakes. Integration uses real Qdrant and deterministic providers where possible, plus the existing real FastEmbed smoke. Tests cover extraction grounding, no candidates, secrets, matching threshold, duplicate, distinct, supersession, partial failure, migration, active filtering, history, tenant isolation, ordering, current-turn isolation, next-turn retrieval, truthful degraded responses, timings, and disabling writes.

An optional `memory_llm` marker performs real structured extraction/classification only when credentials are supplied. Docker validates version-2 readiness after explicit migration and preserves liveness behavior.

## 10. Scope boundaries

No automatic deletion, aging/decay, reinforcement learning, fine-tuning, model-weight learning, persistent chat history, authentication, multi-agent orchestration, Mem0, evaluation framework, or UI is added.

## 11. Self-review

- No placeholder or unspecified action remains.
- The mandatory pre-generation retrieval and post-generation write ordering is explicit.
- Model proposals cannot mutate storage.
- Sensitive content is blocked deterministically before the memory provider.
- Active filtering is storage-side, while history remains owner-scoped.
- The migration has a verifiable metadata-last sequence and preserves vectors.
- Supersession consistency is accurately non-ACID and failure-visible.
- Phase 3 behavior remains available through configuration.
- The plan must cover every completion criterion and no Phase 5 feature.
