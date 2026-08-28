# Phase 4 Intelligent Long-Term Memory Lifecycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an auditable, user-grounded, lifecycle-aware automatic memory stage after successful chat generation.

**Architecture:** `ChatAgent` remains response orchestration and invokes `MemoryLifecycleService` only after generation. The lifecycle service coordinates a deterministic `MemoryPolicy`, separate structured `MemoryIntelligenceProvider`, existing `MemoryService` semantic retrieval, and lifecycle-aware `MemoryStore`; only application code mutates Qdrant.

**Tech Stack:** Python 3.12, FastAPI, Pydantic 2, OpenAI Responses structured outputs, FastEmbed, Qdrant 1.19, pytest, Docker Compose

**Spec:** `docs/superpowers/specs/2026-08-28-adaptive-ai-memory-agent-phase-4-design.md`

## Global constraints

- Preserve Phase 1–3 behavior and tests.
- Retrieval and generation precede all lifecycle processing.
- Only user-authored text grounds candidates.
- Obvious secrets are blocked before provider or store access.
- Normal Qdrant retrieval is active-only and tenant-filtered.
- Automatic supersession preserves history and never claims ACID.
- Default tests use no network LLM.
- Commit each task only after red/green, focused, default, relevant integration, and spec review.

---

### Task 1: Lifecycle domain, settings, errors, and interfaces

**Files:** create `app/memory/lifecycle.py`, `app/memory/intelligence.py`; modify `app/memory/models.py`, `app/core/config.py`, `app/core/errors.py`, `.env.example`, `pyproject.toml`; test `tests/unit/memory/test_lifecycle_models.py`, `tests/test_config.py`.

**Produces:** lifecycle enums/models, `MemoryIntelligenceProvider`, validated configuration and stable errors.

- [ ] Write failing model/settings/protocol tests for enum values, legacy-active parsing, lifecycle consistency, candidate bounds, actions, and configuration bounds.
- [ ] Run focused tests and confirm missing symbols/fields fail.
- [ ] Implement minimal typed contracts and settings; add `memory_llm` marker.
- [ ] Run focused and default suites; review and commit `feat: add phase 4 lifecycle contracts`.

### Task 2: Structured OpenAI memory-intelligence adapter

**Files:** create `app/llm/memory_openai.py`, `tests/fakes/memory_intelligence.py`, `tests/unit/llm/test_memory_openai.py`, `tests/memory_llm/test_memory_intelligence_smoke.py`.

**Consumes:** `MemoryCandidate`, extraction batch, relationship decision models.

- [ ] Write failing tests for `responses.parse`, extraction/classification prompts, `text_format`, `store=False`, bounds, parsed-output validation, refusal/empty/failure translation, and independently controllable fake behavior.
- [ ] Confirm missing adapter failure.
- [ ] Implement separate async adapter and deterministic fake; never expose store operations.
- [ ] Run focused/default suites; review official API mapping and commit `feat: add structured memory intelligence provider`.

### Task 3: Deterministic secret and worthiness policy

**Files:** create `app/memory/policy.py`, `tests/unit/memory/test_policy.py`.

**Produces:** `MemoryPolicy.inspect_message` and `evaluate_candidate` decisions without persisting sensitive text.

- [ ] Write failing tests for password/API/access-token/private-key patterns, non-secret preferences, transient/blank candidate rejection, and absence of sensitive values from repr/loggable decisions.
- [ ] Confirm expected missing-policy failure.
- [ ] Implement the minimum deterministic guard and candidate worthiness validation.
- [ ] Run focused/default suites; review terminology and commit `feat: add deterministic memory policy`.

### Task 4: Qdrant schema v2, migration, active filtering, and history

**Files:** modify `app/memory/store.py`, `app/memory/qdrant.py`, `app/memory/filters.py`, `app/services/memory.py`, `app/models/memory.py`; create `scripts/migrate_phase4.py`, `tests/unit/memory/test_migration.py`, `tests/integration/test_phase4_migration.py`, `tests/integration/test_memory_history.py`.

**Produces:** store `history`/`supersede` contracts, active-only search/list, schema v2 readiness, idempotent backfill.

- [ ] Write failing unit/integration tests proving legacy parsing, metadata-last migration, no vector replacement/deletion, required index/readiness, active Qdrant filters, history chain and cross-user isolation.
- [ ] Confirm schema/filter failures against Phase 3 implementation.
- [ ] Implement migration and lifecycle Qdrant operations with owner rechecks and verification.
- [ ] Run focused/default and Qdrant integration suites; commit `feat: add lifecycle aware Qdrant schema`.

### Task 5: MemoryLifecycleService

**Files:** create `app/services/memory_lifecycle.py`, `tests/unit/services/test_memory_lifecycle.py`; extend fakes.

**Produces:** `process(user_id, user_message, request_id) -> MemoryProcessingResult`.

- [ ] Write failing tests for sensitive/no-candidate, below-threshold CREATE, above-threshold classifier invocation, DUPLICATE no-write, DISTINCT coexistence, SUPERSEDE links, unknown classifier ID, extraction/classifier/store failures, and partial supersession truthfulness.
- [ ] Confirm service missing.
- [ ] Implement ordered extraction-policy-match-classify-mutate orchestration using existing search/create paths.
- [ ] Run focused/default/relevant integration suites; commit `feat: add memory lifecycle orchestration`.

### Task 6: Post-generation ChatAgent integration

**Files:** modify `app/agents/chat.py`, `app/agents/models.py`, `app/models/chat.py`, tests in `tests/unit/agents/test_chat.py`, `tests/api/test_chat.py`.

**Produces:** response generation followed by lifecycle processing, truthful processing status, `memory_processing` timing, total covering all stages.

- [ ] Write failing ordering/isolation tests proving generation precedes processing, assistant output is never extraction source, generated response survives lifecycle failure, disabled behavior, and exact timing/serialization.
- [ ] Confirm existing ChatAgent lacks lifecycle stage.
- [ ] Implement optional lifecycle dependency and degraded handling after generation only.
- [ ] Run focused/default suites; commit `feat: integrate lifecycle processing into chat`.

### Task 7: History API, wiring, and observability

**Files:** modify `app/api/memories.py`, `app/core/dependencies.py`, `app/main.py`, `app/core/logging.py`, `app/models/memory.py`, `tests/api/test_memory_history.py`, `tests/test_logging.py`.

- [ ] Write failing API/dependency/log tests for history chain, cross-user 404, production provider wiring, disabled/no-key degradation, safe lifecycle fields, and non-sensitive structured operational fields.
- [ ] Confirm missing route/wiring failures.
- [ ] Implement router, composition, and safe observability.
- [ ] Run focused/default suites; commit `feat: expose memory lifecycle history`.

### Task 8: Full integration, migration, and runtime

**Files:** create `tests/integration/test_phase4_chat_pipeline.py`; modify integration fixtures, `docker-compose.yml`, `tests/test_container_config.py`.

- [ ] Write failing real-Qdrant scenarios for migration, active filtering, duplicate count, supersession links/history, cross-user matching/mutation, secret no-write, generation-before-write, current-turn exclusion, and next-turn retrieval.
- [ ] Confirm Phase 4 behavior fails before fixture/runtime updates.
- [ ] Implement only required runtime configuration and fixtures.
- [ ] Run default/full integration/model/Compose/image/health verification; commit `test: verify phase 4 lifecycle pipeline`.

### Task 9: Documentation, demonstrations, review, and final audit

**Files:** modify `README.md`; create `docs/phase4-verification.md`, `scripts/phase4_demo.py`.

- [ ] Document architecture, schema/migration, non-ACID consistency, secret-guard limits, API, configuration, commands, and adaptation-versus-learning boundary.
- [ ] Run real Java create/retrieve, Python supersession/retrieve/history, duplicate, fake-secret, and current-turn-isolation demo and capture actual IDs/scores/timings.
- [ ] Request independent code review and resolve all critical/important findings test-first.
- [ ] Run fresh default, integration, FastEmbed, optional `memory_llm`, Docker build/health, `/health`, `/ready`, tree, and clean-status verification.
- [ ] Commit `docs: complete phase 4 lifecycle verification` and report without merge or push.

## Self-review

- Every completion criterion maps to Tasks 1–9.
- Interfaces use consistent lifecycle/action/status names from the spec.
- Migration, active filtering, history, ordering, secrets, partial failures, configuration disablement, and exact scores have explicit tests.
- No Mem0, decay, authentication, UI, evaluation framework, or model learning is included.
- No placeholders or deferred implementation steps remain.
