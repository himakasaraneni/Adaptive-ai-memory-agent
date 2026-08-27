# Phase 3 Implementation Plan

Implement on `codex/phase3`. For every task: add the specified failing tests, capture the expected failure, implement only the required behavior, run focused tests, run the broader default suite, review against the design, and commit after verification.

## Task 1 — Contracts, errors, settings, and deterministic fake

- Add bounded chat/LLM settings and `.env.example` placeholders.
- Add provider protocol, deterministic fake, and stable configuration/provider error types.
- Add domain chat result/timing contracts without HTTP coupling.
- Tests: settings defaults/bounds/secret handling, protocol fake behavior, error mapping.
- Commit: `feat: add phase 3 chat contracts and settings`.

## Task 2 — Production OpenAI LLM adapter

- Add the OpenAI SDK dependency.
- Implement async Responses API adapter with configurable model, timeout, output limit, `store=False`, no automatic retries, `output_text` validation, and exception translation.
- Tests use an injected fake SDK client to prove request mapping, successful output, timeout translation, generic failure translation, and empty-output handling.
- Add an optional credential-gated `llm` smoke test.
- Commit: `feat: add OpenAI responses provider`.

## Task 3 — Safe bounded context builder

- Implement immutable `BuiltContext` and `ContextBuilder`.
- Escape and delimit untrusted memory values, preserve ranking and raw scores, enforce the whole-block character budget, and provide explicit zero-memory context.
- Tests cover hostile instruction text, XML metacharacters, metadata, score representation, exact used provenance, boundary inclusion/exclusion, and no truncation.
- Commit: `feat: add safe bounded memory context builder`.

## Task 4 — ChatAgent orchestration and timings

- Implement retrieval → context → generation orchestration using existing `MemoryService.search`.
- Pass message unchanged into search, preserve exact used memories and raw scores, measure retrieval/generation/total with an injectable monotonic timer, and emit structured non-sensitive logs.
- Tests cover normal and zero-memory flows, provenance, timing math, provider errors, user scoping, and mutation spies proving no create/update/delete calls.
- Commit: `feat: add memory augmented chat agent`.

## Task 5 — Typed chat API and application wiring

- Add Pydantic request/response models and `POST /users/{user_id}/chat`.
- Wire one provider/agent through the lifespan while retaining dependency injection for tests.
- Map safe public errors; add request IDs and structured completion/failure logs.
- Tests cover defaults, validation bounds, serialization, errors, injection, `/health`, and `/ready` regressions.
- Commit: `feat: expose user scoped chat API`.

## Task 6 — Real FastEmbed and Qdrant chat pipeline

- Add integration fixtures using the existing real FastEmbed provider and Qdrant adapter with a deterministic LLM.
- Exercise create memories through the API, then chat through the API.
- Prove tenant-filtered retrieval, relevant ranking, exact provenance/raw scores, zero-memory behavior, and no memory writes during chat.
- Commit: `test: verify phase 3 retrieval augmented pipeline`.

## Task 7 — Docker/runtime verification and optional provider smoke

- Update the image/dependency lock and Compose environment without committing secrets.
- Keep FastEmbed model preloading and Qdrant's own health check.
- Add container configuration assertions and documented opt-in live-provider smoke command.
- Validate Compose, build the image, start services, verify Qdrant health, `/health`, `/ready`, and safe chat failure without credentials.
- Commit: `build: configure phase 3 runtime`.

## Task 8 — Documentation, demonstration, and final audit

- Update README/API examples, architecture, threat boundary, configuration, markers, and local commands.
- Run default, integration, model, and optional credential-aware LLM suites.
- Run a real retrieval demonstration with User A Python/AI memories and User B Java memory, capture the actual answer/provenance/raw scores/timings, then capture a zero-memory example. Generation may use the deterministic test provider when credentials are unavailable and must be disclosed.
- Audit scope, tree, commits, clean status, and verify no chat mutation path or Phase 4–5 feature slipped in.
- Commit: `docs: complete phase 3 verification guide`.
