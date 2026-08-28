"""Stable application errors exposed by service and adapter boundaries."""


class ApplicationError(Exception):
    code = "application_error"
    message = "An application error occurred."

    def __init__(self, cause: Exception | None = None) -> None:
        super().__init__(self.message)
        self.cause = cause


class MemoryNotFound(ApplicationError):
    code = "memory_not_found"
    message = "Memory was not found."


class EmbeddingUnavailable(ApplicationError):
    code = "embedding_unavailable"
    message = "Embedding generation is unavailable."


class EmbeddingResultInvalid(ApplicationError):
    code = "embedding_result_invalid"
    message = "Embedding generation returned an invalid result."


class MemoryStoreUnavailable(ApplicationError):
    code = "memory_store_unavailable"
    message = "Memory storage is unavailable."


class MemoryStoreMisconfigured(ApplicationError):
    code = "memory_store_misconfigured"
    message = "Memory storage is misconfigured."


class LLMConfigurationError(ApplicationError):
    code = "llm_misconfigured"
    message = "Language model service is misconfigured."


class LLMProviderUnavailable(ApplicationError):
    code = "llm_unavailable"
    message = "Language model service is unavailable."


class LLMResponseInvalid(ApplicationError):
    code = "llm_response_invalid"
    message = "Language model returned an invalid response."


class MemoryIntelligenceUnavailable(ApplicationError):
    code = "memory_intelligence_unavailable"
    message = "Memory intelligence is unavailable."


class MemoryIntelligenceResponseInvalid(ApplicationError):
    code = "memory_intelligence_response_invalid"
    message = "Memory intelligence returned an invalid response."


class MemoryLifecyclePartialFailure(ApplicationError):
    code = "memory_lifecycle_partial_failure"
    message = "Memory lifecycle processing partially failed."

    def __init__(self, cause: Exception | None = None, *, actions: list[object] | None = None) -> None:
        super().__init__(cause)
        self.actions = list(actions or [])
