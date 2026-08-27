from app.core.errors import LLMConfigurationError, LLMProviderUnavailable, LLMResponseInvalid


def test_phase3_errors_have_stable_non_sensitive_public_contracts() -> None:
    assert LLMConfigurationError.code == "llm_misconfigured"
    assert LLMConfigurationError.message == "Language model service is misconfigured."
    assert LLMProviderUnavailable.code == "llm_unavailable"
    assert LLMProviderUnavailable.message == "Language model service is unavailable."
    assert LLMResponseInvalid.code == "llm_response_invalid"
    assert LLMResponseInvalid.message == "Language model returned an invalid response."
