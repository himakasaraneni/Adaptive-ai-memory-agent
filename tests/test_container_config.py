import json
import subprocess


def test_compose_defines_api_qdrant_and_persistent_storage() -> None:
    """Catch invalid or incomplete resolved container topology."""
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    compose = json.loads(result.stdout)

    assert set(compose["services"]) == {"api", "qdrant"}
    assert compose["services"]["qdrant"]["healthcheck"]["test"]
    assert "qdrant_storage" in compose["volumes"]


def test_compose_wires_phase2_runtime_and_preserves_liveness_healthcheck() -> None:
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    compose = json.loads(result.stdout)
    api = compose["services"]["api"]

    assert api["environment"]["AAMA_EMBEDDING_MODEL"] == "BAAI/bge-small-en-v1.5"
    assert api["environment"]["AAMA_EMBEDDING_DIMENSIONS"] == "384"
    assert api["environment"]["AAMA_QDRANT_COLLECTION"] == "adaptive_memories_v1"
    assert api["depends_on"]["qdrant"]["condition"] == "service_healthy"
    healthcheck = " ".join(api["healthcheck"]["test"])
    assert "/health" in healthcheck
    assert "/ready" not in healthcheck


def test_compose_wires_bounded_phase3_chat_configuration_without_a_secret() -> None:
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    api = json.loads(result.stdout)["services"]["api"]
    environment = api["environment"]

    assert environment["AAMA_LLM_MODEL"] == "gpt-5-mini"
    assert environment["AAMA_LLM_TIMEOUT_SECONDS"] == "30"
    assert environment["AAMA_LLM_MAX_OUTPUT_TOKENS"] == "512"
    assert environment["AAMA_CHAT_DEFAULT_TOP_K"] == "5"
    assert environment["AAMA_CHAT_DEFAULT_SCORE_THRESHOLD"] == "0.65"
    assert environment["AAMA_CHAT_CONTEXT_MAX_CHARS"] == "8000"
    assert environment["AAMA_CHAT_MESSAGE_MAX_CHARS"] == "4000"
    assert environment["AAMA_LLM_API_KEY"] in ("", None)


def test_docker_context_excludes_local_model_cache() -> None:
    assert ".fastembed-cache" in open(".dockerignore", encoding="utf-8").read()
