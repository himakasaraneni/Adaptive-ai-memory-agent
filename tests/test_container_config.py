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
