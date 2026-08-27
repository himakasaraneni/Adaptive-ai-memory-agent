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
