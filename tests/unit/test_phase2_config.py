from app.core.config import Settings


def test_phase2_settings_use_approved_retrieval_configuration() -> None:
    settings = Settings(_env_file=None)

    assert settings.qdrant_collection == "adaptive_memories_v1"
    assert settings.qdrant_timeout_seconds == 5.0
    assert settings.embedding_provider == "fastembed"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimensions == 384
    assert settings.embedding_cache_path == "/opt/fastembed-cache"
