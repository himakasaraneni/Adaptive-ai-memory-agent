import json
import logging

from app.core.logging import JsonFormatter, configure_logging


def test_json_formatter_emits_machine_readable_event() -> None:
    """Catch logging output that loses its structured event fields."""
    record = logging.LogRecord(
        name="aama.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="service started",
        args=(),
        exc_info=None,
    )

    event = json.loads(JsonFormatter().format(record))

    assert event["level"] == "INFO"
    assert event["logger"] == "aama.test"
    assert event["message"] == "service started"
    assert event["timestamp"].endswith("Z")


def test_configure_logging_installs_one_json_stdout_handler() -> None:
    """Catch duplicate or unstructured handlers at application startup."""
    root_logger = logging.getLogger()
    previous_handlers = root_logger.handlers[:]
    previous_level = root_logger.level

    try:
        configure_logging("INFO")

        assert root_logger.level == logging.INFO
        assert len(root_logger.handlers) == 1
        assert isinstance(root_logger.handlers[0], logging.StreamHandler)
        assert isinstance(root_logger.handlers[0].formatter, JsonFormatter)
    finally:
        root_logger.handlers = previous_handlers
        root_logger.setLevel(previous_level)
