
"""JSON logging: one JSON object per line, written to stdout."""

import json
import logging
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Convert log records into JSON lines."""

    def format(self, record):
        output = {
            "time": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        extra_fields = getattr(record, "fields", {})
        output.update(extra_fields)

        if record.exc_info:
            output["exception"] = self.formatException(record.exc_info)

        return json.dumps(output, ensure_ascii=False, default=str)


def get_logger(name="mp125-api"):
    """Create and configure a JSON logger."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())

        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger
