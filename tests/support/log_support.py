"""Reading what the service adds to its log records."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging


def log_field[Field](record: logging.LogRecord, name: str, kind: type[Field]) -> Field:
    """The field `name` the service added to `record`, which has to be a `kind`."""
    fields = vars(record)
    assert name in fields, f"log line {record.getMessage()!r} has no field {name!r}"
    value = fields[name]
    assert isinstance(value, kind), (
        f"log line {record.getMessage()!r}: {name!r} is {value!r}, no {kind.__name__}"
    )
    return value
