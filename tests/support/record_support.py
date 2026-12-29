"""Read a script's JSON record level by level, each level checked to be a mapping."""

from __future__ import annotations

from typing import Final

from pydantic import TypeAdapter

_MAPPING: Final = TypeAdapter(dict[str, object])
_SEQUENCE: Final = TypeAdapter(list[object])


def entry(record: object, *keys: str) -> object:
    """The value `record` holds under `keys`, one level each."""
    for key in keys:
        record = _MAPPING.validate_python(record)[key]
    return record


def mapping(record: object, *keys: str) -> dict[str, object]:
    """The mapping `record` holds under `keys`."""
    return _MAPPING.validate_python(entry(record, *keys))


def sequence(record: object, *keys: str) -> list[object]:
    """The list `record` holds under `keys`."""
    return _SEQUENCE.validate_python(entry(record, *keys))
