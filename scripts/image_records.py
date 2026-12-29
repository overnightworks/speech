"""What the image proof's callers saw: one answer, one live turn, one sound turn."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from speech_client.utterances import HeardSound


@dataclass(frozen=True)
class Reply:
    """One answer, or the lack of it, as the caller container saw it."""

    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True)
class LiveOutcome:
    """How a live turn ended: its final and partials, or the error that stopped it."""

    final: str | None
    partials: tuple[str, ...]
    error: str | None
    language: str | None = None


@dataclass(frozen=True)
class SoundOutcome:
    """How a sound turn ended: the sounds it heard, or the error that stopped it."""

    sounds: tuple[HeardSound, ...]
    error: str | None
