"""What the speaking tests read from the items a stream yielded between its ends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from speech_client.speak import SpokenChunk

if TYPE_CHECKING:
    from collections.abc import Sequence


def spoken(items: Sequence[object]) -> list[SpokenChunk]:
    """`items`, every one of which must be a chunk."""
    chunks = [item for item in items if isinstance(item, SpokenChunk)]
    assert len(chunks) == len(items), items
    return chunks
