"""Hugging Face's downloaders, typed as the service calls them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import huggingface_hub

if TYPE_CHECKING:
    from collections.abc import Callable


class _Downloaders(Protocol):
    """The library's downloaders, whose progress-bar parameter it leaves untyped."""

    snapshot_download: Callable[..., str]
    hf_hub_download: Callable[..., str]


def _downloaders() -> _Downloaders:
    return huggingface_hub


snapshot_download = _downloaders().snapshot_download
hf_hub_download = _downloaders().hf_hub_download
