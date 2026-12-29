"""Hugging Face's snapshot downloader, typed as the provider calls it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable


class _Downloaders(Protocol):
    """The library's downloader, whose progress-bar parameter it leaves untyped."""

    snapshot_download: Callable[..., str]


def _downloaders() -> _Downloaders:
    import huggingface_hub

    return huggingface_hub


def snapshot_download() -> Callable[..., str]:
    """Load the library and give its `snapshot_download`."""
    return _downloaders().snapshot_download
