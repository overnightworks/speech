"""One speech server process over fake engines, started by the two-process drain tests.

Run as `python -m tests.support.drain_server_support`; it serves `SPEECH_PORT` through
the serve loop over the configured callers, whose key set is fetched over HTTPS.
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from speech_service import __main__
from speech_service.config import Settings
from speech_service.hearing import Heard, Hearing
from speech_service.loop_clock import LoopClock
from tests.support.fakes_support import FakeSpeaking, fake_runtime
from tests.support.hear_support import FakeHearing
from tests.support.poll_support import poll
from tests.support.serve_support import serve_runtime

if TYPE_CHECKING:
    from collections.abc import Generator

    from speech_client.wire import Language
    from speech_service.service import Runtime

RELEASE_FILE_VARIABLE = "DRAIN_RELEASE_FILE"
HEARING_HOLD_FILE_VARIABLE = "DRAIN_HEARING_HOLD_FILE"
HEARING_ENTERED_SUFFIX = ".entered"
_RELEASE_WAIT_SECONDS = 30.0
_RELEASE_POLL_SECONDS = 0.01


class HeldSpeaking(FakeSpeaking):
    """Speaks its first chunk, holds the rest until a file appears, and fails if closed.

    A close under a running stream is what a cut speak stream looks like.
    """

    def __init__(self, release_file: Path) -> None:
        """Hold every stream until `release_file` exists."""
        super().__init__()
        self._release_file = release_file
        self._closed = threading.Event()

    def pcm_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Generator[bytes]:
        """The first chunk at once, the rest once released."""
        chunks = super().pcm_chunks(text, language, instructions)
        yield next(chunks)
        poll(
            lambda: self._release_file.exists() or self._closed.is_set(),
            within=_RELEASE_WAIT_SECONDS,
            interval=_RELEASE_POLL_SECONDS,
        )
        if not self._release_file.exists():
            message = "the engine was closed under a running stream"
            raise RuntimeError(message)
        yield from chunks

    def close(self) -> None:
        """Fail every stream that is still held."""
        self._closed.set()


class HeldHearing(FakeHearing):
    """Hears at once, or once its hold file is gone, and notes it began to hear."""

    def __init__(self, hold_file: Path) -> None:
        """Hold every decode while `hold_file` exists."""
        super().__init__()
        self._hold_file = hold_file

    def transcribe(
        self,
        pcm: bytes,
        languages: tuple[Language, ...],
        voiced_seconds: float = 0.0,
    ) -> Heard:
        """Note the decode, wait out the hold, then hear as the fake does."""
        self._hold_file.with_suffix(HEARING_ENTERED_SUFFIX).touch()
        poll(
            lambda: not self._hold_file.exists(),
            within=_RELEASE_WAIT_SECONDS,
            interval=_RELEASE_POLL_SECONDS,
        )
        return super().transcribe(pcm, languages, voiced_seconds)


def _runtime() -> Runtime:
    release_file = Path(os.environ[RELEASE_FILE_VARIABLE])
    hold_file = Path(os.environ[HEARING_HOLD_FILE_VARIABLE])
    return fake_runtime(
        lambda _voice: HeldSpeaking(release_file),
        hearing=Hearing(HeldHearing(hold_file), LoopClock()),
    )


async def _serve() -> int:
    settings = Settings()
    return await serve_runtime(
        settings,
        _runtime(),
        callers=__main__.load_callers(settings),
    )


def main() -> None:
    """Serve over the fake engines until a stop signal."""
    raise SystemExit(asyncio.run(_serve()))


if __name__ == "__main__":
    main()
