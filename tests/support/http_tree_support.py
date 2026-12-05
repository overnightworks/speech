"""A directory tree served over http on the loopback, and the requests it saw."""

from __future__ import annotations

import contextlib
import functools
import http.server
import threading
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class _Counting(http.server.SimpleHTTPRequestHandler):
    """Serves the tree and notes each path it answered."""

    requests: list[str]

    @override
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        self.requests.append(self.path)


@contextlib.contextmanager
def served_over_http(root: Path) -> Iterator[tuple[str, list[str]]]:
    """Serve `root`; yield its base URL and the paths requested so far."""
    requests: list[str] = []
    handler = type("Handler", (_Counting,), {"requests": requests})
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(handler, directory=str(root))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
