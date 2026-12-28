"""The origin of the client's calls: plain `http`, a host and a port, nothing else.

`check_origin` lets an app judge its setting before its first call. The whole
text is judged before it is parsed, since the parser drops line breaks, tabs,
leading blanks and user info; the parsed host must then encode as a name and hold
no character that encoding drops.
"""

from __future__ import annotations

import re
import stringprep
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

# Judged on the raw text: the parser drops line breaks, tabs, leading blanks and user
# info, while a WebSocket handshake sends that user info as a credential. The ranges
# are the control characters that `\s` leaves out.
_PLAIN_AUTHORITY: Final = re.compile(
    r"[^\s\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f/?#@\\]+"
)


@dataclass(frozen=True, slots=True)
class Origin:
    """Where the service listens."""

    host: str
    port: int


def _parsed_origin(url: str) -> Origin | None:
    """The origin `url` names, or `None` for any other text."""
    scheme, _, authority = url.partition("://")
    if scheme != "http" or not _PLAIN_AUTHORITY.fullmatch(authority):
        return None
    # The parser reads a colon with no port as no port at all.
    if authority.endswith(":"):
        return None
    try:
        address = urlsplit(url)
        host, port = address.hostname, address.port
        if host is None or port == 0:
            return None
        # The name encoding drops these, so a call would leave them out of the text.
        if any(map(stringprep.in_table_b1, host)):
            return None
        # The encoding the name lookup applies, whose error quotes the host.
        host.encode("idna")
    except ValueError:
        return None
    return Origin(host, 80 if port is None else port)


def origin_of(url: str) -> Origin:
    """The origin of `url`; a defect of the caller raises `ValueError`."""
    origin = _parsed_origin(url)
    if origin is None:
        # Raised outside any `except`: a chained parser error would quote the text.
        message = "origin must be http://host[:port] with nothing before or after it"
        raise ValueError(message)
    return origin


def check_origin(origin: str) -> None:
    """Raise the `ValueError` a call would raise for `origin`.

    Nothing is connected and no name is looked up. It returns nothing, so a
    pydantic `AfterValidator` needs a function of the app's own that calls it and
    returns the text: given this one, the validator would set the setting to
    `None`.
    """
    origin_of(origin)
