"""The origin rule every call of the client judges its setting by."""

from __future__ import annotations

import re

import pytest

from speech_client.origin import Origin, check_origin, origin_of

_RULE = "origin must be http://host[:port] with nothing before or after it"


@pytest.mark.parametrize(
    "origin",
    [
        pytest.param("https://127.0.0.1:1", id="another-scheme"),
        pytest.param("HTTP://127.0.0.1:1", id="scheme-in-upper-case"),
        pytest.param("127.0.0.1:1", id="no-scheme"),
        pytest.param("http://:1", id="no-host"),
        pytest.param("http://127.0.0.1:1/health", id="path"),
        pytest.param("http://127.0.0.1:1?query=1", id="query"),
        pytest.param("http://127.0.0.1:1?", id="empty-query"),
        pytest.param("http://127.0.0.1:1#fragment", id="fragment"),
        pytest.param("http://127.0.0.1:1#", id="empty-fragment"),
        pytest.param("http://127.0.0.1:1\\health", id="backslash"),
        pytest.param(
            "http://made-up-user:made-up-password@127.0.0.1:1", id="user-and-password"
        ),
        pytest.param(
            "http://made-up-user\uff20127.0.0.1:1", id="full-width-at-before-the-host"
        ),
        pytest.param(" http://127.0.0.1:1", id="leading-blank"),
        pytest.param("http://127.0.0.1:1\n", id="trailing-line-break"),
        pytest.param("http://127.0.0.1\r\n:1", id="line-break"),
        pytest.param("http://127.0.\t0.1:1", id="tab"),
        pytest.param("http://127.0.0.1\x00.made-up:1", id="nul"),
        pytest.param("http://made up:1", id="blank"),
        pytest.param("http://made\xa0up:1", id="no-break-space"),
        pytest.param("http://made\x9fup:1", id="control-character"),
        pytest.param("http://127.0.0.1:made-up-port", id="port-that-is-no-number"),
        pytest.param("http://127.0.0.1:65536", id="port-past-the-last"),
        pytest.param("http://127.0.0.1:0", id="port-zero"),
        pytest.param("http://127.0.0.1:", id="colon-without-a-port"),
        pytest.param("http://[made-up]:1", id="brackets-around-no-address"),
        pytest.param("http://made..up:1", id="empty-label"),
        pytest.param(f"http://{'a' * 64}:1", id="label-too-long"),
        pytest.param("http://made\u200bup:1", id="zero-width-space-in-a-name"),
        pytest.param("http://made\xadup:1", id="soft-hyphen-in-a-name"),
        pytest.param("http://made\u200cup:1", id="non-joiner-in-a-name"),
        pytest.param("http://made\u200dup:1", id="joiner-in-a-name"),
        pytest.param("http://\u2764\ufe0f.example:1", id="variation-selector"),
        pytest.param("http://[fe80::1%et\u200bh0]:1", id="dropped-in-an-ipv6-zone"),
        pytest.param("http://xn--b\u200bcher-kva:1", id="dropped-in-an-xn-name"),
    ],
)
def test_a_refused_origin_raises_the_rule_and_chains_nothing(origin: str) -> None:
    with pytest.raises(ValueError, match=rf"^{re.escape(_RULE)}$") as raised:
        check_origin(origin)

    # The parser's and the resolver's errors quote the text.
    assert (raised.value.__cause__, raised.value.__context__) == (None, None)


@pytest.mark.parametrize(
    ("origin", "named"),
    [
        pytest.param("http://speech", Origin("speech", 80), id="host"),
        pytest.param(
            "http://speech.internal:8000",
            Origin("speech.internal", 8000),
            id="host-and-port",
        ),
        pytest.param("http://[::1]:8000", Origin("::1", 8000), id="ipv6"),
        pytest.param(
            "http://b\xfccher.example:8000",
            Origin("b\xfccher.example", 8000),
            id="international-name",
        ),
        pytest.param(
            "http://xn--bcher-kva.example:8000",
            Origin("xn--bcher-kva.example", 8000),
            id="xn-name",
        ),
    ],
)
def test_an_accepted_origin_names_its_host_and_port(origin: str, named: Origin) -> None:
    check_origin(origin)

    assert origin_of(origin) == named
