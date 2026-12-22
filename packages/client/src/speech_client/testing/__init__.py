"""A loopback fake of the speech service, for an app's tests of its calls.

`FakeSpeechService` is a context manager. On entry it serves one origin on
127.0.0.1, on a thread and event loop of its own, for the speak, health and
Realtime hearing routes. `answer_health`, `answer_speech` and `answer_upgrades`
queue the answers still to come: each request takes the next, and the last
answers every request after it. `health_requests`, `speech_requests` and
`upgrades` hold what was asked, each speak parsed as the wire's `SpeechRequest`;
`sessions` holds the accepted upgrades. Every answer is built from the client's
own owners (`wav_head`, `wire`, `realtime_wire`), so the fake follows the wire
where it moves. The package imports no test framework, keeps no module-level
state and listens only on 127.0.0.1.

An `AudioAnswer` with `held_before` leaves its status and headers, then waits
before that chunk or event until `release()`, which opens every speak answer
taken so far; an answer taken after the call holds until the next one.

A `SessionAnswer` takes the client's `session.update`, says `session.created`
unless told not to, then plays its steps and those `ServedSession.play` adds; a
refused upgrade is only an `UpgradeAsked`. `wait_until` is the one bounded wait.
A `NoAnswer` reads and records the upgrade, then closes the connection without a
byte, as a crashed service or a proxy in front does. `ServedSession.hold_close_reply`
holds the reply to the client's own close until it is called again with `held=False`.
The front of the origin relays an upgrade to an internal `websockets` server on
the same loop and passes the bytes both ways. That server's logger is the
package's own `speech_client.testing.socket`, set above `CRITICAL`; no global
logger is touched.

Lifecycle and failures:

- A request is recorded before the first byte of its answer is written. Records
  are snapshots.
- A request the wire does not allow (an unknown method or path, a speech body
  that is no `SpeechRequest`, a `Content-Length` that is no whole number, a head
  over 64 KiB) is answered `400` with an empty body; a frame that is no client
  event, a binary frame included, closes its session with 1008; an audio append
  that is no PCM16 in base64 is answered with the service's `error` and a normal
  close (WIRE-60). The exit raises each as an `OffWireRequestError`, never naming
  a header value or body text.
- An upgrade the internal `websockets` server refuses is no session; the exit
  raises it as an `OffWireRequestError` too.
- The exit stops the fake first, then raises every defect it took as one
  `ExceptionGroup`; a test body's own error is chained as its context.
- The stop cancels the connections, held answers and steps still running,
  aborts the open connections without waiting for a peer, closes the servers and
  joins the thread, each step within five seconds: a stuck loop raises
  `TimeoutError`.
- A fake can be entered again after its exit; each entry serves a new origin,
  while the records and the queued answers carry over from one entry to the next.
- A client that leaves mid-request, mid-answer or mid-session is no defect. Any
  other error on the fake's thread stays on its task and reaches the exit.

The HTTP is hand-written HTTP/1.1 over asyncio streams, one request per
connection. `http.server` is rejected because it cannot share one origin with a
WebSocket upgrade, and FastAPI or uvicorn because they would be a new dependency
of the published client.

`SayText` sends text frames verbatim, the one way to send a session frame the
wire does not allow (an unknown `type`, an invalid payload, text that is no JSON).

Not served: answers off the wire at the upgrade or on HTTP (each app keeps a raw
listener for them). An `opus` request is answered with the parts verbatim under
`audio/ogg`: the fake builds no Ogg, so a test that asks for `opus` queues its
own Ogg Opus parts, which carry the mark.
"""

from speech_client.testing._hearing import (
    BareAnswer,
    Close,
    Drop,
    NoAnswer,
    Open,
    Say,
    SayText,
    ServedSession,
    SessionAnswer,
    Step,
    TakeAudio,
    UpgradeAnswer,
    UpgradeAsked,
    transcript_completed,
)
from speech_client.testing._origin import (
    WAIT_POLL_SECONDS,
    WAIT_SECONDS,
    FakeSpeechService,
    wait_until,
)
from speech_client.testing._speaking import (
    SAMPLE_RATE,
    AudioAnswer,
    HealthAsked,
    OffWireRequestError,
    RefusalAnswer,
    Sentence,
    SpeechAsked,
    health_offering,
)

__all__ = [
    "SAMPLE_RATE",
    "WAIT_POLL_SECONDS",
    "WAIT_SECONDS",
    "AudioAnswer",
    "BareAnswer",
    "Close",
    "Drop",
    "FakeSpeechService",
    "HealthAsked",
    "NoAnswer",
    "OffWireRequestError",
    "Open",
    "RefusalAnswer",
    "Say",
    "SayText",
    "Sentence",
    "ServedSession",
    "SessionAnswer",
    "SpeechAsked",
    "Step",
    "TakeAudio",
    "UpgradeAnswer",
    "UpgradeAsked",
    "health_offering",
    "transcript_completed",
    "wait_until",
]
