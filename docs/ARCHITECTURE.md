# Architecture

Reader: an engineer changing a building block, the trust model or delivery.
[`README.md`](../README.md) starts the service, [`wire.md`](wire.md) owns the
wire and its settings, [`VISION.md`](VISION.md) its purpose.

## Context and Scope

One process on the home server keeps the Piper voices and a named hearing
model resident, runs each GPU voice in a child server, and serves them to apps
that speak or have audio heard for a person. It stores nothing.

```mermaid
flowchart LR
    app["App (both tokens)"] -->|speak, hear a recording, live hearing| listener[TCP listener]
    monitor["Uptime monitor"] -->|health| listener
    listener --> service[speech_service]
    service -->|starts it; HTTP over a Unix socket| providers["providers/*"]
    service -->|key set, https| issuer[Identity issuer]
```

## Building Block View

```mermaid
flowchart TB
    subgraph process[speech_service process]
        wire_route --> callers & hearing & live_session & recording & service
        service --> voice_slot & hearing & whisper_hearing & speaking
        voice_slot --> catalogue & speaking
        speaking --> piper[Piper engine] & provider_process
        live_session & recording --> hearing
        whisper_hearing --> hearing & voice_activity & sound_events
        live_session --> hearing_session --> voice_windows
        hearing --> sound_events
        voice_activity --> voice_windows
    end
    provider_process -->|Unix socket| qwen["providers/qwen: vLLM-Omni server"]
    client["packages/client"] -. shares wire types .-> wire_route
    browser["packages/browser"] -->|frames via the app's relay| client
```

- `src/speech_service`: `catalogue.py` loads the packaged `catalogue.toml` into typed
  records; `voice_slot.py` owns a voice's load job and `AdmissionGate`;
  `callers.py` decides who may call; `wire_route.py` serves the wire;
  `hearing.py` holds the engine port, the gate and the one submission worker;
  `whisper_hearing.py` the faster-whisper engine, the language identifier
  (behind its own port) and the hearing built from settings; `live_session.py`
  is a live socket's state machine, `hearing_session.py` schedules its turns, `voice_windows.py` holds the turn values
  and the detector protocols they read, `voice_activity.py` the streaming Silero VAD;
  `sound_events.py` runs the sound model on its own worker and owns which AudioSet labels
  make which sound (its `SoundModel` mirrors ONNX Runtime's two calls; the
  model's file and input names sit here); `pcm.py` holds the
  service's PCM16 figures (width from the wire's `PcmFormat`, the hearing
  models' 16 kHz) and conversions.
- `packages/client` owns the wire's types and the app's calls, `relay` among
  them, the speaking WAV's head with its AI mark (`wav_head`) and the `testing`
  package, a loopback fake of the service's speak, health and live-hearing
  routes for an app's tests.
  `packages/browser` captures and plays audio on an app's page; `scripts/generate_browser_wire.py`
  generates its `hop.ts`.
- `providers/*`: voices in their own uv projects with their own locks; the
  shared source is `providers/provider-contract`. Qwen's launcher is the
  service's direct child and runs vLLM-Omni's server as its own child; both stay
  in the launcher's process group.
- `Dockerfile`: the images, see Deployment View.

## Runtime View

A speak request: caller check, the voice's gate, then audio as rendered.

```mermaid
sequenceDiagram
    participant A as App
    participant R as wire_route
    participant C as callers
    participant S as voice_slot
    participant E as engine (Piper or Qwen server)
    A->>R: POST /v1/audio/speech (two tokens)
    R->>C: verify tokens against the key set
    C-->>R: person call or refusal
    R->>S: admit through the voice's gate
    S->>E: load once if idle, then synthesise
    E-->>A: audio chunks as they arrive
```

Live hearing is one state machine per socket: receiving never waits for a
decode, and one worker decodes ([wire.md](wire.md#hearing-live)).
A session asking for sounds has its audio scored on a second worker, so
neither waits for the other.

## Deployment View

The release builds, attests and pushes two images to GHCR, the gpu one first.
The platform (`apps/speech`) is the one deploy path: it runs the small image
from the dated tag, which fixes the code, dependencies, voices, hearing model
and catalogue. The caller table is no image part: the
platform's ConfigMap `speech` is the one live table, mounted at
`SPEECH_CONFIG_FILE`; a start without it fails. Nothing is fetched at
start: shipped commands fetch voices and models at pinned revisions; no service
code reaches a registry or hub.

- The small image has the Piper voices and hears with `small` on the CPU. Its
  readiness probe requires Piper and hearing ready; Qwen offered on it is refused
  `unavailable` and `/health` reports it not ready.
- The gpu image offers every catalogue voice, bakes Qwen's weights and
  large-v3, and loads both at start. Qwen's environment is uv-managed CPython
  3.12 (vLLM-Omni caps below the service's 3.14) beside CUDA 12 libraries and a
  C compiler for Triton. CI builds it on the standard runner after freeing
  its disk; the release builds and pushes it on the larger runner
  `speech-gpu-build`.
- Both images carry the sound model, `frame_mn10` as ONNX, in `/opt/sound-model`.
  A build-only stage converts it: wheel-only packages from the lock of
  `scripts/build_sound_model.py` (hashed, `--locked`), PretrainedSED's source and
  checkpoint each fetched at a pinned sha256 and asked for again after a failure
  that may pass, and the ONNX held to the PyTorch
  model on seeded noise and a CC0 clip before anything is written. The images
  take only the ONNX, its labels and the upstream `LICENSE` from that stage:
  its torch stays there, whatever torch the GPU image's Qwen environment brings.
- The images are built in layers ordered by what changes them. Each
  third-party environment (the service's, Qwen's, NVIDIA's libraries) and each
  weights set is a layer of its own that changes with its lock or pinned
  revision; the repository's own distributions land last, in layers a code change
  alone rewrites.
- The platform's NetworkPolicy admits ingress only, from the namespaces of the
  apps that call the service and of Gatus, on the service's port; it restricts
  no egress. The root is read-only, the user not root, no capability kept.
- One instance serves one address and one device; the platform starts one per card.
- On SIGTERM or SIGINT the service reports not ready, refuses new work and
  drains, bounded as [wire.md](wire.md#hearing-live) (WIRE-147) states. Each of
  the five close steps in `__main__.py` has a 5 s grace, then the process exits
  0. A pod's grace period covers the drain, the graces and the balancer's
  leaving; a replacement starts before the old pod stops.

## Crosscutting Concepts

### Trust

- Keycloak is the root; a registered app with valid tokens is trusted within its
  config, and can only slow another, bounded by the busy wait and input limit (WIRE-160).
- Every capability passes the caller check. Only `GET /health` and the refusals
  that carry no capability (404 `not_found`, 400 `unsupported_version`) answer
  before it. `/health` is reachable only from the namespaces the platform's
  NetworkPolicy admits (the apps that call the service and Gatus): the code
  binds `127.0.0.1` and the deployment sets `SPEECH_HOST`.
- Webauth verifies both tokens against the issuer's key set. The workload token
  carries the realm role of a registered app's client; the person's token names
  another subject in the app's group and the service group. A call an app makes
  as itself is refused. Issuer, group and apps are configuration
  (`SPEECH_CONFIG_FILE`); a refusal never names the failed token or claim.
- The process sets `ORT_DISABLE_TELEMETRY=1` unless the environment names a value,
  so onnxruntime's built-in telemetry opens no connection. The proof scripts and the
  test suite set it too.
- No token, subject or key-set address reaches a log, an error or a repr, and
  no spoken or heard text reaches a log.
- Qwen's server is reachable only through a Unix socket in a private 0700
  directory with a fresh path per start, so no port opens and a stale server is
  never mistaken for the new one. It sends no telemetry, runs offline from a
  pinned snapshot with no Python file. The launcher's parent-death signal ends
  the server's whole process group, stages included, when the service dies. A
  SIGTERM sent to the launcher alone is ignored by design: its handler does
  nothing, so the launcher waits for its server, which the service stops through
  its group stop; SIGINT or SIGKILL end the launcher, and the service then
  signals the group. The launcher clears wake directories a killed server left
  in `/dev/shm`, never following a link.
- The browser hop of the client's relay belongs to the app. The browser package
  holds no token, interprets no message and opens no device (the app grants the
  microphone in its `Permissions-Policy`); its frames are untrusted and bounded. A
  text frame the page sends reaches the app's server only through `on_text`,
  bounded like every frame, and the app validates it.
  The app serves the capture worklet and hands the player its URL, same-origin;
  webauth's `script-src 'self'` and `connect-src 'self'` admit both.

### Logging

Every line is logline's JSON record under the service name `speech`, with closed
codes on failure; a provider's stderr tail (at most 64 KiB) is logged once, with
the load's failure. Nothing is written per chunk.

### Failure isolation

A failed load, missing files or a crashed Qwen server make that voice refuse 503
`unavailable` and report not ready while the others keep serving; the next
request loads it again. A GPU voice's load includes one short synthesis per
language it offers, so a voice that has not warmed is not loaded. A server that
cannot be reaped ends the process. A hearing load that fails for want of a
resource leaves the process up with hearing not ready; a misconfiguration stops
the start naming the setting.

### Proof strategy

Tests beside the code drive real entry points, the README's proof scripts and
Chromium browser flows prove the rest. A GPU voice is proven in CI with a fake
launcher; the image's speaking and hearing on the card by a GPU run.

The core line runs at the import contract `core-imports-no-adapter` in
`pyproject.toml`: a core module and its tests import no server, process,
socket, model, sign-in or settings library, and every other test module that
reaches one carries the `integration` mark.

Python branch coverage of the root project is measured over four layers
together: the unit tests, the Chromium browser flows, the Keycloak token shapes
and the image proof each write their own data file, and `Speech: coverage
reports` combines them into `coverage-root.xml` and judges the root floor, the
`fail_under` of `[tool.coverage.report]`. The Qwen project runs on its own
interpreter, so it is its own layer with its own report, and its job judges its
floor, the `fail_under` of its own pyproject. A floor lives in that one key and
only rises.

The image build's sound-model stage is measured where it runs: it executes
`scripts/build_sound_model.py` under coverage in every build, and the image job
exports that stage's data file and combines it into the image job's data file. Its
torch-bound conversion and parity check are reached by no other layer.

## Constraints and reasons

- **The operator owns the card.** The service arbitrates nothing; `SPEECH_VOICES`
  is his switch, and a loaded GPU voice keeps the card until the process ends.
- **The service never downloads**, so the dated tag fixes what runs and the
  container needs no egress beyond the issuer's key set.
- **A replica holds connections only**: a live session stays on the process that
  serves its socket and is drained on a stop, so replicas need no sticky routing.
  speech holds no truth and no state shared across pods: speaking and hearing
  are requests, a live hearing session lives in one process and a drained pod
  ends it with `1012` for the client to reopen, and the models are baked into the
  image. That is why it runs neither Postgres nor Redis.
- **Speaking and hearing are separate admission resources**, each with its own
  gate, so a busy synthesis never refuses a recording nor a busy decode a speak
  request. A lease is given back only when the native call returns, because
  CTranslate2 cannot be interrupted.
- **A shared load is never cancelled by a leaving request**, and an engine is
  closed only off the event loop, so a retry starts only once no server of that
  voice remains.
- **Hearing is deterministic and local.** faster-whisper decodes greedily from
  the pinned snapshot; turns start and end on Silero VAD, not loudness, and the
  language choice sits behind a port the session and decode never see.
- **Sound events are opt-in per session**, so a client that does not ask sees the
  wire it saw before; `SPEECH_SOUND_EVENTS=false` loads no model at all. The label
  mapping, Applause folded into Clapping included, is the service's own.
- **Piper's marks come from its own espeak-ng** (ctypes, after each sentence's
  audio left), as piper-tts has no API for text positions; a failed load check
  switches them off.
- **Piper is resident and on the CPU**, so a taken card never silences speaking
  and a failed Piper load ends the process. With hearing on `cpu`, speaking and
  hearing share the CPU.

## Not chosen

- **Kokoro-German:** no documented German; reopens when German is trained.
- **XTTS-v2 and forks:** the Coqui licence excludes commercial use; reopens on a
  permissive licence.
- **Orpheus (`Thorsten-Voice/tv-orpheus-v1`):** a 3B talker, first audio never
  measured; reopens when measured inside the one-second target.
- **Engines as their own pods:** a sidecar leaves the private directory and the
  caller check; reopens when the GPU engine must roll alone or a second card exists.
- **Chatterbox, Magpie, VoxCPM:** each costs its own environment, weights and
  card proof; reopens when the operator names one.
- **Piper `thorsten-high`:** first audio over the one-second target; reopens if
  the target moves.
- **A registry for the browser package:** it splits the hop's ends over two
  channels; reopens when the Python client goes to the same registry.
- **A git pin for the browser package:** `dist` is not in git; reopens when the
  built package is committed or built on install.
- **Arbitrating the card:** reopens with a second card or platform reservation.

## Risks and Technical Debt

- A long Qwen synthesis can outlast `SPEECH_BUSY_WAIT_SECONDS`, so a second request
  may answer `busy`. Without the start setting the first request also waits about
  five minutes for the server to load.
- The service imports `piper-tts`, which is `GPL-3.0-or-later`, in an MIT
  repository; the obligation that follows is not settled here.
- The sound model's weights are trained on AudioSet, whose terms are not settled
  here, as with Piper's GPL; PretrainedSED's code is MIT and its author permits
  the checkpoints' use in applications.
- Loudspeaker echo can raise a sound, as it can hold a speaking agent; it is
  judged in use. The cost of scoring beside a decode, about 4.5 % of one core per
  session, is not judged under load.
- Neither Dependabot nor the quality gate's advisory scan reads the inline
  header or the lock of `scripts/build_sound_model.py`, so its pins, coverage's
  among them, move by hand and its packages are not scanned for advisories.
- A copied token works until its `exp`, with no leeway or sender constraint. A
  live hearing session outlives a token's expiry; the app ends it.
