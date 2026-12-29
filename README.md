# Speech

The home server's speech service: it speaks text in the voices of a closed
catalogue and hears recordings and live audio for the apps that call it,
Presentator among them. This page is for the operator; an app developer reads
[the wire](docs/wire.md).

```mermaid
flowchart LR
    app[App] -->|workload token and person token| service[speech-service]
    service --> piper[Piper voices, resident]
    service --> qwen[Qwen3-TTS, GPU, own server]
    service --> whisper[faster-whisper, optional]
```

One process offers `GET /health`, the speak route, a recording route and a live
hearing WebSocket. Piper voices are resident; a GPU voice loads on first
request, or at start with `SPEECH_LOAD_GPU_VOICES_AT_START`; hearing is on when
`SPEECH_HEARING_MODEL` names a model. Only `/health` needs no token.

## Quick start

From the repository root, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run speech-fetch-voice
SPEECH_CONFIG_FILE=/absolute/path/to/speech.toml uv run speech-service
```

`speech-fetch-voice` fetches the offered voices at their catalogue pins
(`SPEECH_VOICES` narrows them); the service never downloads. It listens on
`127.0.0.1:8080` and refuses to start without the caller file;
[`docs/wire.md`](docs/wire.md) (WIRE-112) names its keys.

- **Hearing.** `uv run speech-fetch-hearing-model large-v3`, then
  `SPEECH_HEARING_MODEL=large-v3` (on a GPU also `uv sync --locked --extra gpu`).
  `small` fits a CPU but can mishear; `large-v3` where meaning counts.
  Sounds are on with hearing: build the sound model once with
  `uv run --locked --no-build --script scripts/build_sound_model.py ~/.cache/frame-mn10`
  (torch CPU, about a minute), or start with `SPEECH_SOUND_EVENTS=false`. The images carry it.
- **A GPU voice.** Set `SPEECH_PROVIDER_ROOT=$PWD/providers` (absolute), run `uv sync --locked`
  in `providers/qwen`, fetch again. Qwen runs on `cuda`, reserving 0.45 of it.
- **A container.** `Dockerfile` builds the small image: CPU, the Piper voices
  and `small`, all baked in at build, and no caller table. The platform
  (`apps/speech`) deploys it and mounts the table from its ConfigMap.

## The GPU image

Every release publishes `ghcr.io/overnightworks/speech:<version>` (small) and
`:<version>-gpu`, which bakes every catalogue voice and large-v3 and loads Qwen
and large-v3 at start. It is configured like the small image, except:

- **One GPU.** The voice's cache has a fixed size, so other programs may share
  the card, and all of them together must fit. Beside Qwen, large-v3 held a
  13.2 GB card on an RTX 3090; the service and Qwen server peaked at 12.7 GB of
  host RAM.
- **`/dev/shm`** above Docker's 64 MB default (`--shm-size` or `--ipc=host`):
  the server's stages pass data through it. **`/tmp`** writable for its compile
  caches.
- **Startup probe.** `/health` answers while models load, with `ready` false.
  A GPU voice's warm-up (one short synthesis per language) follows the health phase.
  Probe until `speaking.ready` and `hearing.ready` are true; allow 10 minutes,
  the server's 600 seconds, after which the process ends.

## Models

| Role | Model | Licence |
| --- | --- | --- |
| Piper, German | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) `de_DE-thorsten-medium` | Recordings CC0; weights under the piper-voices MIT repository; the `piper-tts` runtime is `GPL-3.0-or-later` |
| Piper, German | `de_DE-kerstin-medium` | Dataset CC0; fine-tuned from Hi-Fi TTS, CC BY 4.0 (NVIDIA), which needs credit |
| Piper, English | `en_US-norman-medium`, `en_US-ljspeech-medium`, `en_GB-cori-medium` | Public domain per each model card |
| Speaking, optional | [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice), speaker `ryan`, German and English | Apache-2.0 |
| Hearing, optional | [`Systran/faster-whisper-large-v3`](https://huggingface.co/Systran/faster-whisper-large-v3), [`-small`](https://huggingface.co/Systran/faster-whisper-small) | MIT |
| Sounds, in both images | [PretrainedSED](https://github.com/fschmid56/PretrainedSED) `frame_mn10`, converted to ONNX at image build; its `LICENSE` ships beside it | Code MIT; the author permits the checkpoints' use in applications ([#9](https://github.com/fschmid56/PretrainedSED/issues/9)); trained on AudioSet, whose ontology names are CC BY-SA 4.0 (Google) and credited here |

Each model is pinned to a revision. `speech-qwen-design-voice` (in
`providers/qwen`, GPU host) renders candidate voices offline from a description;
the VoiceDesign model is not part of the service. See `--help`.

## Settings

Every setting is read from `SPEECH_*`. The wire's settings are in
[`docs/wire.md`](docs/wire.md#settings-that-shape-the-wire); the process's own:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SPEECH_HOST` | `127.0.0.1` | Address the listener binds; a container sets `0.0.0.0` |
| `SPEECH_PORT` | `8080` | TCP port |
| `SPEECH_DEVICE` | `cuda` | Hearing's device, `cuda` or `cpu`; Piper stays on the CPU, Qwen on `cuda`; the CPU image sets `cpu`, the gpu stage `cuda` |
| `SPEECH_CATALOGUE_FILE` | the catalogue the service's package ships | Absolute path of another voice catalogue |
| `SPEECH_VOICE_CACHE` | `~/.cache/piper` | Where Piper's files are kept and fetched to; the images set `/opt/voices` |
| `SPEECH_HUGGINGFACE_CACHE` | the Hub cache | Where hearing's and Qwen's files are kept and fetched to; the images set `/opt/hearing` |
| `SPEECH_PROVIDER_ROOT` | none | Directory of the provider environments; a GPU voice needs it, and with it the default offer holds every catalogue voice |
| `SPEECH_SOUND_EVENTS` | `true` | With hearing, whether sounds are detected for a session that asks; `false` loads no sound model |
| `SPEECH_SOUND_MODEL_DIRECTORY` | `~/.cache/frame-mn10` | Absolute path of the model `scripts/build_sound_model.py` builds; the images set `/opt/sound-model` |
| `SPEECH_LOAD_GPU_VOICES_AT_START` | `false` | `true` loads every offered GPU voice at start and holds `/health` not ready until then |
| `LOG_LEVEL` | `info` | `debug` to `critical`; a malformed value stops the start |
| `SERVICE_VERSION` | none | The `version` of every log line |

## Install as a dependency

Three Python distributions and the browser package are released at one version,
the Git tag `vX.Y.Z`, and go to no registry. A host pins the Python
distributions under `[tool.uv.sources]`:

```toml
overnightworks-speech-client = { git = "https://github.com/overnightworks/speech", tag = "vX.Y.Z", subdirectory = "packages/client" }
overnightworks-speech-provider-contract = { git = "https://github.com/overnightworks/speech", tag = "vX.Y.Z", subdirectory = "providers/provider-contract" }
overnightworks-speech-service = { git = "https://github.com/overnightworks/speech", tag = "vX.Y.Z" }
```

The host pins each dependency a distribution declares by name only, as the
release notes list it. The service pin installs the CPU path; GPU hearing needs
`[gpu]`. The browser package is the release file
`https://github.com/overnightworks/speech/releases/download/vX.Y.Z/overnightworks-speech-browser-X.Y.Z.tgz`
(`sha512-` integrity in the notes). Its wire constants come from the
client of the same release, and speech's browser tests drive it through that
client's `speech_client.relay`: the proven pair.

`packages/client` and `packages/browser` document their calls;
`scripts/check_release.py` holds all four at one version.

## Release

An agent dispatches `release.yml` and `release-distributions.yml` with a
version once the release item's review and CI are green:

```sh
gh workflow run release.yml -f version=YYYY.MM.DD.N
gh workflow run release-distributions.yml -f version=X.Y.Z
```

`release.yml` builds, attests and pushes the gpu image, then the small one, and
sets the tag `vYYYY.MM.DD.N`; `release-distributions.yml` releases the three
distributions and the browser package at `X.Y.Z`. Both run quality's release
gate, described in
[quality's `docs/release.md`](https://github.com/overnightworks/quality/blob/main/docs/release.md).

If the small image fails after the gpu image was pushed, re-run the failed jobs
(`gh run rerun <run-id> --failed`): it builds the small image and the tag.

## Proofs

Each proof re-runs itself under `probe-run`, uses a free port and its own names,
and cleans up:

| Command | What it proves |
| --- | --- |
| `uv run python scripts/prove_speech.py` | Health and speaking of every offered Piper voice and two at once, ending in `PROOF_OK`; with a hearing model, a recording heard meanwhile. Without a card: `SPEECH_DEVICE=cpu` |
| `uv run python scripts/prove_hearing.py --device cpu --hearing-model small --record record.json` | Hearing, live and from a file, with the English Piper voice read from the service's voice cache (`speech-fetch-voice` fetches it); only a record with an empty `not_measured` is `complete` |
| `uv run python scripts/prove_image.py` | The built image under Compose, with `tests/fixtures/image/compose.proof.yaml` as its base file and `tests/fixtures/image/speech.toml` mounted as its caller table (CI job `Speech: image`) |

## Documentation

- [`docs/wire.md`](docs/wire.md): the speak, hearing and health wire, its refusals and settings, for app developers.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): the parts, the trust and the delivery, for an engineer changing the service.
- [`docs/VISION.md`](docs/VISION.md): what the service is for.
- [`AGENTS.md`](AGENTS.md): commands and checks, for agents.

Licence: [MIT](LICENSE).
