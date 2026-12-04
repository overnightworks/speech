# speech

## Commands

Run each in its project's own directory (the root, or `providers/qwen`).

- `uv run --locked ruff check` and `uv run --locked ruff format --check`: lint and format.
- `uv run --locked pytest -q <named tests>`: targeted tests. The default run deselects the `keycloak` and `browser` markers.
- `uv run --locked python scripts/generate_browser_wire.py`: rewrite `packages/browser/src/hop.ts` from `PcmFormat` and `speech_client.relay`; `--check` fails on a drifted or missing module.
- In `packages/browser`: `pnpm install --frozen-lockfile`, `pnpm run check`, `pnpm run build` and `pnpm run test:coverage`.
- In `packages/browser`: `node scripts/pack-release.js <destination>` packs the tarball into the empty `<destination>` and installs it into an empty project.
- `probe-run uv run --locked pytest -q -n 2 -m browser tests/test_wire_route_browser_*.py`: the browser flows (capture, player, its hold, played seconds and hold at a position) in Chromium against `packages/browser/dist` (build it first; `uv run --locked playwright install chromium` once); `SPEECH_BROWSER_CPU_THROTTLE=<factor>` slows the page's CPU that many times, as a loaded machine does; a failed player cell writes its page's state as JSON into `SPEECH_BROWSER_FAILURE_DIR`, which CI uploads as `browser-failures`.
- `uv run --locked --project ../qwen ruff check --config pyproject.toml .`: lint `providers/provider-contract`, from its directory.
- `probe-run uv run --locked pytest -q -m keycloak tests/test_callers_keycloak.py`: token shapes against a Keycloak you start yourself on a free port and name in `KEYCLOAK_URL`.
- `uv run python scripts/prove_speech.py`: stage proof of health and speaking; starts the providers and re-runs itself under `probe-run`.
- `uv run --locked python scripts/voice_lines.py --voice V --hearing-model M --device cpu|cuda [--language L] [--runs N] [--clip-seconds S] [--warmups N] [--route file|live|both] [--first-audio-max S] [--rtf-max X] [--final-max S] [--two-halves]`: the voice's first audio, real-time factor and hearing final through one started service, as one JSON on stdout (exit 3 when a given line is missed); the script's docstring owns the routes, the warm-ups and `--two-halves`, and it starts under `probe-run` unless `SPEECH_PROOF_UNDER_PROBE_RUN` is set.
- `uv run --locked python scripts/probe_sustained_speech.py --cache DIR`: the sustained-speech pair on pinned corpora, one JSON (exit 3: a minimum missed); `DIR` an existing directory, never under `/tmp`.

## Rules

- `providers/provider-contract` has no ruff and no lock of its own: never run `uv run ruff` there, it leaves a stray `uv.lock`.
- A new mandatory CI job is added by its display name to `mandatory_jobs` in `quality/config.toml`; the required check is `quality / verdict`.
- A new root entry is declared in `quality/config.toml` with a reason, or lives in its owner's directory.
- An advisory no relock reaches is allowlisted in `quality/config.toml` with its owning item and the model-library cap that holds it.
- `sonar-project.properties` carries only the keys the quality gate allows.
- The root and Qwen floors are `fail_under` in each project's `[tool.coverage.report]`, judged by `Speech: coverage reports` and the Qwen job; the browser flow floor is the exit of `page-coverage-report.js`.
- A local `pytest --cov` run is held to the root `fail_under` and fails on one layer's share: run `coverage run -m pytest <named tests>` with no `--cov`, as the CI layer jobs do.
- Coverage reports are `coverage-<job>.xml` with paths relative to the repository root, as `[tool.coverage.run]` in the root `pyproject.toml` sets, and the browser package's `coverage-<job>.lcov`, with paths from the repository root too.
- The GPU providers are live code: do not delete them as unused.

## Owners

- `packages/client` owns the wire's types.
- `docs/wire.md` owns the wire's ruled behaviour.

## Documents

- `README.md`: read when you start or configure the service.
- `docs/VISION.md`: read when you judge whether a change still serves the service's purpose.
- `docs/ARCHITECTURE.md`: read when you change a building block, the trust model or delivery.
- `docs/wire.md`: read when you change or call the speak, hear or live-hearing wire.
