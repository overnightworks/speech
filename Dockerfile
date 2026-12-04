# Both base images are held by digest, because a tag is a name its owner may
# move; Dependabot's docker entry moves the digest through review, and it reads
# only FROM lines, so uv is a stage of its own. The last stage is the small
# image, the default target; the gpu image is the `gpu` target.

# The hearing model the small image fetches and names; both stages read it.
ARG HEARING_MODEL=small

FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv
FROM python:3.14-slim@sha256:a2b82f3c48559aa0a8446d9af49826b6e2b2016f4cd2afabfe6013ec53729170 AS python-base
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app

# The repository's own distributions and their locks, the one input of every
# install of them: a stage the final stages mount, so the context's allowlist
# stays what the image copies and no source lands in a layer as a file.
FROM scratch AS sources
COPY pyproject.toml uv.lock /
COPY packages/client/pyproject.toml /packages/client/pyproject.toml
COPY packages/client/src /packages/client/src
COPY providers/provider-contract/pyproject.toml /providers/provider-contract/pyproject.toml
COPY providers/provider-contract/src /providers/provider-contract/src
COPY providers/qwen/pyproject.toml providers/qwen/uv.lock /providers/qwen/
COPY providers/qwen/src /providers/qwen/src
COPY src /src

# The third-party environment: every package the lock names except the
# repository's own distributions, so no change to the repository's source
# rewrites it. uv and git exist only in this stage, because uv needs git to
# fetch the git-pinned webauth and logline; the final stages copy the
# environment and carry neither.
FROM python-base AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
# The interpreter is the image's own, so uv never downloads another one.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1
RUN apt-get update \
 && apt-get install --yes --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
COPY packages/client/pyproject.toml packages/client/pyproject.toml
COPY providers/provider-contract/pyproject.toml providers/provider-contract/pyproject.toml
# Third-party packages are wheel-only: --no-build refuses a source distribution,
# whose build script would run third-party code during the image build. The
# git-pinned webauth and logline are sources and build in the next step, with
# the exact build tools their pyprojects pin. The repository's own
# distributions are installed after this stage, in a layer of their own.
RUN uv sync --locked --no-dev --no-editable --no-install-project --no-build \
    --no-install-package overnightworks-webauth \
    --no-install-package overnightworks-logline \
    --no-install-package overnightworks-speech-client \
    --no-install-package overnightworks-speech-provider-contract
RUN uv sync --locked --no-dev --no-editable --no-install-project \
    --no-install-package overnightworks-speech-client \
    --no-install-package overnightworks-speech-provider-contract

# The repository's own distributions on the third-party environment, for the
# stages that run the shipped commands. The final stages install them again,
# on a copy of the environment, as a layer of their own.
FROM dependencies AS distributions
RUN --mount=from=sources,target=/build,rw \
    uv sync --directory /build --locked --no-dev --no-editable

# The catalogue's voices and the hearing model are fetched here, each at its
# pinned revision (Piper's voices also checked against their hashes). The Hub's
# own cache and logs stay in this stage.
FROM distributions AS weights
ARG HEARING_MODEL
ENV HF_HOME=/tmp/huggingface \
    SPEECH_VOICE_CACHE=/opt/voices \
    SPEECH_HUGGINGFACE_CACHE=/opt/hearing
RUN speech-fetch-voice && speech-fetch-hearing-model "$HEARING_MODEL"

# The sound model is converted to ONNX here and only its four files leave: this
# stage's torch stays in it, so neither final image takes torch from it. The
# script pins and hashes every package in its own lock, --locked refuses a
# header that drifted from it, and --no-build keeps third-party packages
# wheel-only, as above. The script checks the ONNX against the PyTorch model
# before it writes anything. It runs under coverage in every build: the script's
# own coverage package, started by its .pth from the root pyproject.toml's
# settings, writes the data file the stage after this one hands out.
FROM python-base AS sound-model
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1
RUN apt-get update \
 && apt-get install --yes --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY pyproject.toml pyproject.toml
COPY scripts/build_sound_model.py scripts/build_sound_model.py.lock scripts/
COPY scripts/sound_reference/laughter.wav scripts/sound_reference/laughter.wav
RUN mkdir /coverage \
 && COVERAGE_PROCESS_START=/build/pyproject.toml COVERAGE_FILE=/coverage/.coverage.image \
    uv run --locked --no-build --script scripts/build_sound_model.py /opt/sound-model

# The coverage data of that run alone, for the image job to export with
# `--target sound-model-coverage`; it is not the last stage, so no build
# without a target makes it the image.
FROM scratch AS sound-model-coverage
COPY --from=sound-model /coverage /

# The gpu image: the same service on the card, with the Qwen voice and the large
# hearing model. The service venv gains the CUDA 12 libraries CTranslate2 loads
# (the gpu extra); speech_service.cuda_libs finds them in that venv. Still
# without the repository's own distributions, and wheel-only.
FROM dependencies AS gpu-dependencies
RUN uv sync --locked --no-dev --no-editable --no-install-project --no-build --inexact --extra gpu \
    --no-install-package overnightworks-webauth \
    --no-install-package overnightworks-logline \
    --no-install-package overnightworks-speech-client \
    --no-install-package overnightworks-speech-provider-contract

# Every offered voice and large-v3, each at its pinned revision: the provider
# root makes the offer every catalogue voice, as in the gpu stage. Qwen's files
# and the hearing model share the Hub cache.
FROM distributions AS gpu-weights
ENV HF_HOME=/tmp/huggingface \
    SPEECH_VOICE_CACHE=/opt/voices \
    SPEECH_HUGGINGFACE_CACHE=/opt/hearing \
    SPEECH_PROVIDER_ROOT=/opt/providers
RUN speech-fetch-voice && speech-fetch-hearing-model large-v3

# The Qwen provider is its own project on CPython 3.12, which vLLM-Omni caps
# below 3.14. uv installs that interpreter here, and the uv image's digest fixes
# which build of it. The environment is complete (CUDA 13 libraries and
# FlashInfer included) and is split into two layers in the gpu stage, which adds
# the repository's own two distributions as a third.
FROM python-base AS qwen-environment
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON=3.12 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/providers/qwen/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1
RUN apt-get update \
 && apt-get install --yes --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build/providers/qwen
COPY providers/qwen/pyproject.toml providers/qwen/uv.lock ./
COPY providers/provider-contract/pyproject.toml ../provider-contract/pyproject.toml
# Wheel-only for third-party packages, as in the service's environment; the
# provider contract and the Qwen source install in the gpu stage.
RUN uv sync --locked --no-dev --no-editable --no-install-project --no-build \
    --no-install-package overnightworks-speech-provider-contract
# NVIDIA's libraries are the largest part of the environment, and a layer stays
# under 10 GB: they move out, so the next stage copies them as a layer of their
# own and the rest of the environment as another.
RUN mv /opt/providers/qwen/.venv/lib/python3.12/site-packages/nvidia /opt/qwen-nvidia

FROM python-base AS gpu
# Triton builds its CUDA utility module from C source at run time.
RUN apt-get update \
 && apt-get install --yes --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
COPY --from=gpu-dependencies /opt/venv /opt/venv
COPY --from=gpu-weights /opt/voices /opt/voices
COPY --from=gpu-weights /opt/hearing /opt/hearing
COPY --from=sound-model /opt/sound-model /opt/sound-model
COPY --from=qwen-environment /opt/python /opt/python
COPY --from=qwen-environment /opt/qwen-nvidia /opt/providers/qwen/.venv/lib/python3.12/site-packages/nvidia
COPY --from=qwen-environment /opt/providers/qwen/.venv /opt/providers/qwen/.venv
# The repository's own distributions, the last layers a release rewrites: uv
# is a build mount, git is not needed because webauth and logline are installed,
# and --inexact leaves the third-party packages as the layers above hold them.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=sources,target=/build,rw \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 \
    uv sync --directory /build --locked --no-dev --no-editable --inexact --extra gpu \
    --no-install-package overnightworks-webauth \
    --no-install-package overnightworks-logline
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=sources,target=/build,rw \
    UV_PROJECT_ENVIRONMENT=/opt/providers/qwen/.venv UV_PYTHON=3.12 UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 \
    uv sync --directory /build/providers/qwen --locked --no-dev --no-editable --inexact
COPY deploy/speech.toml deploy/speech.toml
ENV SPEECH_VOICE_CACHE=/opt/voices \
    SPEECH_HUGGINGFACE_CACHE=/opt/hearing \
    SPEECH_PROVIDER_ROOT=/opt/providers \
    SPEECH_LOAD_GPU_VOICES_AT_START=true \
    SPEECH_HEARING_MODEL=large-v3 \
    SPEECH_SOUND_MODEL_DIRECTORY=/opt/sound-model \
    SPEECH_DEVICE=cuda
RUN useradd --no-create-home --uid 1001 speech
USER 1001

CMD ["speech-service"]

FROM python-base
ARG HEARING_MODEL
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=weights /opt/voices /opt/voices
COPY --from=weights /opt/hearing /opt/hearing
COPY --from=sound-model /opt/sound-model /opt/sound-model
# The repository's own distributions, the last layer a release rewrites; the
# gpu stage explains the mounts.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=sources,target=/build,rw \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 \
    uv sync --directory /build --locked --no-dev --no-editable --inexact \
    --no-install-package overnightworks-webauth \
    --no-install-package overnightworks-logline
COPY deploy/speech.toml deploy/speech.toml
ENV SPEECH_VOICE_CACHE=/opt/voices \
    SPEECH_HUGGINGFACE_CACHE=/opt/hearing \
    SPEECH_SOUND_MODEL_DIRECTORY=/opt/sound-model \
    SPEECH_DEVICE=cpu \
    SPEECH_HEARING_MODEL=$HEARING_MODEL
RUN useradd --no-create-home --uid 1001 speech
USER 1001

CMD ["speech-service"]
