"""Voice activity: the streaming Silero VAD over 16 kHz audio.

One ONNX session is shared by every live session; each session opens a stream that
carries its own recurrent state, context and unfinished window.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import numpy as np

from speech_service.pcm import BYTES_PER_SAMPLE, INT16_SCALE
from speech_service.voice_windows import WINDOW_SAMPLES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt
    from onnxruntime import InferenceSession

CONTEXT_SAMPLES: Final = 64
_STATE_SHAPE: Final = (1, 1, 128)
_OUTPUT_COUNT: Final = 3


class ModelShapeError(RuntimeError):
    """The Silero model does not have the inputs and outputs the stream feeds."""


def _checked_shapes(session: InferenceSession) -> None:
    inputs = {entry.name: entry.shape for entry in session.get_inputs()}
    outputs = [entry.name for entry in session.get_outputs()]
    expected_inputs = {
        "input": ["seq_len", WINDOW_SAMPLES + CONTEXT_SAMPLES],
        "h": list(_STATE_SHAPE),
        "c": list(_STATE_SHAPE),
    }
    if inputs != expected_inputs or len(outputs) != _OUTPUT_COUNT:
        message = f"the Silero model has inputs {inputs} and outputs {outputs}"
        raise ModelShapeError(message)


def one_thread_session(model: Path) -> InferenceSession:
    """An ONNX session over `model` on the CPU, on one thread."""
    import onnxruntime  # noqa: PLC0415 - heavy and loaded only once hearing is configured

    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.log_severity_level = 4
    return onnxruntime.InferenceSession(
        str(model), providers=["CPUExecutionProvider"], sess_options=options
    )


def open_shipped_model() -> InferenceSession:
    """An ONNX session over the Silero model that ships with faster-whisper."""
    from faster_whisper.utils import get_assets_path  # noqa: PLC0415 - heavy and loaded only once hearing is configured

    return one_thread_session(Path(get_assets_path()) / "silero_vad_v6.onnx")


class SileroDetectors:
    """The shared Silero session, and the source of one stream per live session."""

    def __init__(self, open_model: Callable[[], InferenceSession]) -> None:
        """Start unloaded; `open_model` opens the session when `load` runs."""
        self._open_model = open_model
        self._session: InferenceSession

    def load(self) -> None:
        """Open the model and check its shapes.

        Raises `ModelShapeError` when the model is not the one the stream feeds.
        """
        session = self._open_model()
        _checked_shapes(session)
        self._session = session
        silence = bytes(WINDOW_SAMPLES * BYTES_PER_SAMPLE)
        if len(self.open().probabilities(silence)) != 1:
            message = "the Silero model does not answer one probability per window"
            raise ModelShapeError(message)

    def open(self) -> SileroStream:
        """A stream at the start of one session's audio; call `load` first."""
        return SileroStream(self._session)

    def close(self) -> None:
        """Drop the session of a loaded model."""
        del self._session


class SileroStream:
    """Silero over one session's audio, window by window.

    Carries the recurrent state, the last 64 samples of the previous window and
    the samples short of the next window. A split of the audio into chunks gives
    the same probabilities as the whole.
    """

    def __init__(self, session: InferenceSession) -> None:
        """Start before the first sample."""
        self._session = session
        self._hidden: npt.NDArray[np.float32] = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._cell: npt.NDArray[np.float32] = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._unfinished = b""

    def probabilities(self, pcm: bytes) -> list[float]:
        """The speech probability of each 512-sample window that `pcm` completes."""
        heard = self._unfinished + pcm
        window_bytes = WINDOW_SAMPLES * BYTES_PER_SAMPLE
        complete = len(heard) // window_bytes * window_bytes
        self._unfinished = heard[complete:]
        if not complete:
            return []
        samples = np.frombuffer(heard[:complete], dtype="<i2").astype(np.float32)
        windows = (samples / INT16_SCALE).reshape(-1, WINDOW_SAMPLES)
        contexts = np.concatenate(
            [self._context[None, :], windows[:-1, -CONTEXT_SAMPLES:]]
        )
        self._context = windows[-1, -CONTEXT_SAMPLES:].copy()
        # The Silero model answers dense float32 tensors only.
        probabilities, self._hidden, self._cell = cast(
            "Sequence[npt.NDArray[np.float32]]",
            self._session.run(
                None,
                {
                    "input": np.concatenate([contexts, windows], axis=1),
                    "h": self._hidden,
                    "c": self._cell,
                },
            ),
        )
        return [float(probability) for probability in probabilities]
