# What the service calls of ONNX Runtime.
import os
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

class NodeArg:
    @property
    def name(self) -> str: ...
    @property
    def shape(self) -> list[int | str | None]: ...

class SessionOptions:
    inter_op_num_threads: int
    intra_op_num_threads: int
    enable_cpu_mem_arena: bool
    log_severity_level: int

class RunOptions: ...
class SparseTensor: ...

class InferenceSession:
    def __init__(
        self,
        path_or_bytes: str | bytes | os.PathLike[str],
        sess_options: SessionOptions | None = None,
        providers: Sequence[str] | None = None,
    ) -> None: ...
    def get_inputs(self) -> Sequence[NodeArg]: ...
    def get_outputs(self) -> Sequence[NodeArg]: ...
    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, npt.NDArray[np.generic]],
        run_options: RunOptions | None = None,
    ) -> Sequence[
        npt.NDArray[np.generic] | SparseTensor | list[object] | dict[object, object]
    ]: ...
