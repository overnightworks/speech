# What the sound model's build calls of torch, at the version its lock pins.
from types import TracebackType

import numpy as np
import numpy.typing as npt
from torch import nn as nn
from torch import onnx as onnx

class Size(tuple[int, ...]): ...

class Tensor:
    @property
    def shape(self) -> Size: ...
    def numpy(self) -> npt.NDArray[np.float32]: ...

class _NoGrad:
    def __enter__(self) -> None: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

no_grad: type[_NoGrad]

def from_numpy(ndarray: npt.NDArray[np.generic]) -> Tensor: ...
def sigmoid(tensor: Tensor, /) -> Tensor: ...
def zeros(*size: int) -> Tensor: ...
