from collections.abc import Sequence

from torch import Tensor
from torch.nn import Module

class ONNXProgram: ...

def export(
    model: Module,
    args: tuple[Tensor, ...],
    f: str,
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    opset_version: int | None = None,
    dynamo: bool = True,
) -> ONNXProgram | None: ...
