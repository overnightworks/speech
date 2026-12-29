from typing import Self

from torch import Tensor

class Module:
    def eval(self) -> Self: ...
    def state_dict(self) -> dict[str, Tensor]: ...
