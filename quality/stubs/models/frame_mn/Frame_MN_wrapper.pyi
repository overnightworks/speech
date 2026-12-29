from torch import nn

class FrameMNWrapper(nn.Module):
    def __init__(self, width_mult: float = 1.0) -> None: ...
