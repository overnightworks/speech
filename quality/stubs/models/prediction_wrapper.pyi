from models.frame_mn.Frame_MN_wrapper import FrameMNWrapper
from torch import Tensor, nn

RESOURCES_FOLDER: str

class PredictionsWrapper(nn.Module):
    def __init__(
        self,
        base_model: FrameMNWrapper,
        checkpoint: str | None = None,
        *,
        embed_dim: int = 768,
    ) -> None: ...
    def __call__(self, x: Tensor) -> tuple[Tensor, Tensor]: ...
    def mel_forward(self, x: Tensor) -> Tensor: ...
