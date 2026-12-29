# What the service and the card holder call of CTranslate2.
import numpy as np
import numpy.typing as npt

def get_cuda_device_count() -> int: ...

class Device:
    cpu: Device
    cuda: Device

class StorageView:
    @staticmethod
    def from_array(array: npt.NDArray[np.generic]) -> StorageView: ...
    def to_device(self, device: Device) -> StorageView: ...
