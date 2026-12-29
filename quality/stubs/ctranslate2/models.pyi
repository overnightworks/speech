from . import StorageView

class Whisper:
    @property
    def is_multilingual(self) -> bool: ...
    def detect_language(
        self, features: StorageView
    ) -> list[list[tuple[str, float]]]: ...
