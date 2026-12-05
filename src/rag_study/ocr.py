from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import PIL.Image


class OcrEngine(Protocol):
    def read_text(self, image: "PIL.Image.Image") -> str: ...
