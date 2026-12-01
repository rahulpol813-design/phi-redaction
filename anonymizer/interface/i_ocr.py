from abc import ABC , abstractmethod
from PIL import Image
from ..models.ocrword import OcrWord

class IOcrEngine(ABC):
    @abstractmethod
    def extract_words(self, image: Image.Image) -> list[OcrWord]: 
        pass
    @abstractmethod
    def redact_words(self, image: Image.Image, words: list[OcrWord], padding: int = 3, fill_color: int | tuple[int, int, int] = 0) -> Image.Image:
        pass