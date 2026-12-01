import io

from anonymizer.models.ocrword import OcrWord

from ..interface.i_ocr import IOcrEngine

from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.core.credentials import AzureKeyCredential
from azure.ai.vision.imageanalysis.models import VisualFeatures
from PIL import Image, ImageDraw

class AzureVisionOcrEngine(IOcrEngine):
    _client: ImageAnalysisClient
    _min_confidence: float

    def __init__(self, endpoint: str, key : str, min_conf: float = 0.30) -> None:
        self._client = ImageAnalysisClient(endpoint=endpoint,credential=AzureKeyCredential(key))
        self._min_confidence = min_conf

    def _image_to_bytes(self, image: Image.Image) -> bytes:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    def extract_words(self, image: Image.Image) -> list[OcrWord]:
        image_bytes = self._image_to_bytes(image=image)
        result = self._client.analyze(image_data=image_bytes,visual_features=[VisualFeatures.READ])

        if not result.read or not result.read.blocks: return []

        words: list[OcrWord] = []

        for block in result.read.blocks:
            for line in block.lines :
                for word in line.words:
                    if word.confidence >= self._min_confidence:
                        left,top,width,height = self._polygon_to_bbox(word.bounding_polygon)
                        words.append(
                            OcrWord(
                                text=word.text,
                                left=left,
                                top=top,
                                width=width,
                                height=height,
                                confidence=word.confidence,
                            )
                        )

        return words

    def redact_words(self,image: Image.Image,words: list[OcrWord],padding: int = 3,fill_color: int | tuple[int, int, int] = 0,) -> Image.Image:
        # Copy so the original image isn't mutated in place
        redacted = image.copy()
        draw = ImageDraw.Draw(redacted)

        # Match fill_color format to image mode ("L" vs "RGB") if default 0 is used
        if fill_color == 0 and redacted.mode == "RGB":
            fill_color = (0, 0, 0)

        for word in words:
            x0 = max(0, word.left - padding)
            y0 = max(0, word.top - padding)
            x1 = min(redacted.width, word.left + word.width + padding)
            y1 = min(redacted.height, word.top + word.height + padding)

            draw.rectangle([x0, y0, x1, y1], fill=fill_color)

        return redacted
        
    def _polygon_to_bbox(self, polygon) -> tuple[int, int, int, int] :

        left = min(p.x for p in polygon)
        top = min(p.y for p in polygon)
        width = max(p.x for p in polygon) - left
        height = max(p.y for p in polygon) - top

        return left, top, width, height
