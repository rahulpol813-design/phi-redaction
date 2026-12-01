from ..interface.i_ocr import IOcrEngine , OcrWord
from pytesseract import pytesseract
from pytesseract import Output
from PIL import Image, ImageDraw


class TesseractOcrEngine(IOcrEngine):
    _min_confidence : float
    def __init__(self, tesseract_cmd: str | None = None, min_confidence: float = 30.0):
        self._min_confidence = min_confidence
        if tesseract_cmd :
            pytesseract.tesseract_cmd = tesseract_cmd

    def extract_words(self, image: Image.Image) -> list[OcrWord]:
        data = pytesseract.image_to_data(image, output_type=Output.DICT)
        words: list[OcrWord] = []

        for i in range(len(data["text"])):
            text = (data["text"][i] or "").strip()
            if not text:
                continue

            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                continue

            if conf < self._min_confidence:
                continue

            words.append(
                OcrWord(
                    text=text,
                    left=int(data["left"][i]),
                    top=int(data["top"][i]),
                    width=int(data["width"][i]),
                    height=int(data["height"][i]),
                    confidence=conf,
                )
            )

        return words


    def redact_words(
        self,
        image: Image.Image,
        words: list[OcrWord],
        padding: int = 3,
        fill_color: int | tuple[int, int, int] = 0,
    ) -> Image.Image:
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

    
