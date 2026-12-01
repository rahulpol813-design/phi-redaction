"""
anonymizer/stages/burned_in_pixel_stage.py
Priority 4: Burned-In Pixel PHI Redaction Stage using pluggable IOcrEngine.
"""

import re
import numpy as np
from PIL import Image
from pydicom import Dataset
from pydicom.uid import ExplicitVRLittleEndian


from ..models.anonymizationcontext import AnonymizationContext
from ..interface.i_anonymizer_stage import IAnonymizerStage
from ..interface.i_ocr import IOcrEngine, OcrWord
from ..interface.i_text_anonymizer import ITextAnonymizer


class BurnedInPixelStage(IAnonymizerStage):
    """Detects and masks burned-in PHI text inside DICOM pixel data."""

    _HIGH_RISK_MODALITIES: set[str] = {"US", "SC", "XA", "CR", "DX", "OT"}

    # Common burned-in overlay patterns (dates, MRN/ID labels, numeric IDs)
    _PHI_REGEX_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$"),  # MM/DD/YYYY or DD-MM-YY
        re.compile(r"^\d{4}[/-]\d{1,2}[/-]\d{1,2}$"),  # YYYY-MM-DD
        re.compile(r"^(MRN|DOB|ID|PID|ACC|PT)[:#]?$", re.IGNORECASE),
        re.compile(r"^\d{6,}$"),  # 6+ digit numeric IDs / MRNs
    )

    def __init__(
        self,
        ocr_engine: IOcrEngine,
        text_anonymizer: ITextAnonymizer | None = None,
        force_ocr: bool = False,
        fill_value: int = 0,
        box_padding: int = 4,
    ) -> None:
        self._ocr_engine = ocr_engine
        self._text_anonymizer = text_anonymizer
        self._force_ocr = force_ocr
        self._fill_value = fill_value
        self._box_padding = box_padding

    def process(self, ds: Dataset, context: AnonymizationContext) -> Dataset:
        """Scans eligible DICOM pixel frames for burned-in PHI and masks them."""
        if not self._should_scan_pixels(ds):
            return ds

        pixel_array = ds.pixel_array.copy()
        is_multiframe = self._is_multiframe(ds, pixel_array)
        redacted_any = False

        if is_multiframe:
            for idx in range(pixel_array.shape[0]):
                frame_changed = self._redact_frame(pixel_array[idx], context)
                redacted_any = redacted_any or frame_changed
        else:
            redacted_any = self._redact_frame(pixel_array, context)

        if redacted_any:
            ds.PixelData = pixel_array.tobytes()
            # Ensure TransferSyntaxUID reflects uncompressed pixel bytes
            if hasattr(ds, "file_meta") and ds.file_meta:
                ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds.BurnedInAnnotation = "NO"
        self._stamp_compliance(ds, context)
        return ds

    def _should_scan_pixels(self, ds: Dataset) -> bool:
        """Fast-path guard to skip clean modalities unless force_ocr is enabled."""
        if "PixelData" not in ds:
            return False

        if self._force_ocr:
            return True

        burned_in = str(getattr(ds, "BurnedInAnnotation", "")).strip().upper()
        if burned_in == "YES":
            return True

        modality = str(getattr(ds, "Modality", "")).strip().upper()
        return modality in self._HIGH_RISK_MODALITIES

    def _is_multiframe(self, ds: Dataset, pixel_array: np.ndarray) -> bool:
        """Distinguishes multi-frame stacks from single-frame RGB/grayscale images."""
        num_frames = int(getattr(ds, "NumberOfFrames", 1))
        if num_frames > 1:
            return True
        if pixel_array.ndim == 4:
            return True
        if pixel_array.ndim == 3 and pixel_array.shape[-1] not in (3, 4):
            return True
        return False

    def _redact_frame(
        self, frame: np.ndarray, context: AnonymizationContext
    ) -> bool:
        """Runs OCR on a single frame and masks detected PHI boxes in-place."""
        pil_img = self._frame_to_pil(frame)
        words = self._ocr_engine.extract_words(pil_img)
        if not words:
            return False

        boxes = self._find_phi_boxes(
            words=words,
            context=context,
            img_width=pil_img.width,
            img_height=pil_img.height,
        )
        if not boxes:
            return False

        self._mask_boxes(frame, boxes)
        return True

    def _frame_to_pil(self, frame: np.ndarray) -> Image.Image:
        """
        Normalizes a temporary copy of a 12/16-bit frame to 8-bit uint8 for OCR.
        The original pixel array is never altered here, preserving diagnostic depth.
        """
        if frame.dtype == np.uint8:
            img_array = frame
        else:
            frame_float = frame.astype(np.float32)
            min_val = float(frame_float.min())
            max_val = float(frame_float.max())
            if max_val > min_val:
                scaled = (frame_float - min_val) / (max_val - min_val) * 255.0
                img_array = scaled.astype(np.uint8)
            else:
                img_array = np.zeros(frame.shape, dtype=np.uint8)

        return Image.fromarray(img_array)

    def _find_phi_boxes(
        self,
        words: list[OcrWord],
        context: AnonymizationContext,
        img_width: int,
        img_height: int,
    ) -> list[tuple[int, int, int, int]]:
        """Identifies bounding boxes for words matching known PHI, regexes, or NLP."""
        known_lower = {term.lower() for term in context.known_phi_terms if term}
        nlp_flagged_tokens = self._detect_nlp_phi_tokens(words, context.text_deid_mode)

        boxes: list[tuple[int, int, int, int]] = []
        for word in words:
            if self._is_phi_word(word.text, known_lower, nlp_flagged_tokens):
                x1 = max(0, word.left - self._box_padding)
                y1 = max(0, word.top - self._box_padding)
                x2 = min(img_width, word.left + word.width + self._box_padding)
                y2 = min(img_height, word.top + word.height + self._box_padding)
                boxes.append((x1, y1, x2, y2))

        return boxes

    def _is_phi_word(
        self,
        text: str,
        known_lower: set[str],
        nlp_flagged_tokens: set[str],
    ) -> bool:
        """Checks a single OCR token against deterministic rules and NLP output."""
        cleaned = text.strip(".,:;()[]{}").lower()
        if not cleaned:
            return False

        if cleaned in known_lower or cleaned in nlp_flagged_tokens:
            return True

        for term in known_lower:
            if len(term) >= 3 and term in cleaned:
                return True

        return any(pattern.match(cleaned) for pattern in self._PHI_REGEX_PATTERNS)

    def _detect_nlp_phi_tokens(
        self, words: list[OcrWord], mode: str
    ) -> set[str]:
        """Optionally runs TextAnonymizer over the joined OCR text to flag unknown PHI."""
        if not self._text_anonymizer or not words:
            return set()

        joined_text = " ".join(w.text for w in words)
        redacted_text = self._text_anonymizer.anonymize(joined_text, mode=mode)

        original_tokens = {w.text.strip(".,:;()[]{}").lower() for w in words}
        remaining_tokens = {
            tok.strip(".,:;()[]{}").lower() for tok in redacted_text.split()
        }
        # Any token removed or replaced by the anonymizer is treated as PHI
        return original_tokens - remaining_tokens

    def _mask_boxes(
        self,
        frame: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
    ) -> None:
        """Fills each (x1, y1, x2, y2) bounding box in-place with fill_value."""
        for x1, y1, x2, y2 in boxes:
            frame[y1:y2, x1:x2] = self._fill_value

    def _stamp_compliance(
        self, ds: Dataset, context: AnonymizationContext
    ) -> None:
        """Records pixel redaction in DICOM DeidentificationMethod."""
        method_tag = "PixelOCR-Redaction"
        if method_tag not in context.methods_applied:
            context.methods_applied.append(method_tag)
        ds.DeidentificationMethod = " | ".join(context.methods_applied)