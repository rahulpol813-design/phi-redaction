"""
tests/test_burned_in_pixel_live.py
Live Verification Harness for Priority 4: Burned-In Pixel PHI Redaction.
Generates a synthetic Ultrasound DICOM with burned-in PHI text, runs
BurnedInPixelStage with local Tesseract OCR, and verifies PHI is masked
while diagnostic anatomy pixels remain intact.
"""

import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import UID, ExplicitVRLittleEndian, UltrasoundImageStorage, CTImageStorage

from anonymizer.models.anonymizationcontext import AnonymizationContext
from anonymizer.uid_mapper import UidMapper
from anonymizer.factory.factory import get_ocr_engine
from anonymizer.stages.burned_in_pixel_stage import BurnedInPixelStage

load_dotenv()

ARTIFACTS_DIR = Path(__file__).resolve().parent / "_artifacts"


def _load_font(size: int = 26) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Loads a crisp TrueType font on Windows, falling back to Pillow's sized default."""
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _create_synthetic_ultrasound_image(width: int = 640, height: int = 480) -> np.ndarray:
    """
    Renders a synthetic 8-bit grayscale ultrasound frame containing:
      - Top header overlay with burned-in PHI (Name, MRN, DOB)
      - Bottom-left non-PHI technical annotation ("DEPTH 12cm")
      - Center bright ellipse simulating diagnostic anatomy
    """
    img = Image.new("L", (width, height), color=15)
    draw = ImageDraw.Draw(img)
    font = _load_font(size=26)

    # Burned-in PHI in the top banner (white text on dark background)
    draw.text((20, 18), "PATIENT: Jane Doe", fill=255, font=font)
    draw.text((20, 56), "MRN: 849201   DOB: 05/14/1972", fill=255, font=font)

    # Synthetic diagnostic anatomy in the center (must NOT be masked)
    draw.ellipse((220, 170, 420, 350), fill=140, outline=210, width=3)

    # Non-PHI technical label (must NOT be masked)
    draw.text((20, 420), "DEPTH 12cm", fill=230, font=font)

    return np.array(img, dtype=np.uint8)


def _build_synthetic_dicom(
    pixel_array: np.ndarray,
    modality: str = "US",
    burned_in: str = "YES",
) -> FileDataset:
    """Wraps a 2D uint8 numpy array into a valid uncompressed pydicom FileDataset."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = (
        UltrasoundImageStorage if modality == "US" else CTImageStorage
    )
    file_meta.MediaStorageSOPInstanceUID = UID("1.2.840.113619.2.55.3.2831.904.1.1")
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("synthetic_burned_in.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = modality
    ds.BurnedInAnnotation = burned_in
    ds.Rows, ds.Columns = pixel_array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = pixel_array.tobytes()
    return ds


def run_burned_in_pixel_live_test() -> None:
    provider = os.getenv("OCR_PROVIDER","")
    endpoint = os.getenv("AZURE_LANGUAGE_ENDPOINT", "")
    key = os.getenv("AZURE_LANGUAGE_KEY", "")

    print("=" * 70)
    print(f">>> PRIORITY 4 LIVE VERIFICATION: BURNED-IN PIXEL PHI ({provider})")
    print("=" * 70)

    # 1. Initialize OCR Engine via factory
    tesseract_cmd = os.getenv("TESSERACT_CMD") or None
    ocr_engine = get_ocr_engine(provider, endpoint=endpoint, apikey=key, cmd=tesseract_cmd)
    stage = BurnedInPixelStage(ocr_engine=ocr_engine, box_padding=6)

    # 2. Build synthetic Ultrasound DICOM with burned-in PHI
    raw_pixels = _create_synthetic_ultrasound_image()
    ds = _build_synthetic_dicom(raw_pixels, modality="US", burned_in="YES")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    before_png = ARTIFACTS_DIR / "pixel_before.png"
    after_png = ARTIFACTS_DIR / "pixel_after.png"
    out_dcm = ARTIFACTS_DIR / "pixel_anonymized.dcm"

    Image.fromarray(raw_pixels).save(before_png)

    # Verify Tesseract actually sees the PHI BEFORE redaction
    pre_words = [w.text for w in ocr_engine.extract_words(Image.fromarray(raw_pixels))]
    pre_text = " ".join(pre_words)
    print(f"\n[Step 1] OCR BEFORE redaction : {pre_text}")
    assert "Jane" in pre_text or "Doe" in pre_text, "Pre-check failed: Tesseract did not read patient name."
    assert "849201" in pre_text, "Pre-check failed: Tesseract did not read MRN."

    # 3. Run BurnedInPixelStage
    context = AnonymizationContext(
        uidmapper=UidMapper(),
        known_phi_terms={"Jane", "Doe", "Jane Doe", "849201"},
    )
    anon_ds = stage.process(ds, context)

    # Save anonymized DICOM and reload to verify serialization integrity
    anon_ds.save_as(out_dcm)
    reloaded_ds = pydicom.dcmread(out_dcm)
    anon_pixels = reloaded_ds.pixel_array
    Image.fromarray(anon_pixels).save(after_png)

    # 4. Re-run OCR AFTER redaction to confirm zero PHI survives
    post_words = [w.text for w in ocr_engine.extract_words(Image.fromarray(anon_pixels))]
    post_text = " ".join(post_words)
    print(f"[Step 2] OCR AFTER redaction  : {post_text}")
    print(f"[Step 3] BurnedInAnnotation   : {reloaded_ds.BurnedInAnnotation}")
    print(f"[Step 4] DeidentificationTag  : {reloaded_ds.DeidentificationMethod}")

    for leaked_term in ("Jane", "Doe", "849201", "05/14/1972"):
        assert leaked_term.lower() not in post_text.lower(), (
            f"PHI leaked in anonymized pixel data: '{leaked_term}' found in '{post_text}'"
        )

    assert reloaded_ds.BurnedInAnnotation == "NO", "BurnedInAnnotation was not updated to 'NO'."
    assert "PixelOCR-Redaction" in reloaded_ds.DeidentificationMethod

    # 5. Verify diagnostic anatomy center region was NOT destroyed
    center_pixel_val = int(anon_pixels[260, 320])
    assert center_pixel_val == 140, f"Anatomy pixel was altered! Expected 140, got {center_pixel_val}"
    print(f"[Step 5] Anatomy pixel intact : center(320, 260) == {center_pixel_val}")

    # 6. Verify fast-path skips clean CT scans when force_ocr=False
    clean_ct = _build_synthetic_dicom(raw_pixels, modality="CT", burned_in="NO")
    ct_context = AnonymizationContext(uidmapper=UidMapper(), known_phi_terms={"Jane", "Doe"})
    skipped_ct = stage.process(clean_ct, ct_context)
    assert np.array_equal(skipped_ct.pixel_array, raw_pixels), "Clean CT should have been skipped."
    print("[Step 6] Fast-path guard verified: clean CT (BurnedInAnnotation=NO) skipped.")

    print(f"\n[+] Visual artifacts saved to: {ARTIFACTS_DIR}")
    print(f"    - Before: {before_png.name}")
    print(f"    - After : {after_png.name}")
    print("\n" + "=" * 70)
    print(">>> ALL PIXEL REDACTION TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    # Clear the console
    os.system('cls' if os.name=='nt' else 'clear')

    run_burned_in_pixel_live_test()