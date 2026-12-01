"""
tests/test_pipeline_live.py
End-to-End Live Integration Test for DicomAnonymizationPipeline.
Generates a 2-slice synthetic Ultrasound study containing:
  - Priority 1: Structured Header PHI + Study/Series/SOP UIDs
  - Priority 2: Free-Text DICOM Tag PHI (StudyDescription, ImageComments)
  - Priority 4: Burned-In Pixel PHI (Name, MRN, DOB) + Diagnostic Anatomy

Runs pipeline.process_study_dir() and verifies all 3 stages + study-level
UID consistency in a single pass.
"""

import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, UltrasoundImageStorage, UID

from anonymizer.factory.factory import build_default_pipeline, get_ocr_engine

load_dotenv()

ARTIFACTS_ROOT = Path(__file__).resolve().parent / "_artifacts" / "pipeline_e2e"
INPUT_STUDY_DIR = ARTIFACTS_ROOT / "input_study"
OUTPUT_STUDY_DIR = ARTIFACTS_ROOT / "output_study"


def _load_font(size: int = 26) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _create_burned_in_frame(slice_num: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Creates a synthetic 8-bit US frame with burned-in PHI and intact anatomy."""
    img = Image.new("L", (width, height), color=15)
    draw = ImageDraw.Draw(img)
    font = _load_font(size=26)

    # Burned-in PHI header
    draw.text((20, 18), "PATIENT: Jane Doe", fill=255, font=font)
    draw.text((20, 56), "MRN: 849201   DOB: 05/14/1972", fill=255, font=font)

    # Synthetic diagnostic anatomy (must remain untouched)
    draw.ellipse((220, 170, 420, 350), fill=140, outline=210, width=3)

    # Non-PHI technical annotation
    draw.text((20, 420), f"DEPTH 12cm  SLICE {slice_num}", fill=230, font=font)

    return np.array(img, dtype=np.uint8)


def _write_synthetic_slice(
    filepath: Path,
    study_uid: str,
    series_uid: str,
    sop_uid: str,
    slice_num: int,
) -> None:
    """Writes a synthetic DICOM slice with Header, Free-Text, and Pixel PHI."""
    pixel_array = _create_burned_in_frame(slice_num=slice_num)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = UltrasoundImageStorage
    file_meta.MediaStorageSOPInstanceUID = UID(sop_uid)
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(filepath), {}, file_meta=file_meta, preamble=b"\0" * 128)

    # Priority 1: Structured Header PHI & UIDs
    ds.PatientName = "Doe^Jane"
    ds.PatientID = "849201"
    ds.PatientBirthDate = "19720514"
    ds.InstitutionName = "St. Mary General Hospital"
    ds.ReferringPhysicianName = "Smith^John"
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = UltrasoundImageStorage

    # Priority 2: Free-Text DICOM Tags with embedded PHI
    ds.StudyDescription = "Pelvic US for Jane Doe (MRN 849201), ref Dr. John Smith"
    ds.ImageComments = "Follow-up scan for Jane Doe, DOB 05/14/1972."

    # Priority 4: Pixel Data & Burned-In Annotation Flag
    ds.Modality = "US"
    ds.BurnedInAnnotation = "YES"
    ds.Rows, ds.Columns = pixel_array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = pixel_array.tobytes()

    filepath.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(filepath)


def run_pipeline_e2e_test() -> None:
    print("=" * 72)
    print(">>> END-TO-END LIVE VERIFICATION: DICOM ANONYMIZATION PIPELINE")
    print("=" * 72)

    # 1. Prepare clean temporary study folders
    if ARTIFACTS_ROOT.exists():
        shutil.rmtree(ARTIFACTS_ROOT)

    orig_study_uid = "1.2.840.113619.2.55.3.2831.100.1"
    orig_series_uid = "1.2.840.113619.2.55.3.2831.100.1.1"
    orig_sop_1 = "1.2.840.113619.2.55.3.2831.100.1.1.1"
    orig_sop_2 = "1.2.840.113619.2.55.3.2831.100.1.1.2"

    _write_synthetic_slice(
        INPUT_STUDY_DIR / "series_01" / "slice_01.dcm",
        orig_study_uid, orig_series_uid, orig_sop_1, slice_num=1,
    )
    _write_synthetic_slice(
        INPUT_STUDY_DIR / "series_01" / "slice_02.dcm",
        orig_study_uid, orig_series_uid, orig_sop_2, slice_num=2,
    )
    print(f"\n[Step 1] Created 2-slice synthetic study at: {INPUT_STUDY_DIR}")

    # 2. Build and execute the full 3-stage pipeline from .env
    pipeline = build_default_pipeline()
    processed_count = pipeline.process_study_dir(
        input_dir=INPUT_STUDY_DIR,
        output_dir=OUTPUT_STUDY_DIR,
        text_deid_mode="REDACT",
    )
    assert processed_count == 2, f"Expected 2 processed slices, got {processed_count}"
    print(f"[+] Processed {processed_count} DICOM slices successfully.")

    # 3. Reload anonymized slices from disk
    anon_1 = pydicom.dcmread(OUTPUT_STUDY_DIR / "series_01" / "slice_01.dcm")
    anon_2 = pydicom.dcmread(OUTPUT_STUDY_DIR / "series_01" / "slice_02.dcm")

    # --- Verify Priority 1: Structured Headers & UID Consistency ---
    print("\n[Step 3] Verifying Priority 1 (Structured Headers & UIDs)...")
    for idx, ds in enumerate((anon_1, anon_2), start=1):
        assert "Jane" not in str(ds.get("PatientName", "")), f"Slice {idx}: PatientName leaked."
        assert "849201" not in str(ds.get("PatientID", "")), f"Slice {idx}: PatientID leaked."
        assert "19720514" not in str(ds.get("PatientBirthDate", "")), f"Slice {idx}: DOB leaked."
        assert ds.StudyInstanceUID != orig_study_uid, f"Slice {idx}: StudyInstanceUID not remapped."
        assert ds.SeriesInstanceUID != orig_series_uid, f"Slice {idx}: SeriesInstanceUID not remapped."

    assert anon_1.StudyInstanceUID == anon_2.StudyInstanceUID, "StudyInstanceUID mismatch across slices!"
    assert anon_1.SeriesInstanceUID == anon_2.SeriesInstanceUID, "SeriesInstanceUID mismatch across slices!"
    assert anon_1.SOPInstanceUID != anon_2.SOPInstanceUID, "SOPInstanceUIDs should remain distinct!"
    print(f"[+] Remapped StudyUID  : {anon_1.StudyInstanceUID} (identical across both slices)")
    print(f"[+] Remapped SeriesUID : {anon_1.SeriesInstanceUID} (identical across both slices)")

    # --- Verify Priority 2: Free-Text DICOM Tags ---
    print("\n[Step 4] Verifying Priority 2 (Free-Text DICOM Tags)...")
    print(f"    StudyDescription : {anon_1.StudyDescription}")
    print(f"    ImageComments    : {anon_1.ImageComments}")
    for tag_val in (str(anon_1.StudyDescription), str(anon_1.ImageComments)):
        for phi in ("Jane", "Doe", "849201", "Smith", "05/14/1972"):
            assert phi.lower() not in tag_val.lower(), f"Free-text PHI leaked: '{phi}' in '{tag_val}'"
    print("[+] Free-text tags scrubbed cleanly (and cached across slice 2).")

    # --- Verify Priority 4: Burned-In Pixel PHI ---
    print("\n[Step 5] Verifying Priority 4 (Burned-In Pixel PHI)...")
    ocr_engine = get_ocr_engine(provider=ocr_provider)
    anon_pixels_1 = anon_1.pixel_array
    Image.fromarray(anon_pixels_1).save(ARTIFACTS_ROOT / "slice_01_after.png")

    post_ocr_text = " ".join(
        w.text for w in ocr_engine.extract_words(Image.fromarray(anon_pixels_1))
    )
    print(f"    Post-redaction OCR : {post_ocr_text}")
    for phi in ("Jane", "Doe", "849201", "05/14/1972"):
        assert phi.lower() not in post_ocr_text.lower(), f"Pixel PHI leaked: '{phi}' in '{post_ocr_text}'"

    assert anon_1.BurnedInAnnotation == "NO", "BurnedInAnnotation was not set to 'NO'."
    assert int(anon_pixels_1[260, 320]) == 140, "Diagnostic anatomy center pixel was altered!"
    print(f"[+] BurnedInAnnotation : {anon_1.BurnedInAnnotation}")
    print(f"[+] DeidMethod Stamp   : {anon_1.DeidentificationMethod}")
    print(f"[+] Anatomy Pixel      : center(320, 260) == {int(anon_pixels_1[260, 320])}")

    print("\n" + "=" * 72)
    print(">>> ALL END-TO-END PIPELINE TESTS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    # Clear the console
    os.system('cls' if os.name=='nt' else 'clear')
    run_pipeline_e2e_test()