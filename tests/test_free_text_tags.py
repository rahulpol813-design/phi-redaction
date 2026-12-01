"""
tests/test_free_text_tags.py
Standalone Verification Harness for Priority 2: Free-Text DICOM Tags Anonymization.
Uses a MockTextAnonymizer so you can verify redaction, VR truncation, and caching offline.
"""

from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, UID

from anonymizer.interface.i_anonymizer_stage import AnonymizationContext
from anonymizer.uid_mapper import UidMapper
from anonymizer.concrete.azure_deid import ITextAnonymizer
from anonymizer.stages.free_text_tags import FreeTextDicomTagStage


class MockTextAnonymizer(ITextAnonymizer):
    """Offline mock simulating Azure Health Data Services De-identification."""

    def __init__(self) -> None:
        self.call_count: int = 0

    def anonymize(self, text: str, mode: str = "REDACT") -> str:
        self.call_count += 1
        if mode.upper() == "REDACT":
            return (
                text.replace("Jane Doe", "[patient]")
                .replace("Dr. Marcus Vance", "[doctor]")
                .replace("St. Jude Medical Center", "[hospital]")
                .replace("MRN-849201", "[id]")
            )
        elif mode.upper() == "SURROGATE":
            return (
                text.replace("Jane Doe", "Sarah Miller")
                .replace("Dr. Marcus Vance", "Dr. Alex Rivera")
                .replace("St. Jude Medical Center", "Mercy General Hospital")
                .replace("MRN-849201", "MRN-000111")
            )
        raise ValueError(f"Unsupported mode: {mode}")


def _build_slice_with_free_text(instance_number: int, long_study_desc: bool = False) -> FileDataset:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = UID(f"1.2.840.113619.2.55.3.2831.100.1.{instance_number}")
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(f"slice_{instance_number}.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)

    if long_study_desc:
        # LO VR allows max 64 chars; replacement will push this past 64 chars to test truncation
        ds.StudyDescription = "CT Chest w/ Contrast for Jane Doe ordered by Dr. Marcus Vance"
    else:
        ds.StudyDescription = "CT Chest for Jane Doe"

    ds.SeriesDescription = "Axial 1.25mm - Dr. Marcus Vance"
    ds.PatientComments = "Patient Jane Doe (MRN-849201) scanned at St. Jude Medical Center."
    ds.ImageComments = ""  # Empty tag should be skipped
    ds.ProtocolName = "ROUTINE_CHEST_CT"  # Clean clinical tag should remain intact

    return ds


def test_free_text_dicom_tags():
    print("=" * 70)
    print(">>> PRIORITY 2 VERIFICATION: FREE-TEXT DICOM TAGS ANONYMIZATION")
    print("=" * 70)

    mock_client = MockTextAnonymizer()
    stage = FreeTextDicomTagStage(text_anonymizer=mock_client)
    context = AnonymizationContext(
        uidmapper=UidMapper(),
        patient_alias="ANONYMOUS",
        patient_id_alias="ANON_001",
        text_deid_mode="REDACT",
    )

    slice_1 = _build_slice_with_free_text(1)
    slice_2 = _build_slice_with_free_text(2)

    # 1. Process Slice 1 (Cache Misses)
    print("\n[Step 1] Processing Slice 1 (populates cache)...")
    anon_1 = stage.process(slice_1, context)

    assert anon_1.StudyDescription == "CT Chest for [patient]", f"Unexpected: {anon_1.StudyDescription}"
    assert anon_1.SeriesDescription == "Axial 1.25mm - [doctor]", f"Unexpected: {anon_1.SeriesDescription}"
    assert "[patient]" in anon_1.PatientComments and "[hospital]" in anon_1.PatientComments
    assert "Jane Doe" not in anon_1.PatientComments
    assert anon_1.ProtocolName == "ROUTINE_CHEST_CT", "Clean clinical utility tag was altered!"
    assert anon_1.ImageComments == "", "Empty tag should remain empty."

    calls_after_slice_1 = mock_client.call_count
    print(f"    -> API calls after Slice 1: {calls_after_slice_1} (Expected: 4 non-empty tags)")
    assert calls_after_slice_1 == 4, f"Expected 4 API calls, got {calls_after_slice_1}"

    # 2. Process Slice 2 (Identical tags -> 100% Cache Hits)
    print("\n[Step 2] Processing Slice 2 (verifying multi-slice cache hits & no PHI leak)...")
    anon_2 = stage.process(slice_2, context)

    assert anon_2.StudyDescription == "CT Chest for [patient]", "PHI leaked on Slice 2 (cache hit)!"
    assert anon_2.SeriesDescription == "Axial 1.25mm - [doctor]", "PHI leaked on Slice 2 (cache hit)!"
    assert "Jane Doe" not in anon_2.PatientComments, "PHI leaked in PatientComments on Slice 2!"
    assert mock_client.call_count == calls_after_slice_1, (
        f"Cache miss on identical Slice 2! Total calls: {mock_client.call_count}"
    )
    print(f"    -> API calls after Slice 2: {mock_client.call_count} (0 new calls — cache working!)")

    # 3. Verify Compliance Stamping on Both Slices
    print("\n[Step 3] Verifying compliance markers on both slices...")
    assert anon_1.DeidentificationMethod == "AzureDeID-Text-REDACT"
    assert anon_2.DeidentificationMethod == "AzureDeID-Text-REDACT"

    # 4. Verify DICOM VR Length Truncation (LO max = 64 chars)
    print("\n[Step 4] Verifying DICOM VR length truncation (LO <= 64 chars)...")
    long_slice = _build_slice_with_free_text(3, long_study_desc=True)
    context_surrogate = AnonymizationContext(
        uidmapper=UidMapper(),
        text_deid_mode="SURROGATE",
    )
    anon_long = stage.process(long_slice, context_surrogate)
    assert len(anon_long.StudyDescription) <= 64, (
        f"LO VR exceeded 64 chars: {len(anon_long.StudyDescription)}"
    )
    print(f"    -> Truncated StudyDescription ({len(anon_long.StudyDescription)} chars): {anon_long.StudyDescription}")

    print("\n" + "=" * 70)
    print(">>> ALL TESTS PASSED: Priority 2 (Free-Text DICOM Tags) is verified.")
    print("=" * 70)


if __name__ == "__main__":
    test_free_text_dicom_tags()