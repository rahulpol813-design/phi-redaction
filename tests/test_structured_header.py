
"""
tests/test_structured_header.py
Standalone Verification Harness for Priority 1: Structured DICOM Header Anonymization.
"""

from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, UID

from anonymizer.interface.i_anonymizer_stage import AnonymizationContext
from anonymizer.uid_mapper import UidMapper
from anonymizer.stages.structured_header import StructuredHeaderStage


def _build_synthetic_slice(
    study_uid: str,
    series_uid: str,
    sop_uid: str,
    frame_uid: str,
    instance_number: int,
) -> FileDataset:
    """Creates an in-memory DICOM slice populated with direct PHI, technical tags, and a private tag."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = UID(sop_uid)
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(f"slice_{instance_number}.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)

    # Direct Identifiers (Replace)
    ds.PatientName = "Doe^Jane"
    ds.PatientID = "MRN-849201"

    # Zero-Out Tags (Z)
    ds.PatientBirthDate = "19720514"
    ds.ReferringPhysicianName = "Vance^Marcus"
    ds.AccessionNumber = "ACC-994821"
    ds.StudyID = "STUDY-42"
    ds.StudyDate = "20260412"
    ds.SeriesDate = "20260412"
    ds.AcquisitionDate = "20260412"
    ds.ContentDate = "20260412"

    # Remove Tags (X)
    ds.PatientAddress = "742 Evergreen Terrace"
    ds.PatientTelephoneNumbers = "555-0199"
    ds.OtherPatientIDs = "OLD-MRN-112"
    ds.InstitutionName = "St. Jude Medical Center"
    ds.InstitutionAddress = "100 Hospital Way"
    ds.OperatorsName = "Tech^Alex"
    ds.PerformingPhysicianName = "Smith^Elena"
    ds.StationName = "CT_SCANNER_03"

    # UIDs (Consistent Remapping)
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = sop_uid
    ds.FrameOfReferenceUID = frame_uid

    # Technical / Clinical Utility Tags (Must Preserve)
    ds.Modality = "CT"
    ds.Rows = 512
    ds.Columns = 512
    ds.SliceThickness = "1.25"
    ds.InstanceNumber = instance_number

    # Private Tag (Must Remove)
    ds.add_new((0x0009, 0x1001), "LO", "VendorSecretHospitalID")

    return ds


def test_structured_header_anonymization():
    print("=" * 70)
    print(">>> PRIORITY 1 VERIFICATION: STRUCTURED DICOM HEADER ANONYMIZATION")
    print("=" * 70)

    orig_study_uid = "1.2.840.113619.2.55.3.2831.100"
    orig_series_uid = "1.2.840.113619.2.55.3.2831.100.1"
    orig_frame_uid = "1.2.840.113619.2.55.3.2831.100.99"
    orig_sop_1 = "1.2.840.113619.2.55.3.2831.100.1.1"
    orig_sop_2 = "1.2.840.113619.2.55.3.2831.100.1.2"

    slice_1 = _build_synthetic_slice(orig_study_uid, orig_series_uid, orig_sop_1, orig_frame_uid, 1)
    slice_2 = _build_synthetic_slice(orig_study_uid, orig_series_uid, orig_sop_2, orig_frame_uid, 2)

    context = AnonymizationContext(
        uidmapper=UidMapper(),
        patient_alias="ANONYMOUS",
        patient_id_alias="ANON_001",
    )
    stage = StructuredHeaderStage()

    print("\n[Step 1] Processing 2 slices from the same study through StructuredHeaderStage...")
    anon_1 = stage.process(slice_1, context)
    anon_2 = stage.process(slice_2, context)

    # 1. Verify Direct PHI Replacement
    print("[Step 2] Verifying PatientName and PatientID replacement...")
    for ds in (anon_1, anon_2):
        assert ds.PatientName == "ANONYMOUS", f"Unexpected PatientName: {ds.PatientName}"
        assert ds.PatientID == "ANON_001", f"Unexpected PatientID: {ds.PatientID}"

    # 2. Verify Zero-Out Tags (Z)
    print("[Step 3] Verifying Zero-Out (Z) tags are cleared...")
    for tag in StructuredHeaderStage.ZERO_OUT_TAGS:
        assert getattr(anon_1, tag) == "", f"Tag {tag} was not zeroed out."

    # 3. Verify Removed Tags (X) and Private Tags
    print("[Step 4] Verifying Removed (X) tags and Private tags are deleted...")
    for tag in StructuredHeaderStage.REMOVE_TAGS:
        assert tag not in anon_1, f"Tag {tag} was not removed."
    assert (0x0009, 0x1001) not in anon_1, "Private tag (0009,1001) was not removed."

    # 4. Verify Consistent UID Remapping & File Meta Sync
    print("[Step 5] Verifying consistent UID remapping across slices...")
    assert anon_1.StudyInstanceUID != orig_study_uid, "StudyInstanceUID was not remapped."
    assert anon_1.StudyInstanceUID == anon_2.StudyInstanceUID, "StudyInstanceUID mismatch across slices!"
    assert anon_1.SeriesInstanceUID == anon_2.SeriesInstanceUID, "SeriesInstanceUID mismatch across slices!"
    assert anon_1.FrameOfReferenceUID == anon_2.FrameOfReferenceUID, "FrameOfReferenceUID mismatch across slices!"
    assert anon_1.SOPInstanceUID != anon_2.SOPInstanceUID, "Distinct slices received identical SOPInstanceUID!"
    assert anon_1.file_meta.MediaStorageSOPInstanceUID == anon_1.SOPInstanceUID, "file_meta UID out of sync on slice 1."
    assert anon_2.file_meta.MediaStorageSOPInstanceUID == anon_2.SOPInstanceUID, "file_meta UID out of sync on slice 2."

    # 5. Verify Technical Utility Preserved
    print("[Step 6] Verifying clinical/imaging technical tags are preserved...")
    assert anon_1.Modality == "CT"
    assert anon_1.Rows == 512 and anon_1.Columns == 512
    assert float(anon_1.SliceThickness) == 1.25

    # 6. Verify Compliance Stamps
    print("[Step 7] Verifying DICOM compliance markers...")
    assert anon_1.PatientIdentityRemoved == "YES"
    assert anon_1.DeidentificationMethod == "PS3.15-Structured"

    print("\n" + "=" * 70)
    print(">>> ALL TESTS PASSED: Priority 1 (Structured DICOM Header) is verified.")
    print("=" * 70)


if __name__ == "__main__":
    test_structured_header_anonymization()