"""
tests/test_clinical_report.py
Standalone Verification Harness for Priority 3: Clinical Reports Anonymization.
Tests paragraph-aware chunking, known-PHI scrubbing, and file I/O offline.
"""

from pathlib import Path
import tempfile

from anonymizer.concrete.azure_deid import ITextAnonymizer
from anonymizer.report_anonymizer import ClinicalReportAnonymizer


class MockReportAnonymizer(ITextAnonymizer):
    """Offline mock simulating Azure De-ID / Text Analytics for clinical reports."""

    def __init__(self) -> None:
        self.call_count: int = 0

    def anonymize(self, text: str, mode: str = "REDACT") -> str:
        self.call_count += 1
        # Intentionally leave "849201" unredacted to verify the known_phi safety net catches it
        return (
            text.replace("Jane Doe", "[patient]")
            .replace("Dr. Marcus Vance", "[doctor]")
            .replace("St. Jude Medical Center", "[hospital]")
            .replace("05/14/1972", "[date]")
        )


SAMPLE_REPORT = """RADIOLOGY REPORT - CT CHEST WITH CONTRAST

Patient: Jane Doe (DOB: 05/14/1972, MRN: 849201)
Ordering Physician: Dr. Marcus Vance
Facility: St. Jude Medical Center

CLINICAL HISTORY:
Patient Jane Doe presents with persistent chest pain and shortness of breath.

FINDINGS:
Lungs are clear without focal consolidation, pleural effusion, or pneumothorax.
Heart size is normal. No acute aortic dissection or pulmonary embolism identified.

IMPRESSION:
1. No acute cardiopulmonary abnormality.
2. Follow-up with Dr. Marcus Vance as clinically indicated."""


def test_clinical_report_anonymization():
    print("=" * 70)
    print(">>> PRIORITY 3 VERIFICATION: CLINICAL REPORT ANONYMIZATION")
    print("=" * 70)

    mock_client = MockReportAnonymizer()
    # Use a small chunk limit (220 chars) to force multi-chunk splitting
    anonymizer = ClinicalReportAnonymizer(
        text_anonymizer=mock_client,
        max_chunk_chars=220,
    )
    known_phi = {"Jane Doe", "849201"}

    # 1. Test multi-chunk text anonymization + known_phi safety net
    print("\n[Step 1] Testing multi-chunk anonymize_text() with known_phi safety net...")
    result = anonymizer.anonymize_text(
        text=SAMPLE_REPORT,
        known_phi=known_phi,
        mode="REDACT",
    )

    print(f"    -> Chunks processed: {result.chunks_processed}")
    assert result.chunks_processed > 1, "Expected report to be split into multiple chunks."
    assert mock_client.call_count == result.chunks_processed

    # Verify ML redactions
    assert "Jane Doe" not in result.anonymized_text, "Patient name leaked!"
    assert "Dr. Marcus Vance" not in result.anonymized_text, "Physician name leaked!"
    assert "St. Jude Medical Center" not in result.anonymized_text, "Hospital name leaked!"
    assert "05/14/1972" not in result.anonymized_text, "DOB leaked!"

    # Verify known_phi safety net caught MRN missed by the mock
    assert "849201" not in result.anonymized_text, "MRN leaked (known_phi safety net failed)!"

    # Verify clinical findings remain intact
    assert "No acute cardiopulmonary abnormality." in result.anonymized_text

    # 2. Test file-to-file anonymization (UTF-8)
    print("\n[Step 2] Testing anonymize_file() end-to-end...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_file = Path(tmp_dir) / "raw_report.txt"
        out_file = Path(tmp_dir) / "anon_report.txt"
        in_file.write_text(SAMPLE_REPORT, encoding="utf-8")

        file_result = anonymizer.anonymize_file(
            input_path=in_file,
            output_path=out_file,
            known_phi=known_phi,
            mode="REDACT",
        )

        assert out_file.exists(), "Output file was not created."
        written_text = out_file.read_text(encoding="utf-8")
        assert written_text == file_result.anonymized_text
        assert "Jane Doe" not in written_text
        assert "849201" not in written_text
        print(f"    -> Output written cleanly ({len(written_text)} chars).")

    print("\n" + "=" * 70)
    print(">>> ALL TESTS PASSED: Priority 3 (Clinical Reports) is verified.")
    print("=" * 70)


if __name__ == "__main__":
    test_clinical_report_anonymization()