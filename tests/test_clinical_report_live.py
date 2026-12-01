"""
tests/test_clinical_report.py
Live Verification Harness for Priority 3: Clinical Reports Anonymization.
Tests paragraph-aware chunking, known-PHI scrubbing, and file I/O against live Azure APIs.
"""

import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

from anonymizer.factory.factory import get_text_anonymizer
from anonymizer.report_anonymizer import ClinicalReportAnonymizer

load_dotenv()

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


def _run_provider_report_test(provider: str, modes: tuple[str, ...]) -> None:
    print("\n" + "=" * 70)
    print(f">>> LIVE CLINICAL REPORT TEST: {provider.upper()}")
    print("=" * 70)

    client = get_text_anonymizer(provider)
    # Use a 250-char limit to force multi-chunk splitting on this sample report
    anonymizer = ClinicalReportAnonymizer(
        text_anonymizer=client,
        max_chunk_chars=250,
    )
    known_phi = {"Jane Doe", "849201"}

    for mode in modes:
        print(f"\n--- [{provider.upper()}] Mode: {mode} ---")

        # 1. Test multi-chunk anonymize_text()
        result = anonymizer.anonymize_text(
            text=SAMPLE_REPORT,
            known_phi=known_phi,
            mode=mode,
        )

        print(f"Chunks Processed : {result.chunks_processed}")
        print(f"\nAFTER ({mode}):\n{result.anonymized_text}\n")

        assert result.chunks_processed > 1, "Expected report to be split into multiple chunks."
        assert "Jane Doe" not in result.anonymized_text, f"[{provider}] Patient name leaked in {mode}!"
        assert "849201" not in result.anonymized_text, f"[{provider}] MRN leaked in {mode}!"
        assert "05/14/1972" not in result.anonymized_text, f"[{provider}] DOB leaked in {mode}!"
        assert "No acute cardiopulmonary abnormality." in result.anonymized_text, "Clinical findings altered!"

        # 2. Test anonymize_file() end-to-end
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_file = Path(tmp_dir) / "raw_report.txt"
            out_file = Path(tmp_dir) / "anon_report.txt"
            in_file.write_text(SAMPLE_REPORT, encoding="utf-8")

            file_result = anonymizer.anonymize_file(
                input_path=in_file,
                output_path=out_file,
                known_phi=known_phi,
                mode=mode,
            )

            assert out_file.exists(), "Output file was not created."
            written_text = out_file.read_text(encoding="utf-8")
            assert written_text == file_result.anonymized_text
            assert "Jane Doe" not in written_text
            assert "849201" not in written_text
            print(f"[+] File I/O verified ({len(written_text)} chars written).")

    print(f"\n[+] {provider.upper()} CLINICAL REPORT TEST PASSED.")

    print("\n" + "=" * 70)
    print(">>> ALL LIVE CLINICAL REPORT TESTS COMPLETE")
    print("=" * 70)

def test_clinical_report_live() -> None:
    provider : str = os.getenv("TEXT_ANONYMIZER_PROVIDER","")
    match provider:
        case "text_analytics" :
            # 1. Test Azure AI Language (Text Analytics PII - domain_filter="phi")
            if os.getenv("AZURE_LANGUAGE_ENDPOINT") and os.getenv("AZURE_LANGUAGE_KEY"):
                _run_provider_report_test(provider, modes=("REDACT",))
            else:
                print("\n[SKIP] text_analytics: AZURE_LANGUAGE_ENDPOINT or AZURE_LANGUAGE_KEY not set in .env")
        case "deid" :
            # 2. Test Azure Health Data Services De-identification
            if os.getenv("AZURE_HEALTH_DEIDENTIFICATION_ENDPOINT"):
                _run_provider_report_test("deid", modes=("REDACT", "SURROGATE"))
            else:
                print("\n[SKIP] deid: AZURE_HEALTH_DEIDENTIFICATION_ENDPOINT not set in .env")
        case _ :
            print("\nNo Azure providers configured in .env!")


if __name__ == "__main__":
    # Clear the console
    os.system('cls' if os.name=='nt' else 'clear')
    test_clinical_report_live()