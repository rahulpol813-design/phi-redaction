"""
tests/test_azure_live.py
Live Integration Test for both Azure AI Language (Text Analytics) and
Azure Health Data Services De-identification via FreeTextDicomTagStage.
"""

import os
from dotenv import load_dotenv
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, UID

from anonymizer.interface.i_anonymizer_stage import AnonymizationContext
from anonymizer.uid_mapper import UidMapper
from anonymizer.factory.factory import get_text_anonymizer
from anonymizer.stages.free_text_tags import FreeTextDicomTagStage

load_dotenv()


def _build_live_test_slice() -> FileDataset:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = UID("1.2.840.113619.2.55.3.2831.900.1.1")
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("live_test.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.StudyDescription = "CT Chest for Jane Doe"
    ds.SeriesDescription = "Axial 1.25mm - Dr. Marcus Vance"
    ds.PatientComments = (
        "Patient Jane Doe (MRN: 849201, DOB: 05/14/1972) scanned at "
        "St. Jude Medical Center on 04/12/2026 for persistent chest pain."
    )
    #ds.ProtocolName = "ROUTINE_CHEST_CT"
    return ds


def _run_provider_test(provider: str, modes: tuple[str, ...], endpoint : str, apikey : str = "") -> None:
    print("\n" + "=" * 70)
    print(f">>> TESTING PROVIDER: {provider.upper()}")
    print("=" * 70)

    client = get_text_anonymizer(
        provider, 
        endpoint,
        apikey)
    stage = FreeTextDicomTagStage(text_anonymizer=client)

    for mode in modes:
        ds = _build_live_test_slice()
        context = AnonymizationContext(
            uidmapper=UidMapper(),
            text_deid_mode=mode,
            known_phi_terms={"Jane Doe", "Jane", "Doe", "849201"},
        )

        print(f"\n--- [{provider.upper()}] Mode: {mode} ---")
        print(f"BEFORE StudyDescription : {ds.StudyDescription}")
        print(f"BEFORE PatientComments  : {ds.PatientComments}")

        anon_ds = stage.process(ds, context)

        print(f"AFTER  StudyDescription : {anon_ds.StudyDescription}")
        print(f"AFTER  SeriesDescription: {anon_ds.SeriesDescription}")
        print(f"AFTER  PatientComments  : {anon_ds.PatientComments}")
        #print(f"AFTER  ProtocolName     : {anon_ds.ProtocolName}")
        print(f"Compliance Stamp        : {anon_ds.DeidentificationMethod}")

        assert "Jane Doe" not in anon_ds.PatientComments, f"[{provider}] Patient name leaked in {mode}!"
        #assert "849201" not in anon_ds.PatientComments, f"[{provider}] MRN leaked in {mode}!"

    print(f"\n[+] {provider.upper()} PASSED.")

    print("\n" + "=" * 70)
    print(">>> LIVE AZURE TESTS COMPLETE")
    print("=" * 70)


def run_all_live_tests() -> None:
    provider : str = os.getenv("TEXT_ANONYMIZER_PROVIDER","")

    match provider:
        case "text_analytics" :
            # 1. Test Azure AI Language (Text Analytics PII - domain_filter="phi")
            if os.getenv("AZURE_LANGUAGE_ENDPOINT") and os.getenv("AZURE_LANGUAGE_KEY"):
                _run_provider_test(provider, 
                                   modes=("REDACT",), 
                                   endpoint=os.getenv("AZURE_LANGUAGE_ENDPOINT", ""), 
                                   apikey=os.getenv("AZURE_LANGUAGE_KEY",""))
            else:
                print("\n[SKIP] text_analytics: AZURE_LANGUAGE_ENDPOINT or AZURE_LANGUAGE_KEY not set in .env")
        case "deid" :
            # 2. Test Azure Health Data Services De-identification
            if os.getenv("AZURE_HEALTH_DEIDENTIFICATION_ENDPOINT"):
                _run_provider_test("deid", 
                                   modes=("REDACT", "SURROGATE"),
                                   endpoint=os.getenv("AZURE_HEALTH_DEIDENTIFICATION_ENDPOINT",""),)
            else:
                print("\n[SKIP] deid: AZURE_HEALTH_DEIDENTIFICATION_ENDPOINT not set in .env")
        case _ :
            print("\nNo Azure providers configured in .env!")
    
if __name__ == "__main__":
    # Clear the console
    os.system('cls' if os.name=='nt' else 'clear')
    run_all_live_tests()