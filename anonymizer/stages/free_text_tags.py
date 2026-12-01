import re
from pydicom import Dataset
from ..interface.i_anonymizer_stage import IAnonymizerStage
from ..interface.i_text_anonymizer import ITextAnonymizer
from ..models.anonymizationcontext import AnonymizationContext
from ..util import scrub_known_phi

class FreeTextDicomTagStage(IAnonymizerStage):
    _text_anonymizer: ITextAnonymizer
    _text_cache: dict[str, str]
    _FREE_TEXT_TAGS: set[str]

    def __init__(self, text_anonymizer: ITextAnonymizer) -> None:
        self._text_anonymizer = text_anonymizer
        self._text_cache: dict[str, str] = {}
        self._FREE_TEXT_TAGS = {
            "StudyDescription",
            "SeriesDescription",
            "PatientComments",
            "ImageComments",
            "AdditionalPatientHistory",
            "ReasonForStudy",
            "ProtocolName",
        }

    def process(self, ds: Dataset, context: AnonymizationContext) -> Dataset:
        # 1. Collect all non-empty free-text tags in deterministic order (critical for cache hits)
        lines: list[str] = []
        active_tags: set[str] = set()

        for tag in sorted(self._FREE_TEXT_TAGS):
            if tag in ds:
                raw_val = str(getattr(ds, tag)).strip()
                if raw_val:
                    # Flatten embedded newlines so each tag stays on exactly one line
                    clean_val = raw_val.replace("\r\n", " ").replace("\n", " ")
                    lines.append(f"{tag}: {clean_val}")
                    active_tags.add(tag)

        # 2. Send all tags together in a single contextual block
        if lines:
            combined_block = "\n".join(lines)
            mode = context.text_deid_mode
            cache_key = f"{mode}:{combined_block}"

            if cache_key not in self._text_cache:
                self._text_cache[cache_key] = self._text_anonymizer.anonymize(
                    combined_block, mode
                )
                print(f"added to cache : {mode} ({len(lines)} tags batched)")

            anon_block = self._text_cache[cache_key]

            # 3. Parse each anonymized line back into its DICOM tag
            for line in anon_block.splitlines():
                if ":" not in line:
                    continue
                tag, anon_val = line.split(":", 1)
                tag = tag.strip()
                anon_val = anon_val.strip()

                if tag in active_tags:
                    scrubbed_val = scrub_known_phi(anon_val, context.known_phi_terms)
                    vr = ds[tag].VR
                    ds[tag].value = self._truncate_to_vr(scrubbed_val, vr)

        self._stamp_compliance(ds, context)
        return ds

    def _truncate_to_vr(self, value: str, vr: str) -> str:
        dicom_vr_limits = {"SH": 16, "LO": 64, "ST": 1024, "LT": 10240}
        if vr in dicom_vr_limits:
            return value[: dicom_vr_limits[vr]]
        return value

    def _stamp_compliance(self, ds: Dataset, context: AnonymizationContext) -> None:
        method_tag = f"AzureDeID-Text-{context.text_deid_mode}"
        if method_tag not in context.methods_applied:
            context.methods_applied.append(method_tag)
        ds.DeidentificationMethod = " | ".join(context.methods_applied)
