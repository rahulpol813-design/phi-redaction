"""
anonymizer/pipeline.py
Study-aware DICOM Anonymization Pipeline Orchestrator.
Chains StructuredHeaderStage -> FreeTextDicomTagStage -> BurnedInPixelStage
while sharing a single AnonymizationContext (UID mapping + text cache + known PHI)
across all slices in a study.
"""

from pathlib import Path
import pydicom
from pydicom import Dataset

from .interface.i_anonymizer_stage import IAnonymizerStage
from .models.anonymizationcontext import AnonymizationContext
from .uid_mapper import UidMapper


class DicomAnonymizationPipeline:
    """Executes an ordered sequence of DICOM anonymization stages."""

    def __init__(self, stages: list[IAnonymizerStage]) -> None:
        if not stages:
            raise ValueError("Pipeline requires at least one anonymization stage.")
        self._stages = stages

    def process_dataset(
        self,
        ds: Dataset,
        context: AnonymizationContext,
    ) -> Dataset:
        """Runs all configured stages sequentially on an in-memory pydicom Dataset."""
        for stage in self._stages:
            ds = stage.process(ds, context)
        return ds

    def process_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        context: AnonymizationContext,
    ) -> Dataset:
        """Reads a DICOM file, anonymizes it through all stages, and saves the output."""
        in_path = Path(input_path)
        out_path = Path(output_path)

        ds = pydicom.dcmread(in_path)
        anon_ds = self.process_dataset(ds, context)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        anon_ds.save_as(out_path)
        return anon_ds

    def process_study_dir(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        text_deid_mode: str = "REDACT",
    ) -> int:
        """
        Anonymizes all .dcm files under input_dir using one shared AnonymizationContext.
        Guarantees consistent remapped Study/Series UIDs and 100% free-text cache reuse
        across all slices in the study.
        """
        in_root = Path(input_dir)
        out_root = Path(output_dir)

        if not in_root.is_dir():
            raise FileNotFoundError(f"Input study directory not found: {in_root}")

        # One shared context per study preserves UID consistency & free-text cache
        context = AnonymizationContext(
            uidmapper=UidMapper(),
            text_deid_mode=text_deid_mode,
        )

        processed_count = 0
        for dcm_path in sorted(in_root.rglob("*.dcm")):
            relative_path = dcm_path.relative_to(in_root)
            target_path = out_root / relative_path
            self.process_file(dcm_path, target_path, context)
            processed_count += 1

        return processed_count