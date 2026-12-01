import re
from pydicom.dataset import Dataset
from ..interface.i_anonymizer_stage import IAnonymizerStage 
from ..models.anonymizationcontext import AnonymizationContext


class StructuredHeaderStage(IAnonymizerStage):
    """Priority 1: DICOM PS3.15 structured metadata scrubbing and consistent UID remapping."""

    ZERO_OUT_TAGS: set[str] = {
        "PatientBirthDate",
        "ReferringPhysicianName",
        "AccessionNumber",
        "StudyID",
        "StudyDate",
        "SeriesDate",
        "AcquisitionDate",
        "ContentDate",
    }

    REMOVE_TAGS: set[str] = {
        "PatientAddress",
        "PatientTelephoneNumbers",
        "OtherPatientIDs",
        "InstitutionName",
        "InstitutionAddress",
        "OperatorsName",
        "PerformingPhysicianName",
        "StationName",
    }

    UID_TAGS: set[str] = {
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "FrameOfReferenceUID",
    }

    def process(self, ds: Dataset, context: AnonymizationContext) -> Dataset:
        self._scrub_direct_phi(ds, context)
        self._remap_uids(ds, context)
        self._stamp_compliance(ds, context)
        return ds

    def _scrub_direct_phi(self, ds: Dataset, context: AnonymizationContext) -> None:
        ds.PatientName = context.patient_alias
        ds.PatientID = context.patient_id_alias

        for tag in self.ZERO_OUT_TAGS:
            if tag in ds:
                setattr(ds, tag, "")

        for tag in self.REMOVE_TAGS:
            if tag in ds:
                del ds[tag]

        ds.remove_private_tags()

    def _remap_uids(self, ds: Dataset, context: AnonymizationContext) -> None:
        for tag in self.UID_TAGS:
            if tag in ds and getattr(ds, tag):
                new_uid = context.uidmapper.get_or_create(str(getattr(ds, tag)))
                setattr(ds, tag, new_uid)

        if hasattr(ds, "file_meta") and "SOPInstanceUID" in ds:
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID

    def _stamp_compliance(self, ds: Dataset, context: AnonymizationContext) -> None:
        ds.PatientIdentityRemoved = "YES"
        method_tag = "PS3.15-Structured"
        if method_tag not in context.methods_applied:
            context.methods_applied.append(method_tag)
        ds.DeidentificationMethod = " | ".join(context.methods_applied)

    def _harvest_known_phi(self, ds: Dataset, context: AnonymizationContext) -> None:
        """
        Extracts known patient/physician identifiers from the DICOM header
        before they are wiped, so downstream stages can deterministically scrub them.
        """
        phi_source_tags = (
            "PatientName",
            "PatientID",
            "AccessionNumber",
            "ReferringPhysicianName",
            "PerformingPhysicianName",
        )
        for tag in phi_source_tags:
            if tag not in ds:
                continue
            raw = str(getattr(ds, tag)).strip()
            if not raw:
                continue

            # Add the full normalized value (e.g. "Doe^Jane" -> "Doe Jane")
            normalized = re.sub(r"[\^,]+", " ", raw).strip()
            if len(normalized) >= 3:
                context.known_phi_terms.add(normalized)

            # Add individual tokens (e.g. "Jane", "Doe", "849201")
            for token in re.split(r"[\^\s,;:/-]+", raw):
                token = token.strip()
                if len(token) >= 3:
                    context.known_phi_terms.add(token)