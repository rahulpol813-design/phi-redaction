from dataclasses import dataclass, field
from ..uid_mapper import UidMapper

@dataclass
class AnonymizationContext:
    uidmapper: UidMapper
    patient_alias: str = field(default="ANONYMOUS")
    patient_id_alias: str = field(default="ANON_001")
    methods_applied: list[str] = field(default_factory=list)  # <-- remove trailing comma here
    text_deid_mode: str = "REDACT"
    known_phi_terms: set[str] = field(default_factory=set)