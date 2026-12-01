from dataclasses import dataclass

@dataclass
class ReportResult:
    anonymized_text : str
    chunks_processed: int
    mode: str