import re
from pathlib import Path
from .models.reportresult import ReportResult
from .concrete.azure_deid import ITextAnonymizer
from .util import scrub_known_phi


class ClinicalReportAnonymizer:
    _max_chunk_chars : int = 5120
    _text_anonymizer:ITextAnonymizer
    
    def __init__(self, text_anonymizer: ITextAnonymizer, max_chunk_chars: int = 4500) -> None:
        self._max_chunk_chars = max_chunk_chars
        self._text_anonymizer = text_anonymizer
    
    def _chunk_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
        chunks: list[str] = []
        current_chunk = ""

        for para in paragraphs:
            # If a single paragraph exceeds the limit, split it by sentence boundaries
            if len(para) > self._max_chunk_chars:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sentence in sentences:
                    if len(sentence) > self._max_chunk_chars:
                        # Hard-slice only if a single sentence has no punctuation
                        if current_chunk:
                            chunks.append(current_chunk)
                            current_chunk = ""
                        for i in range(0, len(sentence), self._max_chunk_chars):
                            chunks.append(sentence[i : i + self._max_chunk_chars])
                    elif not current_chunk:
                        current_chunk = sentence
                    elif len(current_chunk) + 1 + len(sentence) <= self._max_chunk_chars:
                        current_chunk += " " + sentence
                    else:
                        chunks.append(current_chunk)
                        current_chunk = sentence
            elif not current_chunk:
                current_chunk = para
            elif len(current_chunk) + 2 + len(para) <= self._max_chunk_chars:
                current_chunk += "\n\n" + para
            else:
                chunks.append(current_chunk)
                current_chunk = para

        if current_chunk:
            chunks.append(current_chunk)

        return chunks
    
    def anonymize_text(self, text: str, known_phi: set[str] | None = None, mode: str = "REDACT") -> ReportResult:
        report = ReportResult(
            anonymized_text="",
            chunks_processed=0,
            mode=mode) 
        
        if not text :
            return report

        anon_chunks = []
        for chunk in self._chunk_text(text=text):
            result = self._text_anonymizer.anonymize(chunk, mode=mode)
            anon_chunks.append(result)
            report.anonymized_text = "\n\n".join(anon_chunks)
            report.chunks_processed+=1
        
        report.anonymized_text = scrub_known_phi(text=report.anonymized_text, known_terms=known_phi or set())
        return report

    def anonymize_file(self, input_path: str | Path, output_path: str | Path, known_phi: set[str], mode: str = "REDACT") -> ReportResult:
        report = ReportResult(
                    anonymized_text="",
                    chunks_processed=0,
                    mode=mode) 

        if not input_path or not output_path :
            return report
                
        text = Path(input_path).read_text(encoding="utf-8")
        if not text :
            return report

        result = self.anonymize_text(text=text, known_phi=known_phi, mode=mode)
        Path(output_path).write_text(result.anonymized_text, encoding="utf-8")
        return result
