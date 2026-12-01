
import re

def scrub_known_phi(text: str, known_terms: set[str] | None = None) -> str:
    """Case-insensitive word-boundary scrub for any known PHI missed by ML."""
    if not known_terms:
        return text

    # Sort longest-first so full names match before individual tokens
    sorted_terms = sorted(known_terms, key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted_terms) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub("[REDACTED]", text)