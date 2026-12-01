from pathlib import Path
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import AzureError
from azure.ai.textanalytics import TextAnalyticsClient , PiiEntityDomain
from ..interface.i_text_anonymizer import ITextAnonymizer


class AzureTextAnalyticsClient(ITextAnonymizer) :
    _ta_client : TextAnalyticsClient
    def __init__(self, endpoint: str, api_key: str) -> None:
        if not endpoint or not api_key:
                    raise ValueError("Azure Text Analytics Redacting endpoint or api_key not found.")
        self._ta_client = TextAnalyticsClient(endpoint=endpoint, credential=AzureKeyCredential(api_key))

    def anonymize(self, text: str, mode: str = "REDACT") -> str:

        if not text or not text.strip():
                    return text

        if mode.upper() != "REDACT":
                    raise ValueError("NotImplementedError, Invalid Mode. Use 'REDACT'.")

        try :
            response = self._ta_client.recognize_pii_entities(documents=[text], 
                                                              domain_filter= PiiEntityDomain.PROTECTED_HEALTH_INFORMATION)

            if response and response.__len__() > 0 :
                doc = response[0]
                if doc.is_error :
                    error = getattr(doc, "error", None)
                    message = getattr(error, "message", "Unknown Text Analytics error")
                    raise RuntimeError(f"Azure Text Analytics error: {message}")
                return self._replace_entities_with_categories(text,doc.entities)
        except AzureError as ex :
            print(ex)
            raise RuntimeError(f"Text Analytics Error : {ex}")

        return text

    def _replace_entities_with_categories(self, text: str, entities) -> str:
        """
        Replaces detected PHI spans with '[Category]' placeholders.
        Sorting by offset descending prevents earlier replacements from
        shifting the character indices of remaining spans.
        """
        redacted = text
        for entity in sorted(entities, key=lambda e: e.offset, reverse=True):
            start = entity.offset
            end = entity.offset + entity.length
            redacted = f"{redacted[:start]}[{entity.category}]{redacted[end:]}"
        return redacted
        
        
        