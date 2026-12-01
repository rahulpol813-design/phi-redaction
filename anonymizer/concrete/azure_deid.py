from azure.identity import DefaultAzureCredential
from azure.health.deidentification import DeidentificationClient
from azure.health.deidentification.models import (
    DeidentificationOperationType,
    DeidentificationContent,
)
from azure.core.exceptions import AzureError
from ..interface.i_text_anonymizer import ITextAnonymizer


class AzureDeidClient(ITextAnonymizer):
    def __init__(self, endpoint: str) -> None:
        if not endpoint:
            raise ValueError(
                "Azure De-ID endpoint not found. Set AZURE_HEALTH_DEIDENTIFICATION_ENDPOINT in .env "
                "or pass 'endpoint' to AzureDeidClient()."
            )
        self._deIdClient = DeidentificationClient(
            endpoint=endpoint,
            credential=DefaultAzureCredential(),
        )

    def anonymize(self, text: str, mode: str = "REDACT") -> str:
        if not text or not text.strip():
            return text

        op_type = {
            "REDACT": DeidentificationOperationType.REDACT,
            "SURROGATE": DeidentificationOperationType.SURROGATE,
        }

        if mode.upper() not in op_type:
            raise ValueError("Invalid Mode. Use 'REDACT' or 'SURROGATE'.")

        try:
            body = DeidentificationContent(
                input_text=text,
                operation_type=op_type[mode.upper()],
            )
            result = self._deIdClient.deidentify_text(body=body)

            return result.output_text or text
        except AzureError as ex:
            raise RuntimeError(f"Azure De-ID error: {ex}") from ex
