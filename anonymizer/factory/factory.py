"""
anonymizer/factory/factory.py
Environment-driven factory for instantiating text anonymizers, OCR engines,
and the full 3-stage DicomAnonymizationPipeline.
"""

import os
from dotenv import load_dotenv

from ..interface.i_text_anonymizer import ITextAnonymizer
from ..interface.i_ocr import IOcrEngine

from ..concrete.azure_deid import AzureDeidClient
from ..concrete.azure_text_analytics import AzureTextAnalyticsClient
from ..concrete.tesseract_ocr_engine import TesseractOcrEngine
from ..concrete.azure_vision_ocr_engine import AzureVisionOcrEngine

from ..pipeline import DicomAnonymizationPipeline

from ..stages.structured_header import StructuredHeaderStage
from ..stages.free_text_tags import FreeTextDicomTagStage
from ..stages.burned_in_pixel_stage import BurnedInPixelStage

load_dotenv()


def get_text_anonymizer(
    provider: str | None = None,
    endpoint: str | None = None,
    apikey: str | None = None,
) -> ITextAnonymizer:
    """Returns a configured ITextAnonymizer ('deid' or 'text_analytics')."""
    resolved_provider = (provider or os.getenv("TEXT_PROVIDER", "deid")).lower()

    if resolved_provider == "deid":
        resolved_endpoint = endpoint or os.getenv("AZURE_DEID_ENDPOINT", "")
        if not resolved_endpoint:
            raise ValueError("AZURE_DEID_ENDPOINT is required for the 'deid' provider.")
        return AzureDeidClient(endpoint=resolved_endpoint)

    elif resolved_provider == "text_analytics":
        resolved_endpoint = endpoint or os.getenv("AZURE_LANGUAGE_ENDPOINT", "")
        resolved_key = apikey or os.getenv("AZURE_LANGUAGE_KEY", "")
        if not resolved_endpoint or not resolved_key:
            raise ValueError(
                "AZURE_LANGUAGE_ENDPOINT and AZURE_LANGUAGE_KEY are required for 'text_analytics'."
            )
        return AzureTextAnalyticsClient(
            endpoint=resolved_endpoint,
            api_key=resolved_key,
        )

    raise ValueError(f"Unsupported text anonymizer provider: '{resolved_provider}'")


def get_ocr_engine(
    provider: str | None = None,
    endpoint: str | None = None,
    apikey: str | None = None,
    cmd: str | None = None,
    min_conf: float = 0.30,
) -> IOcrEngine:
    """Returns a configured IOcrEngine ('tesseract' or 'azure_vision')."""
    resolved_provider = (provider or os.getenv("OCR_PROVIDER", "tesseract")).lower()

    match resolved_provider:
        case "tesseract":
            resolved_cmd = cmd or os.getenv("TESSERACT_CMD") or None
            return TesseractOcrEngine(tesseract_cmd=resolved_cmd)

        case "azure_vision":
            resolved_endpoint = endpoint or os.getenv("AZURE_VISION_ENDPOINT", "")
            resolved_key = apikey or os.getenv("AZURE_VISION_KEY", "")
            if not resolved_endpoint or not resolved_key:
                raise ValueError(
                    "AZURE_VISION_ENDPOINT and AZURE_VISION_KEY are required for 'azure_vision'."
                )
            return AzureVisionOcrEngine(
                endpoint=resolved_endpoint,
                key=resolved_key,
                min_conf=min_conf,
            )

        case _:
            raise ValueError(f"Unsupported OCR provider: '{resolved_provider}'")


def build_default_pipeline(
    text_provider: str | None = None,
    ocr_provider: str | None = None,
    force_ocr: bool = False,
) -> DicomAnonymizationPipeline:
    """Builds the full 3-stage DICOM anonymization pipeline from .env settings."""
    text_anonymizer = get_text_anonymizer(provider=text_provider)
    ocr_engine = get_ocr_engine(provider=ocr_provider)

    stages = [
        StructuredHeaderStage(),
        FreeTextDicomTagStage(text_anonymizer=text_anonymizer),
        BurnedInPixelStage(ocr_engine=ocr_engine, force_ocr=force_ocr),
    ]
    return DicomAnonymizationPipeline(stages=stages)