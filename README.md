# 🏥 Modular DICOM PHI Anonymization Pipeline

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![DICOM PS3.15](https://img.shields.io/badge/Standard-DICOM%20PS3.15-brightgreen)](https://www.dicomstandard.org/)
[![HIPAA Safe Harbor](https://img.shields.io/badge/Compliance-HIPAA%20Safe%20Harbor-purple)](#%EF%B8%8F-compliance--security)
[![Architecture](https://img.shields.io/badge/Architecture-Clean%20OOP%20%7C%20Pluggable-orange)](#%EF%B8%8F-system-architecture-diagram-sad)

A production-grade, modular Python pipeline for de-identifying **Protected Health Information (PHI)** across DICOM medical imaging studies. Designed with clean Object-Oriented Programming (OOP) principles, it systematically scrubs **structured headers, free-text clinical tags, and burned-in pixel annotations** while preserving diagnostic image quality and multi-slice study integrity.

---

## 📑 Table of Contents
- [🏥 Modular DICOM PHI Anonymization Pipeline](#-modular-dicom-phi-anonymization-pipeline)
  - [📑 Table of Contents](#-table-of-contents)
  - [✨ Key Features \& Usage Advantages](#-key-features--usage-advantages)
  - [💰 Cost-Effectiveness \& Optimization](#-cost-effectiveness--optimization)
  - [🔌 APIs \& Tech Stack Used](#-apis--tech-stack-used)
  - [🏗️ System Architecture Diagram (SAD)](#️-system-architecture-diagram-sad)
  - [📐 High-Level Design \& Data Flow Diagram (HDD)](#-high-level-design--data-flow-diagram-hdd)
  - [📂 Project Structure](#-project-structure)
  - [🚀 Setup \& Installation](#-setup--installation)
    - [1. Prerequisites](#1-prerequisites)
    - [2. Clone \& Create Virtual Environment](#2-clone--create-virtual-environment)
    - [3. Install Dependencies](#3-install-dependencies)
  - [⚙️ Configuration (`.env`)](#️-configuration-env)
  - [💻 Usage Examples](#-usage-examples)
    - [Anonymize an Entire Multi-Slice Study Folder](#anonymize-an-entire-multi-slice-study-folder)
    - [Override Providers Programmatically](#override-providers-programmatically)
  - [🧪 Verification \& Live Testing](#-verification--live-testing)
  - [🛡️ Compliance \& Security](#️-compliance--security)

---

## ✨ Key Features & Usage Advantages

| Feature | Advantage |
| :--- | :--- |
| 🧩 **Pluggable OOP Architecture** | Swap NLP (`Azure De-ID` ↔ `Azure Text Analytics`) or OCR (`Tesseract` ↔ `Azure AI Vision`) providers via `.env` without changing a single line of business logic. |
| 🔗 **Study-Level Consistency** | Uses a shared `AnonymizationContext` per study so `StudyInstanceUID` and `SeriesInstanceUID` remap identically across all slices, keeping 3D reconstructions and PACS viewers intact. |
| 🛡️ **4-Priority Defense-in-Depth** | Covers Structured Headers, Free-Text Tags, Burned-In Pixels, and DICOM Compliance Stamping in one unified pass. |
| 🎯 **Deterministic Safety Net** | Harvests `PatientName` and `PatientID` from headers into `known_phi_terms` before scrubbing, guaranteeing that even if cloud NLP misses a short name, deterministic regex/token rules catch it. |
| 🩺 **Diagnostic Pixel Preservation** | Normalizes temporary 8-bit copies for OCR while masking only targeted PHI bounding boxes on the original 12/16-bit pixel array—leaving clinical anatomy untouched. |
| ⚡ **Smart Fast-Path Guards** | Automatically skips expensive OCR on clean modalities (e.g., CT/MR with `BurnedInAnnotation="NO"`) unless explicitly forced. |

---

## 💰 Cost-Effectiveness & Optimization

Medical imaging studies often contain **300 to 1,000+ slices** per scan. Naive cloud API calls on every slice can quickly become expensive. This pipeline is engineered to minimize cloud spend by **80%–95%**:

1. **📦 Study-Level Free-Text Caching:**
   - Identical tags (`StudyDescription`, `SeriesDescription`, `ImageComments`) repeat across hundreds of slices in a study.
   - `AnonymizationContext` caches anonymized strings per study—**only Slice 1 hits the cloud NLP API; Slices 2 through 1,000+ are resolved locally in memory ($0 cost).**
2. **⚡ Tag Batching:**
   - Multiple free-text tags on a single DICOM slice are batched into a single API request instead of making separate network calls per tag.
3. **🚦 Modality Fast-Path Guard:**
   - `BurnedInPixelStage` only triggers OCR on high-risk modalities (`US`, `SC`, `XA`, `CR`, `DX`, `OT`) or when `BurnedInAnnotation == "YES"`. Clean CT/MRI stacks bypass OCR completely.
4. **🔄 Hybrid Local/Cloud OCR:**
   - **Zero-Cost Local Mode:** Use `TesseractOcrEngine` for offline, air-gapped, or budget-conscious workloads ($0/image).
   - **High-Accuracy Cloud Mode:** Switch to `AzureVisionOcrEngine` only when dealing with complex, noisy, or low-contrast ultrasound/X-ray overlays.
5. **🧠 Zero Extra NLP Calls for Pixels:**
   - Because `StructuredHeaderStage` populates `known_phi_terms` upfront, `BurnedInPixelStage` masks patient names, MRNs, and dates deterministically without needing extra NLP API calls.

---

## 🔌 APIs & Tech Stack Used

| Layer | Technology / API | Purpose |
| :--- | :--- | :--- |
| **DICOM Processing** | `pydicom` + `pylibjpeg` | Reading, decompressing (JPEG/JPEG2000), modifying, and writing DICOM datasets. |
| **Cloud NLP (Option A)** | **Azure Health Data Services — De-identification API** | Healthcare-specialized PHI redaction & surrogate replacement (`REDACT` / `SURROGATE`). |
| **Cloud NLP (Option B)** | **Azure AI Language (Text Analytics PII)** | General-purpose PII/PHI entity detection and masking. |
| **Cloud OCR (Option A)** | **Azure AI Vision Read API (Image Analysis 4.0)** | High-accuracy cloud OCR with word-level bounding polygons. |
| **Local OCR (Option B)** | **Tesseract OCR (`pytesseract`)** | Free, offline, on-premise OCR engine for word-level bounding boxes. |
| **Image Manipulation** | `NumPy` + `Pillow (PIL)` | 12/16-bit frame normalization and in-place pixel bounding-box masking. |
| **Config Management** | `python-dotenv` | Environment-driven provider switching and secret management. |

---

## 🏗️ System Architecture Diagram (SAD)

The system follows a **Clean Layered Architecture** with strict dependency inversion—high-level pipeline stages depend only on abstract interfaces (`IAnonymizerStage`, `ITextAnonymizer`, `IOcrEngine`), wired together at runtime by `factory.py`.

```mermaid
flowchart TB
    subgraph Client["🖥️ Entrypoints & Tests"]
        CLI["Application / CLI / Batch Runner"]
        Tests["Live Integration Tests<br/>(test_pipeline_live.py)"]
    end

    subgraph FactoryLayer["🏭 Configuration & Factory Layer"]
        ENV[".env Configuration"]
        Factory["factory.py<br/>build_default_pipeline()"]
    end

    subgraph Core["⚙️ Core Orchestration & Shared State"]
        Pipeline["DicomAnonymizationPipeline<br/>process_study_dir() / process_file()"]
        Context["AnonymizationContext<br/>• UidMapper<br/>• known_phi_terms<br/>• text_cache<br/>• methods_applied"]
    end

    subgraph Stages["🔄 Processing Stages (IAnonymizerStage)"]
        S1["Stage 1: StructuredHeaderStage<br/>Header Scrubbing & UID Remapping"]
        S2["Stage 2: FreeTextDicomTagStage<br/>NLP + Deterministic Safety Net"]
        S3["Stage 3: BurnedInPixelStage<br/>OCR Detection + Pixel Masking"]
    end

    subgraph Interfaces["🔌 Abstract Interfaces"]
        IText["<<Interface>><br/>ITextAnonymizer"]
        IOcr["<<Interface>><br/>IOcrEngine"]
    end

    subgraph Providers["☁️ Cloud & Local Concrete Providers"]
        AzDeid["AzureDeidClient<br/>(Azure Health De-ID)"]
        AzLang["AzureTextAnalyticsClient<br/>(Azure AI Language)"]
        AzVis["AzureVisionOcrEngine<br/>(Azure AI Vision 4.0)"]
        Tess["TesseractOcrEngine<br/>(Local Tesseract Binary)"]
    end

    Client --> Factory
    ENV --> Factory
    Factory --> Pipeline
    Factory --> Providers

    Pipeline --> Context
    Pipeline --> S1 --> S2 --> S3
    S1 -.-> Context
    S2 -.-> Context
    S3 -.-> Context

    S2 --> IText
    S3 --> IOcr

    IText <|.. AzDeid
    IText <|.. AzLang
    IOcr <|.. AzVis
    IOcr <|.. Tess
```

---

## 📐 High-Level Design & Data Flow Diagram (HDD)

This diagram illustrates the **end-to-end execution lifecycle** of a multi-slice DICOM study passing through all four anonymization priorities.

```mermaid
sequenceDiagram
    autonumber
    actor User as 👩‍⚕️ User / PACS
    participant Pipe as ⚙️ Pipeline Orchestrator
    participant Ctx as 🧠 AnonymizationContext
    participant S1 as 1️⃣ StructuredHeaderStage
    participant S2 as 2️⃣ FreeTextDicomTagStage
    participant S3 as 3️⃣ BurnedInPixelStage
    participant Cloud as ☁️ Azure NLP / OCR

    User->>Pipe: process_study_dir(input_dir, output_dir)
    Pipe->>Ctx: Initialize 1 shared context per study

    loop For each *.dcm slice in study
        Pipe->>S1: process(ds, context)
        S1->>Ctx: Harvest PatientName & PatientID -> known_phi_terms
        S1->>Ctx: Remap Study/Series/SOP UIDs via UidMapper
        S1-->>Pipe: Scrubbed Headers Dataset

        Pipe->>S2: process(ds, context)
        S2->>Ctx: Check text_cache for free-text tags
        alt Cache Miss (Slice 1)
            S2->>Cloud: Batched NLP Redaction Request
            Cloud-->>S2: Redacted Strings
            S2->>S2: Apply known_phi_terms safety net
            S2->>Ctx: Store in text_cache
        else Cache Hit (Slices 2..N)
            Ctx-->>S2: Return cached redacted strings ($0 cost)
        end
        S2-->>Pipe: Scrubbed Free-Text Dataset

        Pipe->>S3: process(ds, context)
        alt High-Risk Modality OR BurnedInAnnotation == "YES"
            S3->>S3: Normalize temp 8-bit frame copy
            S3->>Cloud: Extract word bounding boxes (OCR)
            Cloud-->>S3: list[OcrWord]
            S3->>S3: Match known_phi_terms + PHI Regex
            S3->>S3: Mask boxes in-place on original pixel_array
        else Clean Modality (e.g., CT/MR)
            S3->>S3: Fast-Path Skip (0ms overhead)
        end
        S3->>S3: Stamp BurnedInAnnotation="NO" & DeidentificationMethod
        S3-->>Pipe: Fully Anonymized Dataset

        Pipe->>User: Save anonymized .dcm to output_dir
    end
```

---

## 📂 Project Structure

```text
phi-redaction/
├── .env                                    # Environment variables & API keys (git-ignored)
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation
├── anonymizer/
│   ├── pipeline.py                         # DicomAnonymizationPipeline orchestrator
│   ├── uid_mapper.py                       # Deterministic Study/Series/SOP UID remapper
│   ├── factory/
│   │   └── factory.py                      # Environment-driven DI factory
│   ├── interface/
│   │   ├── i_anonymizer_stage.py           # Base stage interface
│   │   ├── i_text_anonymizer.py            # NLP provider interface
│   │   └── i_ocr.py                        # OCR provider interface + shared redact_words()
│   ├── models/
│   │   ├── anonymizationcontext.py         # Shared study-level state container
│   │   └── ocrword.py                      # Standardized OCR word & bounding box dataclass
│   ├── concrete/
│   │   ├── azure_deid.py                   # Azure Health Data Services De-ID client
│   │   ├── azure_text_analytics.py         # Azure AI Language PII client
│   │   ├── azure_vision_ocr_engine.py      # Azure AI Vision Read API engine
│   │   └── tesseract_ocr_engine.py         # Local Tesseract OCR engine
│   └── stages/
│       ├── structured_header.py            # Priority 1: Header PHI & UID remapping
│       ├── free_text_tags.py               # Priority 2: Free-text DICOM tag redaction
│       └── burned_in_pixel_stage.py        # Priority 3 & 4: Pixel OCR masking & stamping
└── tests/
    ├── test_ocr_live.py                    # Live OCR verification across modalities
    ├── test_burned_in_pixel_live.py        # Priority 4 pixel redaction verification
    └── test_pipeline_live.py               # Full end-to-end multi-slice pipeline test
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- **Python 3.11+**
- **Tesseract OCR** *(only required if using `OCR_PROVIDER=tesseract`)*:
  - **Windows:** `winget install --id UB-Mannheim.TesseractOCR -e`
  - **macOS:** `brew install tesseract`
  - **Linux (Ubuntu/Debian):** `sudo apt-get install tesseract-ocr`

### 2. Clone & Create Virtual Environment
```bash
git clone <your-repo-url>
cd phi-redaction

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

<details>
<summary>📋 View core <code>requirements.txt</code> packages</summary>

```text
# Core DICOM & Config
pydicom>=2.4.0
python-dotenv>=1.0.0

# Pixel Processing & Local OCR
numpy>=1.26.0
Pillow>=10.0.0
pytesseract>=0.3.13

# Compressed DICOM Support (JPEG / JPEG 2000)
pylibjpeg>=2.0.0
pylibjpeg-libjpeg>=2.1.0
pylibjpeg-openjpeg>=2.2.0

# Azure Cloud Providers
azure-ai-textanalytics>=5.3.0
azure-health-deidentification>=1.0.0
azure-ai-vision-imageanalysis>=1.0.0
azure-identity>=1.15.0
```
</details>

---

## ⚙️ Configuration (`.env`)

Create a `.env` file in the project root. You can switch providers anytime without modifying code:

```ini
# ==========================================
# Provider Selection
# ==========================================
# Options: "deid" | "text_analytics"
TEXT_PROVIDER=deid

# Options: "tesseract" | "azure_vision"
OCR_PROVIDER=azure_vision

# ==========================================
# Azure Health De-Identification (if TEXT_PROVIDER=deid)
# ==========================================
AZURE_DEID_ENDPOINT=https://<your-deid-service>.api.deid.azure.com

# ==========================================
# Azure AI Language (if TEXT_PROVIDER=text_analytics)
# ==========================================
AZURE_LANGUAGE_ENDPOINT=https://<your-language-resource>.cognitiveservices.azure.com/
AZURE_LANGUAGE_KEY=<your-language-api-key>

# ==========================================
# Azure AI Vision (if OCR_PROVIDER=azure_vision)
# ==========================================
AZURE_VISION_ENDPOINT=https://<your-vision-resource>.cognitiveservices.azure.com/
AZURE_VISION_KEY=<your-vision-api-key>

# ==========================================
# Local Tesseract Path (Optional, Windows)
# ==========================================
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

> **Tip:** For `AZURE_VISION_ENDPOINT` and `AZURE_LANGUAGE_ENDPOINT`, always use the **base root URL** (ending in `.cognitiveservices.azure.com/`) without extra API paths.

---

## 💻 Usage Examples

### Anonymize an Entire Multi-Slice Study Folder
```python
from anonymizer.factory.factory import build_default_pipeline

# Automatically loads TEXT_PROVIDER and OCR_PROVIDER from .env
pipeline = build_default_pipeline()

processed_count = pipeline.process_study_dir(
    input_dir="./data/raw_study",
    output_dir="./data/anonymized_study",
    text_deid_mode="REDACT",
)

print(f"✅ Successfully anonymized {processed_count} DICOM slices.")
```

### Override Providers Programmatically
```python
from anonymizer.factory.factory import build_default_pipeline

# Force local Tesseract OCR and scan all modalities regardless of BurnedInAnnotation flag
pipeline = build_default_pipeline(
    text_provider="text_analytics",
    ocr_provider="tesseract",
    force_ocr=True,
)
```

---

## 🧪 Verification & Live Testing

Run the included end-to-end integration test to generate a synthetic 2-slice Ultrasound study (with header PHI, free-text PHI, and burned-in pixel PHI) and verify all 4 priorities in one pass:

```bash
python -m tests.test_pipeline_live
```

**What this test verifies:**
- ✅ **Priority 1:** `PatientName`, `PatientID`, `PatientBirthDate` scrubbed; `StudyInstanceUID` & `SeriesInstanceUID` remapped identically across slices.
- ✅ **Priority 2:** `StudyDescription` and `ImageComments` redacted and cached across slices.
- ✅ **Priority 3:** Burned-in pixel PHI (`Jane Doe`, `MRN: 849201`, `DOB: 05/14/1972`) masked while preserving diagnostic anatomy pixels and `DEPTH 12cm`.
- ✅ **Priority 4:** `BurnedInAnnotation` set to `"NO"` and `DeidentificationMethod` stamped for auditability.

---

## 🛡️ Compliance & Security

- **DICOM PS3.15 Alignment:** Remaps structural UIDs while preserving referential integrity and stamps `DeidentificationMethod` and `BurnedInAnnotation` tags.
- **HIPAA Safe Harbor Support:** Targets all major direct identifiers across structured metadata, clinical narratives, and pixel overlays.
- **Zero-Trust Secret Handling:** All API keys and endpoints are loaded via `.env` or Azure Managed Identity (`DefaultAzureCredential` for Azure De-ID) and never hardcoded.
- **Data Minimization:** Temporary 8-bit OCR images are processed strictly in-memory (`io.BytesIO`) and never written to disk during production runs.

---

<p align="center">
  Built with ❤️ for secure, scalable medical imaging AI & research.
</p>