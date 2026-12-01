"""
tests/test_ocr_live.py
Live smoke test for TesseractOcrEngine using a synthetic burned-in PHI image.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from anonymizer.factory.factory import get_ocr_engine 
import tempfile

load_dotenv()

def _load_image(img:str) -> Image.Image :
    if img :
        return Image.open(img)
    raise ValueError("Image path is empty")

def _create_synthetic_burned_in_image() -> Image.Image:
    img = Image.new("L", (640, 240), color=0)  # Black background (like US/CT)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()

    draw.text((20, 20), "Patient: Jane Doe", fill=255, font=font)
    draw.text((20, 65), "MRN: 849201", fill=255, font=font)
    draw.text((20, 110), "DOB: 05/14/1972", fill=255, font=font)
    draw.text((20, 175), "CHEST CT - AXIAL", fill=255, font=font)
     
    return img


def test_tesseract_synthetic_img_live() -> None:
    provider = os.getenv("OCR_PROVIDER","")
    endpoint = os.getenv("AZURE_LANGUAGE_ENDPOINT", "")
    key = os.getenv("AZURE_LANGUAGE_KEY", "")

    print("=" * 60)
    print(f">>> LIVE OCR TEST WITH SYNTHETIC IMAGE : ({provider})")
    print("=" * 60)

    # 1. Initialize OCR Engine via factory
    tesseract_cmd = os.getenv("TESSERACT_CMD") or None
    engine = get_ocr_engine(provider, endpoint=endpoint, apikey=key, cmd=tesseract_cmd)
    img = _create_synthetic_burned_in_image()
    
    #write the image to temp directory
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
        temp_path = tmp_file.name
        img.save(temp_path)

    words = engine.extract_words(img)
    redact_image = engine.redact_words(img,words,fill_color=255)

    print(f"Detected {len(words)} words:")
    for w in words:
        print(f"  - '{w.text}' @ ({w.left}, {w.top}, {w.width}x{w.height}) conf={w.confidence:.1f}")

    extracted_text = " ".join(w.text for w in words)
    assert "Jane" in extracted_text, f"Missed 'Jane' in OCR output: {extracted_text}"
    assert "Doe" in extracted_text, f"Missed 'Doe' in OCR output: {extracted_text}"
    assert "849201" in extracted_text, f"Missed '849201' in OCR output: {extracted_text}"

    #write the image to temp directory
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
        temp_path = tmp_file.name
    redact_image.save(temp_path)
    print(f"REDACTED IMAGE SAVED AT : {temp_path}")

    print("\n[+] TESSERACT LIVE OCR TEST PASSED.")

def test_tesseract_live() -> None:
    provider = os.getenv("OCR_PROVIDER","")
    endpoint = os.getenv("AZURE_LANGUAGE_ENDPOINT", "")
    key = os.getenv("AZURE_LANGUAGE_KEY", "")

    print("=" * 60)
    print(f">>> LIVE OCR TEST WITH MODALITY IMAGES : ({provider})")
    print("=" * 60)

    # 1. Initialize OCR Engine via factory
    tesseract_cmd = os.getenv("TESSERACT_CMD") or None
    engine = get_ocr_engine(provider, endpoint=endpoint, apikey=key, cmd=tesseract_cmd)
    imgdict = {"brain-ct.jpg" : ["Jane", "Doe", "849201"],
               "chest-ptct.jpg": ["Michael", "Vance", "405819"],
               "head-mr.jpg":["Sarah","Connor","710492"],
               "breast-mamo.jpg":["Elena","Rostova","583910"],
               "leg-xray.jpg":["David","Miller","614928"],
               "utrus-us.jpg":["Rachel","Green","924105"]}

    for name,(fn,ln,mrn) in imgdict.items() :
        imagepath = Path(__file__).resolve().parent / "test-data" / name
        
        print(f"REDACTING IMAGE AT : {str(imagepath)}")
        img = _load_image(str(imagepath))
        words = engine.extract_words(img)
        redact_image = engine.redact_words(img,words,fill_color=255)

        print(f"Detected {len(words)} words:")
        for w in words:
            print(f"  - '{w.text}' @ ({w.left}, {w.top}, {w.width}x{w.height}) conf={w.confidence:.1f}")

        
        extracted_text = " ".join(w.text for w in words)
        assert f"{fn}" in extracted_text, f"Missed '{fn}' in OCR output: {extracted_text}"
        assert f"{ln}" in extracted_text, f"Missed '{ln}' in OCR output: {extracted_text}"
        assert f"{mrn}" in extracted_text, f"Missed '{mrn}' in OCR output: {extracted_text}"

        #write the image to temp directory
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            temp_path = tmp_file.name
        redact_image.save(temp_path)
        print(f"REDACTED IMAGE SAVED AT : {temp_path}")

    print(f"\n[+] {provider.upper()} LIVE OCR TEST PASSED.")


if __name__ == "__main__":
   # Clear the console
    os.system('cls' if os.name=='nt' else 'clear')
    test_tesseract_synthetic_img_live()
    test_tesseract_live()