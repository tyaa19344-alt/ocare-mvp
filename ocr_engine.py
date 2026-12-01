import re
import cv2
import pytesseract
from pytesseract import Output


def _run_tesseract(img, lang, config):
    raw_text = pytesseract.image_to_string(img, lang=lang, config=config)
    data = pytesseract.image_to_data(
        img, lang=lang, config=config, output_type=Output.DICT
    )
    confidences = []
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        if text and text.strip():
            try:
                val = float(conf)
                if val >= 0:
                    confidences.append(val)
            except (ValueError, TypeError):
                continue

    confidence = round(sum(confidences) / len(confidences), 1) if confidences else 0.0
    return raw_text, confidence


def _score_ocr_result(raw_text, confidence):
    """Menilai kualitas hasil OCR berdasarkan kata kunci KTP/Formulir dan confidence."""
    score = confidence
    upper = raw_text.upper()

    # Tambah poin jika kata kunci penting dokumen berhasil terbaca
    keywords = ["NIK", "NAMA", "LAHIR", "ALAMAT", "AGAMA", "KECAMATAN", "KELUHAN", "POLI"]
    for kw in keywords:
        if kw in upper:
            score += 12

    # Tambah poin besar jika pola 16 digit angka (NIK) terdeteksi
    if re.search(r"\d{16}", re.sub(r"[\s\-]", "", raw_text)):
        score += 30

    return score


def extract_text_from_image(processed_img, lang="ind"):
    """
    Menjalankan Dual-Pipeline OCR:
    - Pipeline 1: Citra Grayscale bersih (PSM 6 & PSM 4)
    - Pipeline 2: Citra Binarization / Otsu Thresholding (PSM 6)
    Otomatis memilih hasil dengan skor deteksi tertinggi.
    """
    # Buat versi Otsu Binarization untuk menghilangkan latar belakang/watermark kuat
    _, otsu_img = cv2.threshold(
        processed_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    candidates = [
        (processed_img, "--oem 3 --psm 6"),
        (processed_img, "--oem 3 --psm 4"),
        (otsu_img, "--oem 3 --psm 6"),
    ]

    best_text = ""
    best_conf = 0.0
    best_score = -1.0

    for img_variant, config in candidates:
        text, conf = _run_tesseract(img_variant, lang, config)
        score = _score_ocr_result(text, conf)
        if score > best_score:
            best_score = score
            best_text = text
            best_conf = conf

    cleaned_text = best_text.strip()
    if len(cleaned_text) < 10:
        return "", False, best_conf

    return best_text, True, best_conf
