import re


def _clean_text_field(val, is_name=False):
    val = re.sub(r"^[^A-Za-z0-9]+", "", val)
    val = re.sub(r"^\d{1,2}\s+(?=[A-Za-z]{2,})", "", val)
    if is_name:
        val = re.sub(r"[^A-Za-z\s\.\-]", " ", val)
    val = re.sub(r"\s+", " ", val)
    return val.strip()


def _fix_ocr_digits(text):
    replacements = {
        "O": "0", "o": "0", "D": "0",
        "I": "1", "l": "1", "|": "1",
        "Z": "2", "S": "5", "B": "8",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _find_field(lines, label_pattern, is_name=False):
    for i, line in enumerate(lines):
        match = re.search(label_pattern, line, re.IGNORECASE)
        if match:
            after = line[match.end():]
            val = _clean_text_field(after, is_name=is_name)
            if val:
                return val
            if i + 1 < len(lines):
                return _clean_text_field(lines[i + 1], is_name=is_name)
    return ""


def _extract_nik(lines, full_text):
    for line in lines:
        if re.search(r"\bN[I1l\|]K\b", line, re.IGNORECASE):
            exact = re.search(r"(?<!\d)(\d{16})(?!\d)", line)
            if exact:
                return exact.group(1)

            after_label = re.split(r"\bN[I1l\|]K\b", line, maxsplit=1, flags=re.IGNORECASE)[-1]
            digits = re.sub(r"\D", "", _fix_ocr_digits(after_label))
            if len(digits) >= 16:
                return digits[-16:]

    exact_global = re.search(r"(?<!\d)(\d{16})(?!\d)", full_text)
    if exact_global:
        return exact_global.group(1)

    for token in re.findall(r"[0-9OoIl\|SB]{16,18}", full_text):
        digits = re.sub(r"\D", "", _fix_ocr_digits(token))
        if len(digits) >= 16:
            return digits[-16:]

    return ""


def _clean_full_text(lines, nik="", nama=""):
    label_rules = [
        (r"^(?:N[I1l\|]K)\b", "NIK"),
        (r"^(?:No\.?\s*RM|No\.?\s*Rekam\s*Medis)\b", "No. Rekam Medis"),
        (r"^(?:Nama\s*Pasien|Nama\s*Lengkap|Nama|Narna|Nema)\b", "Nama"),
        (r"^(?:Tempat\s*/?\s*Tgl\s*Lahir)\b", "Tempat/Tgl Lahir"),
        (r"^(?:Jenis\s*Kelamin)\b", "Jenis Kelamin"),
        (r"^(?:Alamat|Alarnat|Mamat)\b", "Alamat"),
        (r"^(?:RT\s*/?\s*RW)\b", "RT/RW"),
        (r"^(?:Kel\s*/?\s*Desa|KeUDesa|KelDesa)\b", "Kel/Desa"),
        (r"^(?:Kecamatan)\b", "Kecamatan"),
        (r"^(?:Agama)\b", "Agama"),
        (r"^(?:Status\s*Perkawinan)\b", "Status Perkawinan"),
        (r"^(?:Pekerjaan)\b", "Pekerjaan"),
        (r"^(?:Kewarganegaraan)\b", "Kewarganegaraan"),
        (r"^(?:Berlaku\s*Hingga)\b", "Berlaku Hingga"),
        (r"^(?:Keluhan\s*Utama|Keluhan)\b", "Keluhan"),
        (r"^(?:Poli\s*Tujuan|Poliklinik|Poli)\b", "Poli Tujuan"),
    ]

    cleaned_lines = []
    for line in lines:
        text = re.sub(r"[“”\"«»#\|]", " ", line)
        text = re.sub(r"\s+", " ", text).strip()

        matched = False
        for pattern, clean_label in label_rules:
            m = re.match(pattern, text, re.IGNORECASE)
            if m:
                rest = text[m.end():].strip()
                rest = re.sub(r"^[\s:;=\.\-]+", "", rest)
                rest = re.sub(r"^\d{1,2}\s+(?=[A-Za-z]{2,})", "", rest)
                rest = re.sub(r"[:;,\.]+$", "", rest).strip()

                if clean_label == "NIK" and nik:
                    rest = nik
                elif clean_label == "Nama" and nama:
                    rest = nama
                elif clean_label == "Jenis Kelamin":
                    rest = re.sub(r"(Gol\.?\s*Darah\s*[:;]?\s*)8\b", r"\1B", rest, flags=re.IGNORECASE)
                    rest = re.sub(r"(Gol\.?\s*Darah\s*[:;]?\s*)0\b", r"\1O", rest, flags=re.IGNORECASE)
                    rest = re.sub(r"Gol\.?\s*Darah\s*[:;]?\s*", "Gol. Darah : ", rest, flags=re.IGNORECASE)
                elif clean_label == "Kewarganegaraan":
                    kwn = re.search(r"\b(WNI|WNA)\b", rest, re.IGNORECASE)
                    if kwn:
                        rest = kwn.group(1).upper()
                elif clean_label == "Berlaku Hingga":
                    if re.search(r"SEUMUR\s*HIDUP", rest, re.IGNORECASE):
                        rest = "SEUMUR HIDUP"
                    else:
                        tgl = re.search(r"\b\d{2}\s*[-/]\s*\d{2}\s*[-/]\s*\d{4}\b", rest)
                        if tgl:
                            rest = re.sub(r"\s+", "", tgl.group(0))

                cleaned_lines.append(f"{clean_label} : {rest}" if rest else clean_label)
                matched = True
                break

        if not matched:
            text = re.sub(r"^[\s:;=\.\-]+", "", text)
            text = re.sub(r"[:;]+$", "", text).strip()
            if len(text) >= 2:
                cleaned_lines.append(text)

    return "\n".join(cleaned_lines)


def parse_document_text(raw_text, doc_type="KTP"):
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    full_text = "\n".join(lines)

    nik = _extract_nik(lines, full_text)
    nama = _find_field(lines, r"\b(?:Nama\s*Pasien|Nama\s*Lengkap|Nama|Narna|Nema)\b", is_name=True)
    ttl = _find_field(lines, r"(?:Tempat\s*/?\s*Tgl\s*Lahir|Tempat|Tgl\s*Lahir)")
    alamat = _find_field(lines, r"\b(?:Alamat|Alarnat|Mamat)\b")

    # Field khusus Formulir Pasien
    no_rm = _find_field(lines, r"\b(?:No\.?\s*Rekam\s*Medis|No\.?\s*RM|Rekam\s*Medis)\b")
    keluhan = _find_field(lines, r"\b(?:Keluhan\s*Utama|Keluhan|Gejala|Diagnosa)\b")
    poli = _find_field(lines, r"\b(?:Poli\s*Tujuan|Poliklinik|Poli|Unit\s*Tujuan)\b")

    date_matches = re.findall(r"\b\d{2}[-/\.]\d{2}[-/\.]\d{4}\b", full_text)
    tanggal_ditemukan = date_matches[0] if date_matches else ""

    cleaned_text = _clean_full_text(lines, nik=nik, nama=nama)

    if doc_type == "KTP":
        filled_core = sum(bool(x) for x in [nama, ttl, alamat])
        is_clear = bool(nik) and filled_core >= 2
    else:
        identitas_pasien = no_rm or nik
        filled_form = sum(bool(x) for x in [identitas_pasien, nama, keluhan, poli, tanggal_ditemukan])
        is_clear = filled_form >= 2 or len(cleaned_text.strip()) >= 25

    return {
        "Jenis Dokumen": doc_type,
        "NIK": nik,
        "No. Rekam Medis": no_rm or nik,
        "Nama": nama,
        "Tempat/Tgl Lahir": ttl,
        "Tanggal": tanggal_ditemukan,
        "Alamat": alamat,
        "Keluhan": keluhan,
        "Poli Tujuan": poli,
        "Teks Mentah OCR": cleaned_text,
        "is_clear": is_clear,
    }
