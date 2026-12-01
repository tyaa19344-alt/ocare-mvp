import csv
import hashlib
import io
import json
import os
import re
from datetime import datetime

import streamlit as st
from PIL import Image

from preprocessing import preprocess_image
from ocr_engine import extract_text_from_image
from parser import parse_document_text

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="O.Care — Smart Medical OCR",
    layout="wide",
    initial_sidebar_state="expanded",
)

HISTORY_FILE = "ocare_history.json"

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "extract"
if "rotation_angle" not in st.session_state:
    st.session_state["rotation_angle"] = 0
if "last_uploaded_file" not in st.session_state:
    st.session_state["last_uploaded_file"] = None


# --- Fungsi Manajemen Riwayat, Privasi, & Kompresi ---
def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def save_history(data):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def add_to_history(record):
    history = load_history()
    history.insert(0, record)
    save_history(history)


def delete_history_item(record_id):
    history = [item for item in load_history() if item.get("id") != record_id]
    save_history(history)


def mask_sensitive_id(value):
    """Menyensor bagian tengah NIK / No. Rekam Medis demi privasi data."""
    if not value:
        return "-"
    cleaned = str(value).strip()
    if len(cleaned) <= 6:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}{'*' * (len(cleaned) - 8)}{cleaned[-4:]}"


def compress_image_if_needed(uploaded_file, max_size_mb=1.5, max_width=2000):
    """
    Mengompres gambar otomatis jika ukuran melebihi batas (default 1.5 MB)
    tanpa mengorbankan ketajaman teks untuk OCR.
    """
    uploaded_file.seek(0)
    orig_bytes = uploaded_file.read()
    orig_size = len(orig_bytes)
    max_bytes = max_size_mb * 1024 * 1024

    if orig_size <= max_bytes:
        return io.BytesIO(orig_bytes), orig_size, orig_size, False

    img = Image.open(io.BytesIO(orig_bytes))
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)), Image.Resampling.LANCZOS)

    quality = 85
    buffer = io.BytesIO()
    while quality >= 50:
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", optimize=True, quality=quality)
        if buffer.tell() <= max_bytes:
            break
        quality -= 10

    new_size = buffer.tell()
    buffer.seek(0)
    return buffer, orig_size, new_size, True


# 2. Custom CSS (Adaptif untuk Dark Mode & Light Mode)
st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] div.stButton > button {
            justify-content: flex-start;
            text-align: left;
            border-radius: 10px;
            padding: 0.6rem 0.9rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.18);
            transition: all 0.2s ease;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
            border: 1px solid rgba(56, 189, 248, 0.45);
            color: #ffffff;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
            background: transparent;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
            background: rgba(148, 163, 184, 0.12);
        }

        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #0369a1 100%);
            padding: 1.8rem 2.2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            border: 1px solid rgba(56, 189, 248, 0.25);
            box-shadow: 0 8px 24px rgba(2, 132, 199, 0.15);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.5px;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #e0f2fe;
            margin: 0 0 1rem 0;
            line-height: 1.5;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .tech-badge {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #f0f9ff;
        }
        .metric-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
        }
        .metric-label {
            font-size: 0.78rem;
            opacity: 0.75;
            margin-bottom: 0.2rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .metric-value {
            font-size: 1.2rem;
            font-weight: 700;
        }
        div.stDownloadButton > button {
            width: 100%;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.6rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# 3. Dialog Pop-Up Peringatan
@st.dialog("Peringatan: Gambar Kurang Jelas")
def show_unclear_popup(doc_type):
    st.warning(
        f"**Foto {doc_type} tidak terdeteksi dengan jelas.**\n\n"
        "Gambar kurang jelas, silahkan unggah ulang atau gunakan tombol Putar Gambar jika posisi foto miring."
    )
    st.markdown(
        "**Tips agar hasil OCR akurat:**\n"
        "- Pastikan pencahayaan cukup dan tidak ada pantulan cahaya (silau).\n"
        "- Posisikan dokumen lurus (gunakan tombol Putar 90° jika terbalik).\n"
        "- Gunakan foto yang fokus dan tidak buram."
    )
    if st.button("Tutup", type="primary", use_container_width=True):
        st.rerun()


# 4. Sidebar Navigasi
history_data = load_history()

with st.sidebar:
    st.markdown("## O.Care")
    st.caption("AI-Powered Document Digitization")
    st.divider()

    st.caption("MENU UTAMA")
    if st.button(
        "Home — Ekstraksi Dokumen",
        use_container_width=True,
        type="primary" if st.session_state["active_page"] == "extract" else "secondary",
    ):
        st.session_state["active_page"] = "extract"
        st.rerun()

    if st.button(
        f"Riwayat Dokumen ({len(history_data)})",
        use_container_width=True,
        type="primary" if st.session_state["active_page"] == "history" else "secondary",
    ):
        st.session_state["active_page"] = "history"
        st.rerun()

    st.divider()
    if st.session_state["active_page"] == "extract":
        st.markdown("### Pengaturan Dokumen")
        doc_type = st.selectbox(
            "Pilih Jenis Dokumen",
            ["KTP", "Formulir Pasien"],
            help="Pilih jenis dokumen yang akan diekstraksi.",
        )
        st.divider()
        st.markdown("### Cara Penggunaan")
        st.markdown(
            "1. Pilih **Jenis Dokumen** di atas.\n"
            "2. **Unggah foto** KTP atau formulir pasien.\n"
            "3. Putar gambar jika miring/terbalik.\n"
            "4. Periksa & **edit** hasil jika perlu.\n"
            "5. Klik **Simpan ke Riwayat**, salin, atau unduh."
        )
    else:
        st.markdown("### Keamanan & Privasi")
        st.markdown(
            "Seluruh proses OCR dan penyimpanan riwayat dilakukan **secara lokal** "
            "di perangkat Anda (`ocare_history.json`) tanpa dikirim ke server eksternal."
        )

    st.divider()
    st.info("Mendukung **SDG 9**: *Industry, Innovation, and Infrastructure*.")


# ==========================================
# HALAMAN 1: HOME (EKSTRAKSI DOKUMEN)
# ==========================================
if st.session_state["active_page"] == "extract":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">O.Care — Smart Administrative OCR</div>
            <div class="hero-subtitle">
                Ekstraksi teks otomatis dari <b>KTP</b> dan <b>Formulir Pasien</b> untuk mempercepat
                registrasi administrasi serta meminimalkan kesalahan input manual.
            </div>
            <div class="badge-row">
                <span class="tech-badge">OpenCV Preprocessing</span>
                <span class="tech-badge">Tesseract OCR (LSTM)</span>
                <span class="tech-badge">RegEx Post-Processing</span>
                <span class="tech-badge">Local Privacy Storage</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        f"Unggah Gambar {doc_type} (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="File di atas 1.5 MB akan dikompresi otomatis agar proses OCR lebih cepat.",
    )

    if uploaded_file is None:
        st.session_state["rotation_angle"] = 0
        st.session_state["last_uploaded_file"] = None
        st.markdown(
            """
            <div class="metric-card" style="text-align: center; padding: 2.5rem 1rem;">
                <div style="font-weight: 700; font-size: 1.05rem;">Belum ada dokumen yang diunggah</div>
                <div style="opacity: 0.75; font-size: 0.9rem; margin-top: 0.35rem;">
                    Seret file gambar ke kotak di atas atau klik <b>Browse files</b> untuk memulai ekstraksi.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state["last_uploaded_file"] != file_id:
            st.session_state["rotation_angle"] = 0
            st.session_state["last_uploaded_file"] = file_id

        # Kontrol Rotasi Gambar sebelum OCR
        r1, r2, r3, r4 = st.columns([1.2, 1.2, 1, 2.6])
        with r1:
            if st.button("Putar Kiri 90°", use_container_width=True):
                st.session_state["rotation_angle"] = (st.session_state["rotation_angle"] - 90) % 360
                st.rerun()
        with r2:
            if st.button("Putar Kanan 90°", use_container_width=True):
                st.session_state["rotation_angle"] = (st.session_state["rotation_angle"] + 90) % 360
                st.rerun()
        with r3:
            if st.button("Reset Rotasi", use_container_width=True):
                st.session_state["rotation_angle"] = 0
                st.rerun()
        with r4:
            st.caption(f"Orientasi gambar saat ini: **{st.session_state['rotation_angle']}°**")

        # Kompresi otomatis jika file > 1.5 MB
        img_stream, orig_size, final_size, was_compressed = compress_image_if_needed(
            uploaded_file, max_size_mb=1.5
        )

        angle = st.session_state["rotation_angle"]
        original_img = Image.open(img_stream)
        if angle != 0:
            original_img = original_img.rotate(-angle, expand=True)

        # Preview File Langsung
        with st.container(border=True):
            p1, p2 = st.columns([1.2, 1.8], vertical_alignment="center")
            with p1:
                st.image(
                    original_img,
                    caption=f"Preview: {uploaded_file.name}",
                    use_container_width=True,
                )
            with p2:
                st.markdown("#### Preview Dokumen")
                st.markdown(f"**Nama File:** `{uploaded_file.name}`")
                if was_compressed:
                    st.markdown(
                        f"**Ukuran:** `{orig_size / (1024 * 1024):.2f} MB` → "
                        f"`{final_size / 1024:.1f} KB` *(Terkompresi Otomatis)*"
                    )
                else:
                    st.markdown(f"**Ukuran:** `{final_size / 1024:.1f} KB`")
                st.markdown(f"**Resolusi:** `{original_img.width} x {original_img.height} px`")
                st.markdown(f"**Orientasi:** `{angle}°`")
                st.caption("Gunakan tombol Putar Kiri/Kanan di atas jika posisi dokumen masih miring atau terbalik.")

        try:
            with st.spinner("Memproses gambar dan mengekstraksi teks..."):
                processed_img = preprocess_image(img_stream, rotation_angle=angle)
                raw_text, is_valid, confidence_score = extract_text_from_image(
                    processed_img, lang="ind"
                )

            popup_key = f"{file_id}_{angle}"

            if not is_valid:
                st.error("Gambar kurang jelas, silahkan unggah ulang atau putar orientasi gambar.")
                if st.session_state.get("last_popup_file") != popup_key:
                    st.session_state["last_popup_file"] = popup_key
                    show_unclear_popup(doc_type)

                col1, col2 = st.columns(2)
                with col1:
                    st.image(original_img, caption="Gambar Asli", use_container_width=True)
                with col2:
                    st.image(processed_img, caption="Hasil Preprocessing", clamp=True, use_container_width=True)
            else:
                parsed = parse_document_text(raw_text, doc_type=doc_type)

                if not parsed["is_clear"]:
                    st.warning(
                        "Sebagian data utama tidak terdeteksi dengan jelas. "
                        "Silakan unggah ulang gambar yang lebih tajam, putar gambar, atau perbaiki manual."
                    )
                    if st.session_state.get("last_popup_file") != popup_key:
                        st.session_state["last_popup_file"] = popup_key
                        show_unclear_popup(doc_type)

                if doc_type == "KTP":
                    core_fields = [
                        parsed["NIK"],
                        parsed["Nama"],
                        parsed["Tempat/Tgl Lahir"],
                        parsed["Tanggal"],
                        parsed["Alamat"],
                    ]
                else:
                    core_fields = [
                        parsed["No. Rekam Medis"],
                        parsed["Nama"],
                        parsed["Keluhan"],
                        parsed["Poli Tujuan"],
                        parsed["Tanggal"],
                    ]

                filled_count = sum(bool(f) for f in core_fields)
                status_text = "Terdeteksi Jelas" if parsed["is_clear"] else "Perlu Verifikasi"

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">Jenis Dokumen</div>'
                        f'<div class="metric-value">{doc_type}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">Status Deteksi</div>'
                        f'<div class="metric-value">{status_text}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m3:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">OCR Confidence</div>'
                        f'<div class="metric-value">{confidence_score}%</div></div>',
                        unsafe_allow_html=True,
                    )
                with m4:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">Field Utama Terisi</div>'
                        f'<div class="metric-value">{filled_count} / 5 Field</div></div>',
                        unsafe_allow_html=True,
                    )

                uid = hashlib.md5(f"{raw_text}_{doc_type}_{angle}".encode("utf-8")).hexdigest()[:8]

                tab_form, tab_copy, tab_img, tab_raw = st.tabs(
                    ["Hasil Ekstraksi", "Salin Cepat", "Perbandingan Gambar", "Teks Lengkap OCR"]
                )

                nik_input = ""
                nama_input = ""
                ttl_input = ""
                tgl_input = ""
                alamat_input = ""
                keluhan_input = ""
                poli_input = ""

                with tab_form:
                    st.subheader("Data Terstruktur (Dapat Diedit)")
                    st.caption("Periksa kembali hasil ekstraksi di bawah ini sebelum menyimpan ke riwayat.")

                    c1, c2 = st.columns(2)
                    if doc_type == "KTP":
                        with c1:
                            nik_input = st.text_input("NIK / No. Identitas", value=parsed["NIK"], key=f"nik_{uid}")
                            nama_input = st.text_input("Nama Lengkap", value=parsed["Nama"], key=f"nama_{uid}")
                            alamat_input = st.text_input("Alamat", value=parsed["Alamat"], key=f"alamat_{uid}")
                        with c2:
                            ttl_input = st.text_input("Tempat / Tgl Lahir", value=parsed["Tempat/Tgl Lahir"], key=f"ttl_{uid}")
                            tgl_input = st.text_input("Tanggal Ditemukan", value=parsed["Tanggal"], key=f"tgl_{uid}")
                    else:
                        with c1:
                            nik_input = st.text_input("No. Rekam Medis / NIK", value=parsed["No. Rekam Medis"], key=f"rm_{uid}")
                            nama_input = st.text_input("Nama Pasien", value=parsed["Nama"], key=f"nama_p_{uid}")
                            alamat_input = st.text_input("Alamat", value=parsed["Alamat"], key=f"alamat_p_{uid}")
                        with c2:
                            poli_input = st.text_input("Poli Tujuan", value=parsed["Poli Tujuan"], key=f"poli_{uid}")
                            keluhan_input = st.text_input("Keluhan / Gejala", value=parsed["Keluhan"], key=f"keluhan_{uid}")
                            tgl_input = st.text_input("Tanggal Kunjungan / Lahir", value=parsed["Tanggal"], key=f"tgl_p_{uid}")

                with tab_img:
                    st.subheader("Perbandingan Citra Dokumen")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(original_img, caption=f"Gambar Asli (Rotasi {angle}°)", use_container_width=True)
                    with col2:
                        st.image(
                            processed_img,
                            caption="Hasil Image Preprocessing (Grayscale + Bilateral + CLAHE)",
                            clamp=True,
                            use_container_width=True,
                        )

                with tab_raw:
                    st.subheader("Teks Lengkap Hasil OCR")
                    edited_text = st.text_area(
                        "Edit teks lengkap jika diperlukan:",
                        value=parsed["Teks Mentah OCR"],
                        height=260,
                        key=f"raw_{uid}",
                    )

                if doc_type == "KTP":
                    summary_only = (
                        f"Jenis Dokumen    : {doc_type}\n"
                        f"NIK              : {nik_input}\n"
                        f"Nama Lengkap     : {nama_input}\n"
                        f"Tempat/Tgl Lahir : {ttl_input}\n"
                        f"Tanggal          : {tgl_input}\n"
                        f"Alamat           : {alamat_input}\n"
                        f"OCR Confidence   : {confidence_score}%"
                    )
                else:
                    summary_only = (
                        f"Jenis Dokumen       : {doc_type}\n"
                        f"No. Rekam Medis/NIK : {nik_input}\n"
                        f"Nama Pasien         : {nama_input}\n"
                        f"Poli Tujuan         : {poli_input}\n"
                        f"Keluhan             : {keluhan_input}\n"
                        f"Tanggal             : {tgl_input}\n"
                        f"Alamat              : {alamat_input}\n"
                        f"OCR Confidence      : {confidence_score}%"
                    )

                output_txt = f"{summary_only}\n\n--- Teks Lengkap ---\n{edited_text}"

                with tab_copy:
                    st.subheader("Salin Cepat ke Clipboard")
                    st.caption("Klik ikon salin di pojok kanan atas kotak di bawah ini untuk langsung menyalin data.")
                    st.code(summary_only, language=None)

                csv_buffer = io.StringIO()
                writer = csv.writer(csv_buffer)
                writer.writerow([
                    "Jenis Dokumen", "NIK / No. RM", "Nama", "Tempat/Tgl Lahir",
                    "Tanggal", "Alamat", "Poli Tujuan", "Keluhan", "OCR Confidence (%)"
                ])
                writer.writerow([
                    doc_type, nik_input, nama_input, ttl_input,
                    tgl_input, alamat_input, poli_input, keluhan_input, confidence_score
                ])

                st.divider()
                b1, b2, b3 = st.columns(3)
                file_prefix = f"hasil_ocare_{doc_type.lower().replace(' ', '_')}"

                with b1:
                    if st.button("Simpan ke Riwayat", type="primary", use_container_width=True):
                        record = {
                            "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                            "waktu": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                            "nama_file": uploaded_file.name,
                            "jenis_dokumen": doc_type,
                            "nik": nik_input,
                            "nama": nama_input,
                            "ttl": ttl_input,
                            "tanggal": tgl_input,
                            "alamat": alamat_input,
                            "poli": poli_input,
                            "keluhan": keluhan_input,
                            "confidence": confidence_score,
                            "teks_lengkap": edited_text,
                        }
                        add_to_history(record)
                        st.success("Data berhasil disimpan ke Riwayat Dokumen.")
                        st.rerun()
                with b2:
                    st.download_button(
                        label="Unduh Teks (.txt)",
                        data=output_txt,
                        file_name=f"{file_prefix}.txt",
                        mime="text/plain",
                    )
                with b3:
                    st.download_button(
                        label="Unduh Tabel (.csv)",
                        data=csv_buffer.getvalue(),
                        file_name=f"{file_prefix}.csv",
                        mime="text/csv",
                    )

        except Exception as exc:
            st.error(f"Terjadi kesalahan saat memproses gambar: {exc}")


# ==========================================
# HALAMAN 2: RIWAYAT DOKUMEN
# ==========================================
else:
    if st.button("← Kembali ke Home", key="back_home_top"):
        st.session_state["active_page"] = "extract"
        st.rerun()

    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Riwayat Dokumen Tersimpan</div>
            <div class="hero-subtitle">
                Daftar seluruh KTP dan Formulir Pasien yang telah diekstraksi dan disimpan secara lokal melalui O.Care.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not history_data:
        st.info("Belum ada riwayat dokumen yang tersimpan. Unggah dokumen di halaman Home lalu klik **Simpan ke Riwayat**.")
    else:
        def _extract_birth_month_year(record):
            source = f"{record.get('tanggal', '')} {record.get('ttl', '')}"
            match = re.search(r"\b\d{2}[-/\.](\d{2})[-/\.](\d{4})\b", source)
            if match:
                return match.group(1), match.group(2)
            return "", ""

        bulan_options = {
            "Semua": "",
            "Januari (01)": "01",
            "Februari (02)": "02",
            "Maret (03)": "03",
            "April (04)": "04",
            "Mei (05)": "05",
            "Juni (06)": "06",
            "Juli (07)": "07",
            "Agustus (08)": "08",
            "September (09)": "09",
            "Oktober (10)": "10",
            "November (11)": "11",
            "Desember (12)": "12",
        }

        f1, f2, f3 = st.columns([2, 1, 1.2])
        with f1:
            search_query = st.text_input("Cari Nama, NIK, atau Nama File", placeholder="Ketik kata kunci...")
        with f2:
            filter_type = st.selectbox("Jenis Dokumen", ["Semua", "KTP", "Formulir Pasien"])
        with f3:
            st.write("")
            st.write("")
            privacy_mode = st.toggle("Mode Privasi (Sensor NIK)", value=True)

        with st.expander("Filter Lanjutan (Tempat/Tgl Lahir, Bulan Lahir, Domisili)", expanded=True):
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                filter_ttl = st.text_input("Tempat / Tgl Lahir", placeholder="Contoh: Jakarta")
            with a2:
                filter_bulan_label = st.selectbox("Bulan Lahir", list(bulan_options.keys()))
                filter_bulan = bulan_options[filter_bulan_label]
            with a3:
                filter_tahun = st.text_input("Tahun Lahir", placeholder="Contoh: 1990")
            with a4:
                filter_domisili = st.text_input("Domisili / Alamat", placeholder="Contoh: Jagakarsa, Kalideres")

        filtered = history_data
        if filter_type != "Semua":
            filtered = [h for h in filtered if h.get("jenis_dokumen") == filter_type]

        if search_query.strip():
            q = search_query.strip().lower()
            filtered = [
                h for h in filtered
                if q in h.get("nama", "").lower()
                or q in h.get("nik", "").lower()
                or q in h.get("nama_file", "").lower()
                or q in h.get("poli", "").lower()
                or q in h.get("keluhan", "").lower()
            ]

        if filter_ttl.strip():
            q_ttl = filter_ttl.strip().lower()
            filtered = [
                h for h in filtered
                if q_ttl in h.get("ttl", "").lower() or q_ttl in h.get("tanggal", "").lower()
            ]

        if filter_bulan:
            filtered = [
                h for h in filtered
                if _extract_birth_month_year(h)[0] == filter_bulan
            ]

        if filter_tahun.strip():
            q_thn = filter_tahun.strip()
            filtered = [
                h for h in filtered
                if _extract_birth_month_year(h)[1] == q_thn
            ]

        if filter_domisili.strip():
            q_dom = filter_domisili.strip().lower()
            filtered = [
                h for h in filtered
                if q_dom in h.get("alamat", "").lower()
                or q_dom in h.get("teks_lengkap", "").lower()
            ]

        st.caption(
            f"Menampilkan **{len(filtered)}** dari **{len(history_data)}** dokumen tersimpan. "
            f"Mode Privasi: **{'Aktif' if privacy_mode else 'Nonaktif'}**."
        )

        table_rows = [
            {
                "Waktu Simpan": h.get("waktu", ""),
                "Jenis": h.get("jenis_dokumen", ""),
                "NIK / No. RM": mask_sensitive_id(h.get("nik", "")) if privacy_mode else h.get("nik", ""),
                "Nama": h.get("nama", ""),
                "Tempat/Tgl Lahir": h.get("ttl", "") if h.get("jenis_dokumen") == "KTP" else (h.get("poli", "") or h.get("keluhan", "")),
                "Domisili / Alamat": h.get("alamat", ""),
                "Confidence": f"{h.get('confidence', '-')}%" if h.get("confidence") is not None else "-",
                "File": h.get("nama_file", ""),
            }
            for h in filtered
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        csv_all = io.StringIO()
        writer = csv.writer(csv_all)
        writer.writerow([
            "Waktu", "Jenis Dokumen", "File", "NIK / No. RM", "Nama",
            "Tempat/Tgl Lahir", "Tanggal", "Alamat", "Poli Tujuan", "Keluhan", "Confidence (%)"
        ])
        for h in filtered:
            id_val = mask_sensitive_id(h.get("nik", "")) if privacy_mode else h.get("nik", "")
            writer.writerow([
                h.get("waktu", ""),
                h.get("jenis_dokumen", ""),
                h.get("nama_file", ""),
                id_val,
                h.get("nama", ""),
                h.get("ttl", ""),
                h.get("tanggal", ""),
                h.get("alamat", ""),
                h.get("poli", ""),
                h.get("keluhan", ""),
                h.get("confidence", ""),
            ])

        b_csv, b_del = st.columns([3, 1])
        with b_csv:
            st.download_button(
                label="Unduh Hasil Filter Riwayat (.csv)",
                data=csv_all.getvalue(),
                file_name="riwayat_ocare.csv",
                mime="text/csv",
                type="primary",
            )
        with b_del:
            if st.button("Hapus Semua Riwayat", use_container_width=True):
                save_history([])
                st.rerun()

        st.divider()
        st.subheader("Detail & Teks Lengkap per Dokumen")

        for h in filtered:
            shown_id = mask_sensitive_id(h.get("nik", "")) if privacy_mode else (h.get("nik") or "-")
            label = f"{h.get('waktu')} | [{h.get('jenis_dokumen')}] {h.get('nama') or h.get('nama_file')} — ID: {shown_id}"
            with st.expander(label):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**NIK / No. RM:** {shown_id}")
                    st.markdown(f"**Nama:** {h.get('nama') or '-'}")
                    st.markdown(f"**Alamat / Domisili:** {h.get('alamat') or '-'}")
                with c2:
                    if h.get("jenis_dokumen") == "KTP":
                        st.markdown(f"**Tempat/Tgl Lahir:** {h.get('ttl') or '-'}")
                    else:
                        st.markdown(f"**Poli Tujuan:** {h.get('poli') or '-'}")
                        st.markdown(f"**Keluhan:** {h.get('keluhan') or '-'}")
                    conf_val = f"{h.get('confidence')}%" if h.get("confidence") is not None else "-"
                    st.markdown(f"**OCR Confidence:** {conf_val}")
                    st.markdown(f"**File Asli:** {h.get('nama_file') or '-'}")

                st.text_area(
                    "Teks Lengkap",
                    value=h.get("teks_lengkap", ""),
                    height=150,
                    disabled=True,
                    key=f"hist_raw_{h.get('id')}",
                )

                btn_back, btn_del = st.columns(2)
                with btn_back:
                    if st.button("← Kembali ke Home", key=f"back_detail_{h.get('id')}", use_container_width=True):
                        st.session_state["active_page"] = "extract"
                        st.rerun()
                with btn_del:
                    if st.button("Hapus Data Ini", key=f"del_{h.get('id')}", use_container_width=True):
                        delete_history_item(h.get("id"))
                        st.rerun()
