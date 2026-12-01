import cv2
import numpy as np


def _apply_rotation(img, rotation_angle):
    angle = rotation_angle % 360
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def preprocess_image(image_bytes, rotation_angle=0):
    """
    Preprocessing adaptif untuk KTP & Formulir:
    rotasi, perbesar resolusi untuk gambar kecil, ubah ke grayscale,
    dan haluskan noise kompresi JPEG tanpa memburamkan pinggiran huruf.
    """
    image_bytes.seek(0)
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("File gambar tidak dapat dibaca atau format tidak didukung.")

    # 0. Rotasi gambar sesuai pengaturan pengguna
    img = _apply_rotation(img, rotation_angle)

    # 1. Perbesar gambar jika resolusi kecil (misal 558x358) agar huruf terbaca jelas
    height, width = img.shape[:2]
    if width < 1600:
        scale = 1600 / width
        img = cv2.resize(
            img,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    # 2. Ubah ke Grayscale (lebih stabil untuk latar biru/cyan KTP maupun formulir)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Bilateral Filter: hilangkan bintik JPEG & watermark tipis sambil menjaga ketajaman huruf
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    # 4. Tingkatkan kontras secara lembut (tidak berlebihan agar watermark tidak ikut gelap)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    return enhanced
