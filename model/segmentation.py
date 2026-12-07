"""
Segmentasi objek sampah dari background -- penerapan teknik yang
sudah dipelajari & diuji dari Kelompok Yuni_5 (Otsu thresholding,
morfologi) di Tes_Program_Rekan/Note.md.

Catatan keterbatasan: thresholding Otsu berasumsi objek dan
background punya kontras intensitas yang cukup jelas (mis. sampah di
atas permukaan polos). Untuk foto dengan background kompleks, mask
hasilnya bisa kurang akurat -- ini batas teknik unsupervised sebelum
model deteksi objek sungguhan dipasang.
"""

import base64

import cv2
import numpy as np


def otsu_mask(bgr: np.ndarray) -> np.ndarray:
    """Threshold Otsu -> mask biner (255 = objek, 0 = background)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Asumsikan objek sampah ada di tengah foto, bukan di tepi gambar.
    # Kalau Otsu justru menandai tepi gambar sebagai "objek", baliklah
    # (background foto produk biasanya lebih polos/terang di bagian tepi).
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if np.mean(border) > 127:
        mask = cv2.bitwise_not(mask)

    return mask


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Morfologi (opening + closing) untuk membuang noise kecil & menutup
    lubang pada mask -- teknik Kelompok Yuni_5/Lado_6."""
    kernel = np.ones((5, 5), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def largest_component_mask(mask: np.ndarray) -> np.ndarray:
    """Ambil hanya kontur terbesar, buang blob-blob kecil sisa noise."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask

    largest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [largest], -1, color=255, thickness=cv2.FILLED)
    return clean


def segment_foreground(bgr: np.ndarray) -> np.ndarray:
    """Pipeline segmentasi lengkap -> mask biner objek sampah.

    Fallback: kalau mask hasil segmentasi kosong atau hampir memenuhi
    seluruh gambar (segmentasi gagal/tidak yakin), anggap seluruh
    gambar sebagai foreground supaya ekstraksi fitur tahap berikutnya
    tetap bisa jalan (lebih baik fitur dari seluruh gambar daripada
    fitur dari mask kosong).
    """
    mask = otsu_mask(bgr)
    mask = clean_mask(mask)
    mask = largest_component_mask(mask)

    area_ratio = float(np.count_nonzero(mask)) / mask.size
    if area_ratio < 0.02 or area_ratio > 0.98:
        mask = np.full(mask.shape, 255, dtype=np.uint8)

    return mask


def mask_to_data_url(mask: np.ndarray):
    """Encode mask jadi PNG base64 data URL -- supaya bisa langsung dipakai
    sebagai `mask_url` tanpa perlu simpan file (filesystem Vercel Function
    bersifat sementara, lihat main.py)."""
    ok, buf = cv2.imencode(".png", mask)
    if not ok:
        return None
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
