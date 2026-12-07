"""
Preprocessing citra -- penerapan teknik perbaikan citra yang sudah
dipelajari & diuji dari program kelompok lain (lihat
Tes_Program_Rekan/Note.md): Contrast Stretching & Histogram
Equalization (Kelompok Marni_1, Lado_6) serta reduksi derau dengan
median filter (Kelompok Yuni_5, Tomi_3).

Semua fungsi bekerja di ruang warna BGR (konvensi OpenCV) kecuali
disebutkan lain.
"""

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_DIMENSION = 640  # batasi ukuran supaya pemrosesan di Vercel Function tetap cepat


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode bytes gambar -> array BGR (OpenCV). Raise ValueError kalau bukan gambar valid."""
    try:
        pil_image = Image.open(io.BytesIO(image_bytes))
        pil_image = ImageOps.exif_transpose(pil_image)  # koreksi orientasi foto HP
        pil_image = pil_image.convert("RGB")
    except Exception as exc:
        raise ValueError("Bukan file gambar yang valid") from exc

    pil_image.thumbnail((MAX_DIMENSION, MAX_DIMENSION))
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def contrast_stretch(channel: np.ndarray) -> np.ndarray:
    """Peregangan kontras linier min-max (teknik Kelompok Marni_1 & Lado_6)."""
    lo, hi = float(channel.min()), float(channel.max())
    if hi - lo < 1e-6:
        return channel
    stretched = (channel.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def denoise(bgr: np.ndarray) -> np.ndarray:
    """Reduksi derau ringan (median filter) -- teknik Kelompok Yuni_5/Tomi_3,
    supaya segmentasi & ekstraksi fitur tidak terlalu sensitif terhadap
    noise sensor kamera."""
    return cv2.medianBlur(bgr, 3)


def equalize_value_channel(bgr: np.ndarray) -> np.ndarray:
    """Histogram equalization pada channel Value (HSV) -- teknik Kelompok
    Marni_1. Dilakukan di channel V saja (bukan tiap channel BGR) supaya
    warna asli objek tidak berubah, hanya kontras pencahayaannya yang
    diperbaiki."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v)
    v_stretched = contrast_stretch(v_eq)
    hsv_eq = cv2.merge([h, s, v_stretched])
    return cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """Pipeline preprocessing lengkap: denoise -> histogram equalization
    + contrast stretching pada channel Value."""
    denoised = denoise(bgr)
    return equalize_value_channel(denoised)
