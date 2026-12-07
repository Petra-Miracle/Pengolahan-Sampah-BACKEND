"""
Ekstraksi fitur dari citra sampah yang sudah disegmentasi: warna,
tekstur (GLCM sederhana), dan bentuk -- sesuai rencana pipeline di
ROADMAP-PEMBANGUNAN-SISTEM.md.

PENTING (dicatat juga di classifier.py): fungsi-fungsi di modul ini
HARUS dipakai persis sama saat training model asli di Colab nanti --
kalau cara ekstraksi fiturnya berbeda sedikit saja, model yang
dilatih di Colab tidak akan cocok dipakai di sini.

GLCM dihitung manual dengan numpy (bukan scikit-image) supaya
dependency tetap ringan untuk deploy sebagai Vercel Function.
"""

import cv2
import numpy as np

GLCM_LEVELS = 8  # kuantisasi grayscale 0-255 -> 0-7 supaya matriks co-occurrence kecil


def extract_color_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    """Rata-rata Hue/Saturation/Value pada area mask saja (bukan seluruh
    foto), dinormalisasi ke rentang 0-1."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    region = mask > 0
    if not np.any(region):
        region = np.ones(mask.shape, dtype=bool)

    h = hsv[:, :, 0][region].mean() / 179.0
    s = hsv[:, :, 1][region].mean() / 255.0
    v = hsv[:, :, 2][region].mean() / 255.0
    return {"hue": float(h), "saturation": float(s), "value": float(v)}


def _glcm(gray_levels: np.ndarray) -> np.ndarray:
    """Matriks co-occurrence (jarak=1 piksel, arah horizontal)."""
    glcm = np.zeros((GLCM_LEVELS, GLCM_LEVELS), dtype=np.float64)
    left = gray_levels[:, :-1]
    right = gray_levels[:, 1:]
    if left.size == 0:
        return glcm

    pairs = np.stack([left.ravel(), right.ravel()], axis=1)
    unique_pairs, counts = np.unique(pairs, axis=0, return_counts=True)
    for (i, j), count in zip(unique_pairs, counts):
        glcm[i, j] += count

    total = glcm.sum()
    if total > 0:
        glcm /= total
    return glcm


def extract_texture_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    """Fitur tekstur GLCM (contrast, homogeneity, energy, correlation) pada
    bounding box area mask."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        region = gray
    else:
        region = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    quantized = (region.astype(np.float32) / 256.0 * GLCM_LEVELS).astype(np.uint8)
    quantized = np.clip(quantized, 0, GLCM_LEVELS - 1)
    glcm = _glcm(quantized)

    i_idx, j_idx = np.meshgrid(np.arange(GLCM_LEVELS), np.arange(GLCM_LEVELS), indexing="ij")
    contrast = float(np.sum(glcm * (i_idx - j_idx) ** 2))
    homogeneity = float(np.sum(glcm / (1.0 + np.abs(i_idx - j_idx))))
    energy = float(np.sqrt(np.sum(glcm ** 2)))

    mu_i = float(np.sum(i_idx * glcm))
    mu_j = float(np.sum(j_idx * glcm))
    sigma_i = float(np.sqrt(np.sum(glcm * (i_idx - mu_i) ** 2)))
    sigma_j = float(np.sqrt(np.sum(glcm * (j_idx - mu_j) ** 2)))
    if sigma_i > 1e-6 and sigma_j > 1e-6:
        correlation = float(
            np.sum(glcm * (i_idx - mu_i) * (j_idx - mu_j)) / (sigma_i * sigma_j)
        )
    else:
        correlation = 0.0

    contrast_norm = contrast / ((GLCM_LEVELS - 1) ** 2)  # skala ke ~0-1

    return {
        "contrast": contrast_norm,
        "homogeneity": homogeneity,
        "energy": energy,
        "correlation": (correlation + 1.0) / 2.0,  # dari [-1,1] -> [0,1]
    }


def extract_shape_features(mask: np.ndarray) -> dict:
    """Fitur bentuk: circularity, aspect ratio, solidity, kerapatan tepi
    (edge density, dari deteksi tepi Canny -- teknik Kelompok
    Yuni_5/Lado_6/Stenlion_2), dan rasio area."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_ratio = float(np.count_nonzero(mask)) / mask.size

    if not contours:
        return {
            "circularity": 0.0,
            "aspect_ratio": 1.0,
            "solidity": 1.0,
            "edge_density": 0.0,
            "area_ratio": area_ratio,
        }

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = max(w, h) / max(1, min(w, h))

    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = (area / hull_area) if hull_area > 0 else 1.0

    edges = cv2.Canny(mask, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / max(1.0, float(area))

    return {
        "circularity": float(np.clip(circularity, 0, 1)),
        "aspect_ratio": float(aspect_ratio),
        "solidity": float(np.clip(solidity, 0, 1)),
        "edge_density": float(edge_density),
        "area_ratio": float(area_ratio),
    }


def extract_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    """Gabungkan semua fitur (warna + tekstur + bentuk) jadi satu dict fitur."""
    feats = {}
    feats.update(extract_color_features(bgr, mask))
    feats.update(extract_texture_features(bgr, mask))
    feats.update(extract_shape_features(mask))
    return feats
