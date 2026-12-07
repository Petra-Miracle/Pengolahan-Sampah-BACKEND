"""
Klasifikasi fitur -> kelas sampah.

STATUS: HEURISTIK BERBASIS DOMAIN KNOWLEDGE, BUKAN MODEL TERLATIH.

Roadmap (ROADMAP-PEMBANGUNAN-SISTEM.md, Fase 1) merencanakan
klasifikasi dengan KNN/SVM/Random Forest yang dilatih dari dataset
citra sampah asli. Dataset itu belum ada, jadi modul ini memakai
algoritma yang strukturnya sama dengan Nearest Centroid / 1-NN --
tapi "centroid" tiap kelas di REFERENCE_CENTROIDS di bawah BUKAN
hasil training, melainkan perkiraan manual berdasarkan sifat umum
tiap material (reflektivitas, saturasi warna, kekasaran tekstur,
keteraturan bentuk). Ini jauh lebih baik daripada tebakan acak
(dummy sebelumnya), tapi akurasinya tetap terbatas dan HARUS
digantikan dengan centroid/model yang benar-benar dilatih begitu
dataset Fase 1 tersedia -- cukup ganti isi REFERENCE_CENTROIDS atau
seluruh fungsi classify_features() ini, karena fitur yang dipakai
(lihat model/features.py) sudah dirancang sama dengan rencana
training di Colab.
"""

import math

FEATURE_WEIGHTS = {
    "hue": 0.5,
    "saturation": 1.5,
    "value": 1.0,
    "contrast": 1.5,
    "homogeneity": 1.5,
    "energy": 1.0,
    "correlation": 0.8,
    "circularity": 1.0,
    "aspect_ratio": 0.5,
    "solidity": 1.0,
    "edge_density": 0.8,
}

# Perkiraan manual (BUKAN hasil training) -- lihat docstring modul.
REFERENCE_CENTROIDS = {
    "organik": {
        "hue": 0.30, "saturation": 0.45, "value": 0.45,
        "contrast": 0.35, "homogeneity": 0.55, "energy": 0.35, "correlation": 0.55,
        "circularity": 0.35, "aspect_ratio": 1.8, "solidity": 0.75, "edge_density": 0.9,
    },
    "plastik": {
        "hue": 0.55, "saturation": 0.55, "value": 0.65,
        "contrast": 0.15, "homogeneity": 0.80, "energy": 0.55, "correlation": 0.60,
        "circularity": 0.65, "aspect_ratio": 1.6, "solidity": 0.90, "edge_density": 0.40,
    },
    "kertas": {
        "hue": 0.12, "saturation": 0.25, "value": 0.70,
        "contrast": 0.30, "homogeneity": 0.55, "energy": 0.40, "correlation": 0.50,
        "circularity": 0.50, "aspect_ratio": 1.5, "solidity": 0.70, "edge_density": 0.60,
    },
    "logam": {
        "hue": 0.50, "saturation": 0.15, "value": 0.75,
        "contrast": 0.10, "homogeneity": 0.85, "energy": 0.60, "correlation": 0.65,
        "circularity": 0.60, "aspect_ratio": 2.0, "solidity": 0.85, "edge_density": 0.30,
    },
    "kaca": {
        "hue": 0.45, "saturation": 0.20, "value": 0.80,
        "contrast": 0.20, "homogeneity": 0.75, "energy": 0.50, "correlation": 0.60,
        "circularity": 0.65, "aspect_ratio": 2.2, "solidity": 0.88, "edge_density": 0.35,
    },
    "b3": {
        "hue": 0.02, "saturation": 0.30, "value": 0.25,
        "contrast": 0.40, "homogeneity": 0.45, "energy": 0.30, "correlation": 0.45,
        "circularity": 0.40, "aspect_ratio": 1.7, "solidity": 0.75, "edge_density": 0.70,
    },
}


def _distance(feats: dict, centroid: dict) -> float:
    total = 0.0
    for key, weight in FEATURE_WEIGHTS.items():
        a = feats.get(key, 0.0)
        b = centroid.get(key, 0.0)
        if key == "aspect_ratio":
            a, b = a / 3.0, b / 3.0  # skalakan ke sekitar 0-1 seperti fitur lain
        total += weight * (a - b) ** 2
    return math.sqrt(total)


def classify_features(feats: dict):
    """1-Nearest-Centroid: kembalikan (kelas_key, confidence 0-1).

    Confidence dihitung dari seberapa jauh kelas terdekat dibanding
    rata-rata kelas lain (makin dekat centroid terdekat dan makin
    jauh centroid lainnya, makin tinggi confidence) -- bukan
    probabilitas Bayesian, cuma ukuran "seberapa yakin" yang wajar
    secara intuitif, dan dibatasi ke rentang [0.35, 0.95] supaya
    tidak pernah mengklaim 100% yakin dari heuristik ini.
    """
    distances = {
        kelas: _distance(feats, centroid) for kelas, centroid in REFERENCE_CENTROIDS.items()
    }
    nearest = min(distances, key=distances.get)

    nearest_dist = distances[nearest]
    others = [d for k, d in distances.items() if k != nearest]
    mean_other = sum(others) / len(others) if others else nearest_dist

    if mean_other <= 1e-6:
        confidence = 0.5
    else:
        confidence = 1.0 - (nearest_dist / (nearest_dist + mean_other))
    confidence = max(0.35, min(0.95, confidence))

    return nearest, round(confidence, 2)
