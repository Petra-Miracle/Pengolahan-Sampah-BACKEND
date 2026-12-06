"""
Modul klasifikasi sampah.

STATUS: DUMMY / PLACEHOLDER (skeleton Fase 2 roadmap).

`classify_image()` di bawah ini BELUM memakai model asli — masih
mengembalikan hasil acak, supaya alur end-to-end (kamera/upload ->
backend -> tampilan hasil di frontend) bisa diuji dan didemokan
sebelum model hasil training di Colab (Fase 1 roadmap) tersedia.

Saat model asli sudah ada, ganti isi fungsi ini dengan:
1. Load `model.pkl` dan `label_encoder.pkl` (joblib.load) SEKALI saat
   startup modul ini (bukan tiap request) -- taruh di luar fungsi.
2. Panggil fungsi ekstraksi fitur yang IDENTIK dengan yang dipakai
   saat training di Colab (warna, tekstur GLCM, bentuk). Ini poin
   kritis yang sudah dicatat di ROADMAP-PEMBANGUNAN-SISTEM.md baris 53
   -- kalau berbeda sedikit saja, prediksi di web app tidak akan
   cocok dengan hasil evaluasi di Colab.
3. `model.predict_proba(fitur)` -> ambil kelas dengan confidence
   tertinggi, decode label lewat `label_encoder.inverse_transform`.
4. Isi `mask_url` dengan hasil visualisasi segmentasi (baris 68
   roadmap) kalau mau ditampilkan ke pengguna.

Kontrak return value `classify_image()` (dict dengan key: kelas,
label, warna_tempat_sampah, deskripsi, confidence, mask_url) HARUS
dipertahankan supaya frontend tidak perlu diubah saat model asli
dipasang.
"""

import random
from io import BytesIO

from PIL import Image

# Daftar kelas sementara -- sesuaikan dengan kelas final hasil Fase 1
# (harus persis sama urutan/nama dengan label_encoder yang dipakai saat training).
CLASSES = [
    {
        "key": "organik",
        "label": "Organik",
        "warna_tempat_sampah": "Hijau",
        "deskripsi": "Sisa makanan, daun, ranting -- bisa dikompos.",
    },
    {
        "key": "plastik",
        "label": "Anorganik - Plastik",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Botol/kemasan plastik -- bisa didaur ulang.",
    },
    {
        "key": "kertas",
        "label": "Anorganik - Kertas",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Kertas, kardus, koran -- bisa didaur ulang.",
    },
    {
        "key": "logam",
        "label": "Anorganik - Logam",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Kaleng, tutup botol logam -- bisa didaur ulang.",
    },
    {
        "key": "kaca",
        "label": "Anorganik - Kaca",
        "warna_tempat_sampah": "Kuning",
        "deskripsi": "Botol/pecahan kaca -- daur ulang khusus, hati-hati pecahan tajam.",
    },
    {
        "key": "b3",
        "label": "B3 (Bahan Berbahaya)",
        "warna_tempat_sampah": "Merah",
        "deskripsi": "Baterai, elektronik, bahan kimia -- perlu penanganan khusus, jangan dicampur.",
    },
]


def classify_image(image_bytes: bytes) -> dict:
    """Klasifikasikan satu gambar sampah.

    DUMMY: hanya memvalidasi gambar bisa dibuka, lalu mengembalikan
    kelas acak dengan confidence acak. Lihat docstring modul untuk
    cara mengganti dengan model asli.
    """
    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify()
    except Exception as exc:
        raise ValueError("Bukan file gambar yang valid") from exc

    kelas = random.choice(CLASSES)
    confidence = round(random.uniform(0.55, 0.98), 2)

    return {
        "kelas": kelas["key"],
        "label": kelas["label"],
        "warna_tempat_sampah": kelas["warna_tempat_sampah"],
        "deskripsi": kelas["deskripsi"],
        "confidence": confidence,
        "mask_url": None,  # TODO: isi dengan hasil segmentasi (baris 68 roadmap)
    }
