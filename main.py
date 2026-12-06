"""
Backend API -- Sistem Klasifikasi Sampah.

Berdiri sendiri (dipisah dari repo Project-Prototype) supaya bisa
dideploy sebagai Vercel Function Python. Endpoint klasifikasi masih
memakai model dummy (lihat model/classifier.py) supaya alur
kamera/upload -> backend -> hasil sudah bisa didemokan sebelum model
asli (Fase 1 roadmap) selesai dilatih.

Entrypoint ini sengaja bernama `main.py` dengan instance FastAPI
bernama `app` di level modul, karena itu salah satu nama file yang
otomatis dikenali Vercel sebagai entrypoint Python (lihat README.md).

Jalankan lokal:
    pip install -r requirements.txt
    uvicorn main:app --reload

Dokumentasi otomatis endpoint tersedia di http://localhost:8000/docs
"""

import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model.classifier import CLASSES, classify_image

BASE_DIR = Path(__file__).resolve().parent

# .env.local -- ditulis otomatis oleh `neon deploy` (lihat README). Di Vercel
# file ini tidak ada dan env var sudah diinjeksi langsung, jadi load_dotenv
# tidak berefek apa-apa di sana.
load_dotenv(BASE_DIR / ".env.local")
load_dotenv(BASE_DIR / ".env")

# Domain frontend yang boleh memanggil API ini. Diisi lewat environment
# variable ALLOWED_ORIGINS (dipisah koma) di Vercel Project Settings ->
# Environment Variables, mis.:
#   ALLOWED_ORIGINS=https://nama-kelompok.vercel.app
# Default di bawah ini hanya untuk pengembangan lokal (frontend dijalankan
# dengan `python -m http.server 5500`), BUKAN untuk production.
_default_dev_origins = "http://localhost:5500,http://127.0.0.1:5500"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", _default_dev_origins).split(",")
    if origin.strip()
]

# ---------------------------------------------------------------------------
# Penyimpanan feedback.
#
# - Kalau env var DATABASE_URL terisi (connection string Postgres dari Neon,
#   dipasang via Vercel Marketplace -> Neon integration, gunakan yang
#   "pooled"/ada suffix -pooler di hostname) -> feedback disimpan permanen
#   di Postgres. Ini wajib dipakai begitu dideploy ke Vercel, karena
#   filesystem Vercel Function bersifat sementara (tidak ada disk persisten,
#   tidak terjamin instance yang sama dipakai lagi tiap request).
# - Kalau DATABASE_URL tidak diisi (mis. saat development lokal) -> fallback
#   ke SQLite file lokal, supaya tidak perlu setup database cloud cuma
#   untuk coba-coba di laptop sendiri.
# ---------------------------------------------------------------------------

DATABASE_URL = os.environ.get("DATABASE_URL")
SQLITE_PATH = Path(os.environ.get("FEEDBACK_DB_PATH", BASE_DIR / "data" / "feedback.db"))

if DATABASE_URL:
    import psycopg2
    import psycopg2.extras

    @contextmanager
    def _get_conn():
        conn = psycopg2.connect(DATABASE_URL)
        try:
            yield conn
        finally:
            conn.close()

    def _init_db():
        with _get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id_prediksi TEXT PRIMARY KEY,
                    benar BOOLEAN NOT NULL,
                    waktu DOUBLE PRECISION NOT NULL
                )
                """
            )
            conn.commit()

    def _simpan_feedback(id_prediksi: str, benar: bool, waktu: float):
        with _get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO feedback (id_prediksi, benar, waktu)
                VALUES (%s, %s, %s)
                ON CONFLICT (id_prediksi) DO UPDATE
                    SET benar = EXCLUDED.benar, waktu = EXCLUDED.waktu
                """,
                (id_prediksi, benar, waktu),
            )
            conn.commit()

else:
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)

    def _init_db():
        conn = sqlite3.connect(SQLITE_PATH)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id_prediksi TEXT PRIMARY KEY,
                benar INTEGER NOT NULL,
                waktu REAL NOT NULL
            )
            """
        )
        conn.commit()
        conn.close()

    def _simpan_feedback(id_prediksi: str, benar: bool, waktu: float):
        conn = sqlite3.connect(SQLITE_PATH)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO feedback (id_prediksi, benar, waktu) VALUES (?, ?, ?)",
                (id_prediksi, int(benar), waktu),
            )
            conn.commit()
        finally:
            conn.close()


_init_db()

app = FastAPI(title="API Klasifikasi Sampah", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FeedbackIn(BaseModel):
    id_prediksi: str
    benar: bool


@app.get("/api/health")
def health():
    return {"status": "ok", "storage": "postgres" if DATABASE_URL else "sqlite"}


@app.get("/api/classes")
def get_classes():
    """Daftar kelas sampah beserta keterangan singkatnya (untuk ditampilkan di UI)."""
    return CLASSES


@app.post("/api/classify")
async def classify(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File harus berupa gambar")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(400, "File gambar kosong")

    try:
        result = classify_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # pragma: no cover - guard rail untuk skeleton
        raise HTTPException(500, f"Gagal memproses gambar: {exc}") from exc

    result["id_prediksi"] = str(uuid.uuid4())
    return result


@app.post("/api/feedback")
async def feedback(payload: FeedbackIn):
    """Simpan feedback pengguna (Ya/Tidak benar) -- dipakai untuk evaluasi
    dan retraining di kemudian hari (Fase 7 roadmap).
    """
    _simpan_feedback(payload.id_prediksi, payload.benar, time.time())
    return {"status": "tersimpan"}
