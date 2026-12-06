# Backend -- Sistem Klasifikasi Sampah

Backend FastAPI untuk sistem klasifikasi sampah, dipisah jadi repo
sendiri supaya bisa dideploy langsung sebagai **Vercel Function
(Python)**. Frontend-nya ada di repo terpisah
(`Prototype-Image-Processing`, folder `WebApp/frontend`), juga
dideploy di Vercel.

Model klasifikasi di sini masih **dummy** (lihat `model/classifier.py`)
sehingga alur lengkap -- upload/kamera dari frontend -> backend ->
hasil -> feedback -- sudah bisa didemokan sebelum model asli (Fase 1
roadmap) selesai dilatih.

## Struktur

```
Pengolahan-Sampah-BACKEND/
  main.py              # Entrypoint FastAPI (instance `app`) -- nama & posisi file ini
                        # dikenali otomatis oleh Vercel sebagai entrypoint Python
  model/
    classifier.py      # Logika klasifikasi (DUMMY, ganti dengan model asli nanti)
  neon.ts               # Deklarasi service Neon (dipakai CLI `neon`, lihat di bawah)
  requirements.txt
  .gitignore
```

Tidak perlu `vercel.json` -- Vercel mendeteksi `main.py` + `requirements.txt`
secara otomatis (zero-config) selama variabel FastAPI di dalamnya tetap
bernama `app`.

## Database Neon sudah terhubung

Project ini sudah ditautkan ke project Neon **Pengolahan-Sampah**
(`jolly-firefly-28855566`, branch `production`) lewat Neon CLI
(`neon init` + `neon deploy`). Ini menulis:

- `.neon` -- link project (gitignored).
- `neon.ts` -- deklarasi service (`postgres`), boleh di-commit.
- `.env.local` -- `DATABASE_URL` (pooled) + `DATABASE_URL_UNPOOLED` hasil
  `neon deploy`, **gitignored, jangan di-commit**.
- `node_modules/`, `package.json` -- dependensi CLI Neon untuk `neon.ts`
  (bukan dependensi backend Python), gitignored.

Kalau connection string perlu diperbarui (mis. setelah reset branch),
jalankan `neon deploy` lagi di folder ini -- akan menulis ulang
`.env.local`.

## Menjalankan secara lokal

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn main:app --reload
```

Backend jalan di `http://localhost:8000`. Dokumentasi endpoint otomatis
di `http://localhost:8000/docs`. `main.py` otomatis load `.env.local`
(lewat `python-dotenv`) saat start, jadi `DATABASE_URL` dari Neon
langsung terbaca -- cek `/api/health`, field `"storage"` harus
`"postgres"`. Kalau `.env.local` dihapus atau `DATABASE_URL` kosong,
backend otomatis fallback ke SQLite lokal (`data/feedback.db`) supaya
tetap bisa dites tanpa database cloud.

## Konfigurasi (environment variables)

| Variable | Default | Kegunaan |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:5500,http://127.0.0.1:5500` | Daftar origin frontend yang diizinkan CORS, dipisah koma. **Wajib diisi dengan domain frontend asli di Vercel** (mis. `https://nama-kelompok.vercel.app`) lewat Project Settings -> Environment Variables. |
| `DATABASE_URL` | Diisi otomatis dari `.env.local` (Neon, lihat di atas) | Connection string Postgres. Kalau diisi, feedback disimpan permanen di Postgres. Pakai connection string yang **pooled** (hostname ada suffix `-pooler`), bukan direct, karena ini dipakai di runtime serverless/request-per-koneksi. Di Vercel, diisi otomatis kalau pasang integrasi **Neon** dari Vercel Marketplace ke project ini (lihat bawah). |
| `FEEDBACK_DB_PATH` | `data/feedback.db` | Hanya dipakai kalau `DATABASE_URL` kosong (mode SQLite lokal). Lokasi file database SQLite. |

## Deploy ke Vercel

1. Push repo ini ke GitHub (repo baru, terpisah dari `Prototype-Image-Processing`).
2. Di dashboard Vercel: **Add New -> Project**, import repo ini. Vercel akan otomatis mengenali `main.py` sebagai Python Function (tidak perlu pilih framework manual).
3. Set database: project Neon-nya sudah ada (`Pengolahan-Sampah`, lihat di atas). Tinggal salin nilai `DATABASE_URL` (yang **pooled**) dari `.env.local` ke Project Settings -> Environment Variables di Vercel. Alternatif: pasang integrasi **Storage -> Marketplace Database Providers -> Neon** di Vercel supaya Vercel yang mengisi `DATABASE_URL` otomatis (ini akan membuat project Neon baru yang terpisah, bukan `Pengolahan-Sampah`).
4. Tambahkan env var `ALLOWED_ORIGINS` di Project Settings -> Environment Variables, isi dengan URL frontend yang sudah live di Vercel.
5. Deploy. Cek `https://<nama-project>.vercel.app/api/health` -- field `"storage"` harus bernilai `"postgres"` (kalau masih `"sqlite"`, berarti `DATABASE_URL` belum terpasang dengan benar).
6. Update `config.js` di repo frontend supaya `API_BASE_URL` menunjuk ke URL backend ini.

## Mengganti model dummy dengan model asli (setelah Fase 1 selesai)

Edit `model/classifier.py`:
1. Load `model.pkl` + `label_encoder.pkl` (hasil `joblib.dump` dari
   Colab) sekali di level modul, bukan di dalam fungsi.
2. Ganti isi `classify_image()` supaya memanggil fungsi ekstraksi
   fitur (warna, GLCM tekstur, bentuk) yang **identik** dengan yang
   dipakai saat training -- lihat catatan di roadmap
   (`ROADMAP-PEMBANGUNAN-SISTEM.md` di repo `Prototype-Image-Processing`).
3. Pertahankan bentuk dictionary yang dikembalikan (`kelas`, `label`,
   `warna_tempat_sampah`, `deskripsi`, `confidence`, `mask_url`) supaya
   frontend tidak perlu diubah.
