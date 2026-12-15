# Tugas 4 IF4073 Pemrosesan Citra Digital
## Pengenalan Objek dengan Metode Klasik dan Deep Learning (YOLO)

Aplikasi berbasis GUI Python untuk melakukan pengenalan objek pada dua permasalahan:
1. **Gestur Batu, Gunting, dan Kertas (*Rock-Paper-Scissors*)** — 3 kelas (`paper`, `rock`, `scissors`).
2. **Kartu Remi (*Playing Cards*)** — 52 kelas kartu standar (`10C`, `AH`, `KS`, dll.).

Setiap permasalahan dapat dijalankan menggunakan **Metode Klasik** maupun **Deep Learning (YOLO11n)**, serta dilengkapi fitur deteksi **Real-Time Webcam** berbasis YOLO.

Metode klasik yang dipakai:
* **Gestur RPS** — *sliding window* multi-skala (disaring warna kulit YCrCb), detektor tangan HOG + LinearSVC dengan *hard negative mining*, verifikasi kandidat dengan RBF-SVM, lalu klasifikasi gestur HOG + RBF-SVM.
* **Kartu remi** — segmentasi area putih + tepi Canny, pemilihan kontur berdasarkan rasio & kerapian persegi panjang, *perspective warp* ke posisi potrait, lalu HOG pojok indeks + HOG seluruh kartu + warna tinta, diklasifikasi LinearSVC 52 kelas (kedua pojok kartu dipakai).

---

## Struktur Repositori

```text
tugas4-pengenalan-objek/
├── artifacts/                # Model terlatih & artefak siap pakai (tanpa perlu training ulang)
│   ├── rps_classical.joblib
│   ├── cards_classical.joblib
│   ├── rps_yolo_best.pt
│   ├── cards_yolo_best.pt
│   └── yolo_config.json
├── src/                      # Kode sumber inti & GUI terpadu
│   ├── classical_rps.py      # Pipeline klasik gestur tangan
│   ├── classical_cards.py    # Pipeline klasik kartu remi (52 kelas)
│   ├── yolo_detector.py      # Wrapper inferensi & webcam YOLO
│   └── gui.py                # Aplikasi GUI utama (Tkinter)
├── scripts/                  # Skrip utilitas (audit dataset, training, dan evaluasi)
│   ├── check_dataset.py
│   ├── train_rps.py
│   ├── train_cards.py
│   ├── train_yolo.py
│   └── evaluate_all.py
├── custom_test/              # Sampel citra/video uji mandiri di luar dataset wajib (lihat custom_test/README.md)
├── results/                  # Keluaran evaluate_all.py: summary, confusion matrix, contoh prediksi
├── dataset/                  # Dataset wajib hasil ekstrak (tidak di-commit, lihat bagian evaluasi)
├── pyproject.toml            # Daftar dependensi proyek
├── uv.lock                   # Lockfile versi paket Python
└── README.md
```

---

## Prasyarat Sistem & Dependensi

* **Sistem Operasi:** Windows 10/11, Linux, atau macOS
* **Python:** Versi `3.11` (otomatis dikelola oleh `uv`)
* **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
* **Library Utama:**
  * `opencv-python` (pengolahan citra, morfologi, deteksi tepi, *perspective transform*, akses kamera)
  * `numpy` (komputasi matriks dan array citra)
  * `scikit-image` (ekstraksi & visualisasi fitur HOG)
  * `scikit-learn` (klasifikasi LinearSVC & RBF-SVM, *feature scaling*)
  * `ultralytics` (inferensi dan evaluasi model deteksi objek `YOLO11n`)
  * `pillow`, `matplotlib`, `seaborn`, `pandas`, `pyyaml` (visualisasi GUI dan evaluasi metrik)

---

## Panduan Instalasi & Menjalankan Program (Setelah `git pull`)

Seluruh model dan artefak inferensi sudah tersedia di folder `artifacts/`, sehingga **tidak perlu melakukan pelatihan ulang** untuk menjalankan aplikasi GUI.

### 1. Instal `uv` (Lewati jika sudah terpasang)
Buka terminal (PowerShell di Windows) lalu jalankan:
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
*(Tutup dan buka kembali terminal jika perintah `uv` belum dikenali).*

### 2. Clone / Pull Repositori
```bash
git clone <URL_REPOSITORI_GITHUB>
cd tugas4-pengenalan-objek
```
*(Jika sudah pernah clone sebelumnya, cukup jalankan `git pull origin main` di dalam folder proyek).*

### 3. Sinkronisasi Lingkungan Python dengan `uv sync`
Jalankan perintah berikut di folder *root* proyek untuk membuat *virtual environment* (`.venv`) dan memasang seluruh dependensi sesuai `uv.lock`:
```bash
uv sync
```
*(Catatan: Jika koneksi internet lambat saat mengunduh PyTorch/Ultralytics, naikkan batas waktu terlebih dahulu di PowerShell dengan `$env:UV_HTTP_TIMEOUT = 600` sebelum menjalankan `uv sync`).*

### 4. Jalankan Aplikasi GUI Utama
```bash
uv run python src/gui.py
```

---

## Cara Menggunakan Aplikasi GUI

1. **Tab 1 — Pengenalan Citra (Klasik vs YOLO):**
   * Klik **Pilih Citra...** untuk memuat gambar gestur tangan atau kartu remi (`.jpg`, `.png`, dll.).
   * Pilih **Permasalahan** (`rps` untuk batu-gunting-kertas atau `cards` untuk kartu remi) dan **Metode** (`classical` atau `yolo`).
   * Aplikasi akan menampilkan citra asli, hasil pemrosesan antara (masker kulit + kandidat jendela + visualisasi HOG untuk gestur; kontur kartu, hasil *perspective warp*, dan visualisasi HOG pojok & seluruh kartu untuk kartu remi), hasil deteksi beserta *bounding box*, label kelas, *confidence score*, dan waktu pemrosesan (`ms`).
   * Klik **Simpan Hasil PNG** untuk menyimpan gabungan ketiga panel visualisasi ke folder `custom_test/`.

2. **Tab 2 — Deteksi Real-Time Webcam (YOLO Bonus):**
   * Pilih **Permasalahan** (`rps` atau `cards`) dan **Index Kamera** (`0` untuk webcam bawaan laptop).
   * Klik **Mulai Kamera** untuk mendeteksi gestur atau kartu remi secara *real-time*.
   * Klik **Ambil Snapshot** untuk menyimpan tangkapan layar hasil deteksi langsung ke folder `custom_test/`.

---

## Menjalankan Skrip Evaluasi & Pelatihan Ulang (Opsional)

Jika ingin menjalankan pengujian massal pada seluruh `test` set dataset wajib, ekstrak terlebih dahulu `IF4073-Tugas4-Dataset.zip` di *root* proyek lalu ganti nama folder `IF4073-Tugas4-Dataset/` menjadi `dataset/` sehingga strukturnya menjadi:
* `dataset/rock-paper-scissors/` (`train/`, `valid/`, `test/`, `data.yaml`)
* `dataset/playing-cards/` (`train/`, `valid/`, `test/`, `data.yaml`)

Lalu jalankan perintah berikut dari *root* proyek:
```bash
# Mengecek kelengkapan jumlah citra dataset
uv run python scripts/check_dataset.py

# Melatih ulang metode klasik (opsional)
uv run python scripts/train_rps.py
uv run python scripts/train_cards.py

# Melatih ulang model YOLO (opsional)
uv run python scripts/train_yolo.py

# Menjalankan evaluasi seluruh metrik test set (Accuracy, Macro F1, Confusion Matrix, waktu, mAP)
uv run python scripts/evaluate_all.py

# Evaluasi citra uji mandiri di custom_test/ (dilaporkan terpisah)
uv run python scripts/evaluate_all.py --source custom
```

Semua skrip memakai path relatif, jadi jalankan dari *root* proyek. Hasil evaluasi tersimpan di `results/test/` (atau `results/custom/`):
`summary.csv`/`summary.json` (tabel perbandingan + info perangkat), `predictions_<task>_<metode>.csv`,
`confusion_<task>_<metode>.png`, dan `examples/<task>_<metode>/` berisi contoh `benar_*`, `salah_*`, serta `gagal_deteksi_*`.