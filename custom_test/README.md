
# Citra Uji Tambahan

Citra di luar test set wajib. Hasilnya dilaporkan terpisah dari test set wajib (`results/custom/`).

## 1. Variasi kondisi (dibuat otomatis)

`scripts/make_custom_variants.py` membuat 7 variasi kondisi dari test set
(gelap, terang, rotasi30, blur, derau, oklusi, jauh) ditambah `asli` sebagai pembanding:
seluruh 69 citra RPS dan 1 citra per kelas kartu (52 citra).

```powershell
uv run python scripts/make_custom_variants.py          # buat ulang citra (seed tetap, hasil sama)
uv run python scripts/evaluate_all.py --source custom  # evaluasi + accuracy per kondisi (kondisi_*.csv)
```

Nama file berformat `<kondisi>__<nama asli>.jpg`; awalan sebelum `__` dipakai untuk
merangkum accuracy per kondisi.

## 2. Citra/foto sendiri

Simpan dalam folder bernama kelasnya. Beri awalan kondisi supaya ikut dirangkum per kondisi,
misalnya `foto-redup__001.jpg`:

```text
custom_test/
├── rps/
│   ├── paper/      *.jpg
│   ├── rock/       *.jpg
│   └── scissors/   *.jpg
└── cards/
    ├── AH/         *.jpg
    ├── 10C/        *.jpg
    └── ...         (nama folder = label kelas di data.yaml)
```

Nama folder hanya dipakai sebagai ground truth untuk evaluasi, tidak diberikan ke model.

## 3. Snapshot real-time (tab 2 GUI)

Tombol **Ambil Snapshot** menyimpan ke `custom_test/realtime/<task>/`:

- `realtime_<task>_<kondisi>_<waktu>.png`: frame dengan bounding box, label, confidence, dan FPS.
- `realtime_<task>_<kondisi>_<waktu>_raw.png`: frame mentah tanpa anotasi. Bisa dipindah ke
  `custom_test/<task>/<label>/` untuk ikut dievaluasi dengan metode klasik.

Folder `realtime/` tidak dibaca oleh `evaluate_all.py`.

Hasil simpanan tab 1 GUI (`hasil_*.png`) tetap tersimpan langsung di folder ini.
