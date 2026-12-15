# Citra Uji Mandiri

Citra/video yang dicari sendiri (di luar dataset wajib). Hasilnya dilaporkan terpisah dari test set wajib.

Supaya bisa dievaluasi otomatis dengan `uv run python scripts/evaluate_all.py --source custom`,
simpan citra dalam folder bernama kelasnya:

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
Hasil simpanan GUI (`hasil_*.png`, `realtime_*.png`) tetap tersimpan langsung di folder ini.
