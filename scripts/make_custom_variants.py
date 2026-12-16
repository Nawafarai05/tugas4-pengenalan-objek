# pengujian tambahan (E Pengujian poin 4): membuat variasi kondisi dari citra test set
# (pencahayaan, orientasi, jarak, blur, derau, oklusi) ke custom_test/<task>/<label>/<kondisi>__<nama>.jpg.
# Hasilnya dievaluasi dengan: uv run python scripts/evaluate_all.py --source custom
# Anotasi bbox hanya dipakai di sini untuk menaruh penutup (oklusi) saat MEMBUAT data, bukan saat inferensi.
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

DATASET_DIR = Path("dataset")
CUSTOM_DIR = Path("custom_test")
TASK_FOLDERS = {"rps": "rock-paper-scissors", "cards": "playing-cards"}
MAX_SIDE = 640  # citra RPS ada yang 2926 px; diperkecil supaya ukuran repo tetap wajar
JPEG_QUALITY = 80


def read_image(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def limit_size(img: np.ndarray) -> np.ndarray:
    scale = MAX_SIDE / max(img.shape[:2])
    if scale >= 1:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def border_color(img: np.ndarray) -> tuple:
    # warna rata-rata tepi citra, dipakai sebagai latar saat rotasi / pengecilan
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return tuple(int(v) for v in edge.mean(axis=0))


# ---- variasi kondisi; semuanya deterministik (seed tetap) agar bisa direproduksi ----
def v_gelap(img, box, rng):
    return cv2.convertScaleAbs(img, alpha=0.4, beta=0)  # simulasi ruangan redup


def v_terang(img, box, rng):
    return cv2.convertScaleAbs(img, alpha=1.5, beta=50)  # simulasi overexposure


def v_rotasi(img, box, rng):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=border_color(img))


def v_blur(img, box, rng):
    sigma = 0.006 * max(img.shape[:2])  # ~4 px pada citra 700 px (kamera tidak fokus / bergerak)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def v_derau(img, box, rng):
    noise = rng.normal(0, 25, img.shape)  # derau Gaussian sigma 25 (sensor pada cahaya rendah)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def v_oklusi(img, box, rng):
    # tutup 40% sisi kanan objek dengan bidang abu-abu (objek tertutup sebagian)
    out = img.copy()
    x1, y1, x2, y2 = box
    cut = int(x2 - 0.4 * (x2 - x1))
    cv2.rectangle(out, (cut, y1), (x2, y2), (128, 128, 128), -1)
    return out


def v_jauh(img, box, rng):
    # objek tampak lebih kecil: citra diperkecil 50% lalu diletakkan di tengah kanvas berukuran asli
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img, border_color(img))
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return canvas


VARIANTS = {
    "asli": lambda img, box, rng: img,  # pembanding: citra sama tanpa perubahan (juga disimpan JPEG)
    "gelap": v_gelap,
    "terang": v_terang,
    "rotasi30": v_rotasi,
    "blur": v_blur,
    "derau": v_derau,
    "oklusi": v_oklusi,
    "jauh": v_jauh,
}


def pick_images(task: str, per_class: int | None) -> list[dict]:
    # RPS: seluruh test set; kartu: per_class citra pertama tiap kelas agar ukuran repo tidak membengkak
    ann = DATASET_DIR / TASK_FOLDERS[task] / "test" / "annotations.csv"
    with open(ann, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    chosen, count = [], {}
    seen = set()
    for r in rows:
        if r["filename"] in seen:  # satu baris anotasi pertama per citra
            continue
        seen.add(r["filename"])
        c = r["class_name"]
        if per_class is not None and count.get(c, 0) >= per_class:
            continue
        count[c] = count.get(c, 0) + 1
        chosen.append(r)
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Buat citra uji tambahan dengan variasi kondisi")
    parser.add_argument("--cards-per-class", type=int, default=1)
    args = parser.parse_args()

    rng = np.random.default_rng(4073)
    for task, per_class in (("rps", None), ("cards", args.cards_per_class)):
        rows = pick_images(task, per_class)
        img_dir = DATASET_DIR / TASK_FOLDERS[task] / "test" / "images"
        for r in rows:
            img = read_image(img_dir / r["filename"])
            ih, iw = img.shape[:2]
            cx, cy = float(r["x_center"]) * iw, float(r["y_center"]) * ih
            bw, bh = float(r["width_norm"]) * iw, float(r["height_norm"]) * ih
            scale = min(1.0, MAX_SIDE / max(ih, iw))
            box = [int(round(v * scale)) for v in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)]
            img = limit_size(img)

            out_dir = CUSTOM_DIR / task / r["class_name"]
            out_dir.mkdir(parents=True, exist_ok=True)
            for name, fn in VARIANTS.items():
                out = fn(img, box, rng)
                ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                buf.tofile(str(out_dir / f"{name}__{Path(r['filename']).stem}.jpg"))
        print(f"[{task}] {len(rows)} citra x {len(VARIANTS)} kondisi = {len(rows) * len(VARIANTS)} file")


if __name__ == "__main__":
    main()
