# evaluasi bagian E: accuracy, macro F1, confusion matrix, waktu proses, mAP YOLO,
# dan contoh prediksi benar/salah/gagal deteksi untuk laporan.
#
# pemakaian (dari root proyek):
#   uv run python scripts/evaluate_all.py                    # test set wajib, semua task & metode
#   uv run python scripts/evaluate_all.py --task rps         # hanya satu task
#   uv run python scripts/evaluate_all.py --source custom    # citra mandiri di custom_test/ (dilaporkan terpisah)
import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # tanpa jendela, cukup simpan PNG
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classical_cards import ALL_52_CLASSES, ClassicalCardRecognizer
from src.classical_rps import RPS_CLASSES, ClassicalRPSRecognizer
from src.yolo_detector import YOLODetector

DATASET_DIR = Path("dataset")
ARTIFACTS_DIR = Path("artifacts")
CUSTOM_DIR = Path("custom_test")
RESULTS_DIR = Path("results")
NO_DET = "NO_DETECTION"  # label untuk YOLO yang tidak mendeteksi apa pun, dihitung sebagai prediksi salah (E5)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TASKS = {
    "rps": {"folder": "rock-paper-scissors", "classes": RPS_CLASSES, "classical": "rps_classical.joblib"},
    "cards": {"folder": "playing-cards", "classes": ALL_52_CLASSES, "classical": "cards_classical.joblib"},
}


def read_image(path: Path) -> np.ndarray:
    # imdecode supaya aman untuk path berisi karakter non-ASCII di Windows
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def load_class_names(task: str) -> list[str]:
    yaml_path = DATASET_DIR / TASKS[task]["folder"] / "data.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    # pengaman: urutan kelas di kode klasik harus sama dengan data.yaml, kalau tidak label akan tertukar
    if names != TASKS[task]["classes"]:
        raise ValueError(f"Urutan kelas {task} di kode tidak sama dengan {yaml_path}")
    return names


def load_samples(task: str, source: str) -> list[tuple[Path, str]]:
    # ground truth hanya dibaca untuk evaluasi, tidak pernah diberikan ke predictor (E3)
    samples = []
    if source == "test":
        names = load_class_names(task)
        split_dir = DATASET_DIR / TASKS[task]["folder"] / "test"
        for img_path in sorted((split_dir / "images").iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            line = (split_dir / "labels" / f"{img_path.stem}.txt").read_text(encoding="utf-8").strip().splitlines()[0]
            samples.append((img_path, names[int(line.split()[0])]))
    else:
        # citra mandiri: custom_test/<task>/<label>/<file>, label diambil dari nama folder
        for label_dir in sorted((CUSTOM_DIR / task).glob("*")):
            if not label_dir.is_dir():
                continue
            if label_dir.name not in TASKS[task]["classes"]:
                print(f"  [skip] folder {label_dir} bukan nama kelas {task}")
                continue
            for img_path in sorted(label_dir.iterdir()):
                if img_path.suffix.lower() in IMG_EXTS:
                    samples.append((img_path, label_dir.name))
    return samples


class ClassicalRunner:
    def __init__(self, task: str):
        recognizer_cls = ClassicalRPSRecognizer if task == "rps" else ClassicalCardRecognizer
        self.rec = recognizer_cls(ARTIFACTS_DIR / TASKS[task]["classical"])

    def predict(self, img):
        res = self.rec.predict(img, build_visuals=False)
        return res["label"], res["confidence"]

    def visualize(self, img):
        # citra + bbox hasil klasik, digabung dengan citra pemrosesan antara
        res = self.rec.predict(img, build_visuals=True)
        vis = img.copy()
        x1, y1, x2, y2 = res["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (220, 110, 0), 3)
        return hstack_same_height([vis, res["intermediate_image"]])


class YoloRunner:
    def __init__(self, cfg: dict):
        self.det = YOLODetector(cfg["weights"], conf_threshold=cfg["conf_threshold"], iou_threshold=cfg["iou_threshold"])

    def predict(self, img):
        # annotate=False supaya waktu yang diukur hanya preprocessing + inferensi + NMS (tanpa menggambar)
        res = self.det.predict(img, draw_all=False, annotate=False)
        return (res["label"], res["confidence"]) if res["detected"] else (NO_DET, 0.0)

    def visualize(self, img):
        return self.det.predict(img, draw_all=True)["annotated_image"]


def hstack_same_height(images: list[np.ndarray], height: int = 360) -> np.ndarray:
    out = []
    for im in images:
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        scale = height / im.shape[0]
        out.append(cv2.resize(im, (max(1, int(round(im.shape[1] * scale))), height)))
    return np.hstack(out)


def run_method(runner, samples: list[tuple[Path, str]], warmup: int = 3) -> list[dict]:
    # warm-up dulu (tidak dihitung) agar inisialisasi/JIT tidak ikut terukur, berlaku sama untuk klasik & YOLO
    first = read_image(samples[0][0])
    for _ in range(warmup):
        runner.predict(first)

    rows = []
    for img_path, gt in samples:
        img = read_image(img_path)  # baca file di luar timer
        t0 = time.perf_counter()
        pred, conf = runner.predict(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "filename": img_path.name,
            "path": str(img_path),
            "ground_truth": gt,
            "prediction": pred,
            "confidence": round(float(conf), 4),
            "time_ms": round(elapsed_ms, 3),
            "correct": pred == gt,
        })
    return rows


def compute_metrics(rows: list[dict], classes: list[str]) -> dict:
    y_true = [r["ground_truth"] for r in rows]
    y_pred = [r["prediction"] for r in rows]
    times = [r["time_ms"] for r in rows]
    return {
        "n_images": len(rows),
        "accuracy": accuracy_score(y_true, y_pred),
        # labels=seluruh kelas target, jadi kelas yang tidak pernah diprediksi tetap masuk rata-rata macro
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "n_wrong": sum(not r["correct"] for r in rows),
        "n_no_detection": sum(p == NO_DET for p in y_pred),
        "mean_time_ms": statistics.mean(times),
        "median_time_ms": statistics.median(times),
    }


def per_condition(rows: list[dict], classes: list[str]) -> list[dict]:
    # khusus citra mandiri: kondisi diambil dari awalan nama file "<kondisi>__<nama>.jpg"
    # (dibuat scripts/make_custom_variants.py); file tanpa awalan masuk kondisi "lainnya"
    groups: dict[str, list[dict]] = {}
    for r in rows:
        cond = r["filename"].split("__", 1)[0] if "__" in r["filename"] else "lainnya"
        groups.setdefault(cond, []).append(r)
    out = []
    for cond, g in groups.items():
        m = compute_metrics(g, classes)
        out.append({"kondisi": cond, "n_images": m["n_images"], "accuracy": round(m["accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4), "n_no_detection": m["n_no_detection"]})
    return out


def plot_confusion(rows: list[dict], classes: list[str], title: str, out_path: Path):
    y_true = [r["ground_truth"] for r in rows]
    y_pred = [r["prediction"] for r in rows]
    # kolom NO_DETECTION hanya ditambahkan kalau memang ada citra yang gagal dideteksi
    col_labels = classes + ([NO_DET] if NO_DET in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=col_labels)[: len(classes)]  # baris NO_DET selalu kosong

    small = len(classes) <= 10
    fig, ax = plt.subplots(figsize=(6, 5) if small else (20, 17))
    sns.heatmap(
        cm, annot=small, fmt="d", cmap="Blues", cbar=True, square=small,
        xticklabels=col_labels, yticklabels=classes, ax=ax, linewidths=0.3 if not small else 0,
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    if not small:
        ax.tick_params(axis="both", labelsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_examples(runner, rows: list[dict], out_dir: Path, n_per_category: int):
    # contoh untuk laporan: benar, salah klasifikasi, dan gagal deteksi (khusus YOLO)
    out_dir.mkdir(parents=True, exist_ok=True)
    categories = {
        "benar": [r for r in rows if r["correct"]],
        "salah": [r for r in rows if not r["correct"] and r["prediction"] != NO_DET],
        "gagal_deteksi": [r for r in rows if r["prediction"] == NO_DET],
    }
    for cat, cat_rows in categories.items():
        for r in cat_rows[:n_per_category]:
            vis = runner.visualize(read_image(Path(r["path"])))
            text = f"GT: {r['ground_truth']} | Pred: {r['prediction']} ({r['confidence']:.2f})"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(vis, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / f"{cat}_{Path(r['filename']).stem}.jpg"), vis)


def yolo_map_on_test(task: str, cfg: dict) -> dict:
    # mAP pakai prosedur val standar Ultralytics di split test, semua deteksi dipakai (tidak dibatasi 1 per citra)
    from ultralytics import YOLO

    data_yaml = (DATASET_DIR / TASKS[task]["folder"] / "data.yaml").resolve()
    metrics = YOLO(cfg["weights"]).val(
        data=str(data_yaml), split="test", imgsz=cfg["imgsz"], batch=8,
        plots=False, verbose=False, project="runs/eval", name=f"{task}_test", exist_ok=True,
    )
    return {"mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)}


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def device_info() -> dict:
    # dicatat agar jelas perangkat yang dipakai saat mengukur waktu (E Metrik 3)
    import torch

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch_cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluasi metode klasik vs YOLO")
    parser.add_argument("--task", choices=["rps", "cards", "all"], default="all")
    parser.add_argument("--methods", default="classical,yolo", help="classical, yolo, atau keduanya dipisah koma")
    parser.add_argument("--source", choices=["test", "custom"], default="test")
    parser.add_argument("--examples", type=int, default=6, help="jumlah contoh per kategori yang disimpan")
    parser.add_argument("--skip-map", action="store_true", help="lewati perhitungan mAP YOLO")
    args = parser.parse_args()

    tasks = ["rps", "cards"] if args.task == "all" else [args.task]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    yolo_cfg = json.loads((ARTIFACTS_DIR / "yolo_config.json").read_text(encoding="utf-8"))

    out_root = RESULTS_DIR / args.source
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []

    for task in tasks:
        samples = load_samples(task, args.source)
        if not samples:
            print(f"[{task}] tidak ada citra untuk source={args.source}, dilewati")
            continue
        classes = TASKS[task]["classes"]

        for method in methods:
            print(f"\n=== {task} | {method} | {len(samples)} citra ===")
            runner = ClassicalRunner(task) if method == "classical" else YoloRunner(yolo_cfg[task])
            rows = run_method(runner, samples)
            m = compute_metrics(rows, classes)

            name = f"{task}_{method}"
            write_csv(out_root / f"predictions_{name}.csv", rows)
            plot_confusion(rows, classes, f"Confusion Matrix {task} - {method} ({args.source})",
                           out_root / f"confusion_{name}.png")
            save_examples(runner, rows, out_root / "examples" / name, args.examples)

            if method == "yolo" and args.source == "test" and not args.skip_map:
                m.update(yolo_map_on_test(task, yolo_cfg[task]))
                m["conf_threshold"] = yolo_cfg[task]["conf_threshold"]
                m["iou_threshold"] = yolo_cfg[task]["iou_threshold"]

            if args.source == "custom":
                cond_rows = per_condition(rows, classes)
                write_csv(out_root / f"kondisi_{name}.csv", cond_rows)
                for c in cond_rows:
                    print(f"  {c['kondisi']:<10} n={c['n_images']:<4} acc={c['accuracy']:.3f} "
                          f"f1={c['macro_f1']:.3f} gagal_deteksi={c['n_no_detection']}")

            summary.append({"task": task, "method": method, **m})
            print(f"accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                  f"salah={m['n_wrong']} gagal_deteksi={m['n_no_detection']} "
                  f"waktu={m['mean_time_ms']:.2f} ms/citra"
                  + (f" mAP50={m['mAP50']:.4f} mAP50-95={m['mAP50-95']:.4f}" if "mAP50" in m else ""))

    if not summary:
        return
    # ringkasan untuk tabel perbandingan di laporan
    all_keys = list(dict.fromkeys(k for row in summary for k in row))
    write_csv(out_root / "summary.csv", [{k: row.get(k, "") for k in all_keys} for row in summary])
    (out_root / "summary.json").write_text(
        json.dumps({"source": args.source, "device": device_info(), "results": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nHasil disimpan di {out_root}/")


if __name__ == "__main__":
    main()
