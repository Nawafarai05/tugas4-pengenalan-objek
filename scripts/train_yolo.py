import json
import shutil
import sys
import time
from pathlib import Path
import cv2
import torch
import yaml
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.yolo_detector import YOLODetector

ARTIFACTS_DIR = Path("artifacts")

def read_gt_label(label_path: Path, class_names: list[str]) -> str:
    line = label_path.read_text(encoding="utf-8").strip().splitlines()[0]
    cls_id = int(line.split()[0])
    
    return str(class_names[cls_id])

def tune_confidence_on_val(weights_path: Path, dataset_dir: Path) -> tuple[float, float]:
    with open(dataset_dir/"data.yaml", "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]

    val_imgs = sorted((dataset_dir/"valid"/"images").glob("*.*"))
    val_lbl_dir = dataset_dir/"valid"/"labels"

    best_conf = 0.25
    best_acc = -1.0

    # grid ditambah 0.05 & 0.10 agar pilihan tidak mentok di batas bawah;
    # pakai >= supaya kalau akurasi seri dipilih threshold tertinggi (lebih sedikit false positive)
    for conf in (0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
        detector = YOLODetector(weights_path, conf_threshold=conf, iou_threshold=0.45)
        correct = 0
        for img_path in val_imgs:
            gt_label = read_gt_label(val_lbl_dir/f"{img_path.stem}.txt", names)
            img = cv2.imread(str(img_path))
            pred = detector.predict(img, draw_all=False)
            if pred["detected"] and pred["label"] == gt_label:
                correct+=1
        acc = correct / max(1, len(val_imgs))
        print(f"[Val Tuning] conf={conf:.2f} -> Akurasi: {correct}/{len(val_imgs)} ({acc * 100:.2f}%)")
        if acc >= best_acc:
            best_acc = acc
            best_conf = conf

    return best_conf, best_acc

def train_task(task_name: str, data_yaml: Path, out_weights: Path, use_gpu: bool) -> dict:
    print(f"\n==========================================")
    print(f"MEMULAI FINE-TUNING YOLO: {task_name.upper()}")
    print(f"==========================================")
    t0 = time.perf_counter()

    if task_name == "rock-paper-scissors":
        epochs = 35 if use_gpu else 20
        imgsz = 640 if use_gpu else 416
        batch = 16 if use_gpu else 8
    else:
        epochs = 25 if use_gpu else 10
        imgsz = 640 if use_gpu else 416
        batch = 32 if use_gpu else 16

    model = YOLO("yolo11n.pt")
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0 if use_gpu else "cpu",
        project="runs/detect",
        name=f"{task_name}_yolo11n",
        exist_ok=True,
        patience=8,
        workers=2,
        seed=42,
    )

    best_pt = Path(results.save_dir)/"weights"/"best.pt"
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_weights)
    elapsed = time.perf_counter() - t0
    print(f"Bobot terbaik disalin ke {out_weights} (Waktu latih: {elapsed / 60:.1f} menit)")

    print(f"Mencari confidence threshold optimal pada validation set {task_name}...")
    best_conf, best_val_acc = tune_confidence_on_val(out_weights, data_yaml.parent)

    return {
        "weights": out_weights.as_posix(),  # pakai '/' agar config bisa dibaca di Linux/macOS juga
        "epochs": epochs,
        "imgsz": imgsz,
        "conf_threshold": best_conf,
        "iou_threshold": 0.45,
        "val_accuracy": round(best_val_acc * 100, 2),
    }

def main():
    use_gpu = torch.cuda.is_available()
    print(f"Perangkat komputasi terdeteksi: {'CUDA GPU (' + torch.cuda.get_device_name(0) + ')' if use_gpu else 'CPU'}")

    config = {}
    config["rps"] = train_task(
        task_name="rock-paper-scissors",
        data_yaml=Path("dataset/rock-paper-scissors/data.yaml"),
        out_weights=ARTIFACTS_DIR/"rps_yolo_best.pt",
        use_gpu=use_gpu,
    )
    config["cards"] = train_task(
        task_name="playing-cards",
        data_yaml=Path("dataset/playing-cards/data.yaml"),
        out_weights=ARTIFACTS_DIR/"cards_yolo_best.pt",
        use_gpu=use_gpu,
    )

    cfg_path = ARTIFACTS_DIR/"yolo_config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nKonfigurasi YOLO tersimpan di {cfg_path}:")
    print(json.dumps(config, indent=2))

if __name__ == "__main__":
    main()