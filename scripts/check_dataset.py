from pathlib import Path
import yaml
import cv2

BASE_DIR = Path("dataset")

for task in ["rock-paper-scissors", "playing-cards"]:
    task_dir = BASE_DIR/task
    yaml_path = task_dir/"data.yaml"

    print(f"=== {task.upper()} ===")

    if yaml_path.exists():
        with open(yaml_path, "r", encoding = "utf-8") as f:
            data_cfg = yaml.safe_load(f)
        print("Jumlah Kelas: ", data_cfg.get("nc"))
        print("Daftar Kelas: ", data_cfg.get("names"))
    else:
        print("WARNING: data.yml tidak ditemukan!")

    for split in ["train", "valid", "test"]:
        img_dir = task_dir/split/"images"
        images = list(img_dir.glob("*.*")) if img_dir.exists() else []
        sample_shape = cv2.imread(str(images[0])).shape if images else None
        print(f"- {split}: {len(images)} citra | Contoh resolusi: {sample_shape}")
    print()