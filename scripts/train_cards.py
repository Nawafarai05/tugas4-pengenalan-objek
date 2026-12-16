import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classical_cards import (
    ALL_52_CLASSES,
    ClassicalCardRecognizer,
    card_feature_views,
    find_card_quad,
    normalize_brightness,
    warp_card,
)

DATASET_DIR = Path("dataset/playing-cards")
ARTIFACT_PATH = Path("artifacts/cards_classical.joblib")

def parse_card_class(label_path: Path) -> str:
    line = label_path.read_text(encoding="utf-8").strip().splitlines()[0]
    return ALL_52_CLASSES[int(line.split()[0])]

def main():
    t0 = time.perf_counter()
    train_img_dir = DATASET_DIR/"train"/"images"
    train_lbl_dir = DATASET_DIR/"train"/"labels"

    img_paths = sorted(train_img_dir.glob("*.*"))
    print(f"Deteksi kartu + ekstraksi fitur HOG dari {len(img_paths)} citra latih...")

    x_train, y_train = [], []
    n_not_found = 0
    for i, img_path in enumerate(img_paths, 1):
        lbl_path = train_lbl_dir/f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        label = parse_card_class(lbl_path)
        # normalisasi kecerahan yang sama dengan inferensi (ClassicalCardRecognizer.predict)
        img = normalize_brightness(cv2.imread(str(img_path)))
        quad, found = find_card_quad(img)
        n_not_found += not found
        # kedua orientasi (pojok kiri atas & kanan bawah) dipakai sebagai sampel latih
        for feat in card_feature_views(warp_card(img, quad)):
            x_train.append(feat)
            y_train.append(label)
        if i % 500 == 0:
            print(f"  {i}/{len(img_paths)} ({time.perf_counter() - t0:.0f} dtk)")

    print(f"Kartu tidak terdeteksi (pakai fallback): {n_not_found}")
    # C dipilih dari perbandingan di validation set (0.01 terbaik untuk fitur ~2000 dimensi ini)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(C=0.01, max_iter=2000, random_state=42)),
    ])
    model.fit(np.array(x_train, dtype=np.float32), np.array(y_train))

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": list(model.classes_)}, ARTIFACT_PATH)
    print(f"Model kartu disimpan ke {ARTIFACT_PATH} ({time.perf_counter() - t0:.1f} dtk)")

    # eval validation set (1.040 citra, 52 kelas utuh)
    recognizer = ClassicalCardRecognizer(ARTIFACT_PATH)
    val_img_dir = DATASET_DIR/"valid"/"images"
    val_lbl_dir = DATASET_DIR/"valid"/"labels"

    correct, total = 0, 0
    for img_path in sorted(val_img_dir.glob("*.*")):
        gt_label = parse_card_class(val_lbl_dir/f"{img_path.stem}.txt")
        res = recognizer.predict(cv2.imread(str(img_path)), build_visuals=False)
        correct += res["label"] == gt_label
        total += 1

    print(f"Akurasi Validation Set Kartu Remi 52 Kelas ({total} citra): {correct}/{total} ({correct / total * 100:.2f}%)")

if __name__ == "__main__":
    main()
