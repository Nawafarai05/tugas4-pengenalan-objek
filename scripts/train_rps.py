import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classical_rps import (
    RPS_CLASSES,
    ClassicalRPSRecognizer,
    compute_iou,
    extract_roi_features,
    generate_proposals,
    get_skin_mask,
    resize,
)

DATASET_DIR = Path("dataset/rock-paper-scissors")
ARTIFACT_PATH = Path("artifacts/rps_classical.joblib")

def parse_yolo_box(label_path: Path, img_w: int, img_h: int) -> tuple[int, tuple[int, int, int, int]]:
    line = label_path.read_text(encoding = "utf-8").strip().splitlines()[0]
    parts = line.split()
    cls_id = int(parts[0])
    cx, cy, bw, bh = map(float, parts[1:5])
    x1 = max(0, int((cx-bw/2.0)*img_w))
    y1 = max(0, int((cy-bh/2.0)*img_h))
    x2 = min(img_w, int((cx+bw/2.0)*img_w))
    y2 = min(img_h, int((cy+bh/2.0)*img_h))
    return cls_id, (x1, y1, x2, y2)

def build_classifier():
    base_svm = LinearSVC(C = 0.05, class_weight = "balanced", max_iter = 3000, random_state = 42)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", CalibratedClassifierCV(estimator = base_svm, cv = 3)),
    ])

def main():
    train_img_dir = DATASET_DIR/"train"/"images"
    train_lbl_dir = DATASET_DIR/"train"/"labels"

    x_train, y_train = [], []
    cached_train_items = []
    rng = np.random.default_rng(42)

    img_paths = sorted(train_img_dir.glob("*.*"))
    print(f"Mengekstrak fitur dari {len(img_paths)} citra latih RPS...")

    for img_path in img_paths:
        lbl_path = train_lbl_dir/f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        resized, _ = resize(img, target_width = 480)
        h, w = resized.shape[:2]

        cls_id, gt_box = parse_yolo_box(lbl_path, w, h)
        gx1, gy1, gx2, gy2 = gt_box
        
        # sample positif dan augmentasi flip horizontal, khusus train set
        pad_x = int(0.10*(gx2-gx1))
        pad_y = int(0.10*(gy2-gy1))
        px1, py1 = max(0, gx1-pad_x), max(0, gy1-pad_y)
        px2, py2 = min(w, gx2+pad_x), min(h, gy2+pad_y)
        crop = resized[py1:py2, px1:px2]

        if crop.size > 0:
            x_train.append(extract_roi_features(crop))
            y_train.append(cls_id)

            crop_flip = cv2.flip(crop, 1)
            x_train.append(extract_roi_features(crop_flip))  # pakai variabel crop_flip (sebelumnya flip dihitung 2x)
            y_train.append(cls_id)

        # sample negatif dari proposaldengan IoU < 0.15
        skin_mask = get_skin_mask(resized)
        proposals = generate_proposals(resized, skin_mask)
        neg_candidates = [b for b in proposals if compute_iou(b, gt_box) < 0.15][:12]

        if neg_candidates:
            chosen = rng.choice(len(neg_candidates), size = min(4, len(neg_candidates)), replace = False)
            for idx in chosen:
                nx1, ny1, nx2, ny2 = neg_candidates[int(idx)]
                x_train.append(extract_roi_features(resized[ny1:ny2, nx1:nx2]))
                y_train.append(3)
            
        cached_train_items.append((resized, gt_box, neg_candidates))

    print("Melatih model tahap 1 & melakukan Hard Negative Mining...")
    clf = build_classifier()
    clf.fit(np.array(x_train, dtype = np.float32), np.array(y_train, dtype = np.int64))

    hard_negs_added = 0
    for resized, gt_box, neg_candidates in cached_train_items:
        if not neg_candidates:
            continue
        feats = np.array([extract_roi_features(resized[y1:y2, x1:x2]) for (x1, y1, x2, y2) in neg_candidates])
        probs = clf.predict_proba(feats)
        scores = np.max(probs[:, :3] * (1.0 - probs[:, 3:4]), axis = 1)
        top_hard = np.argsort(scores)[::-1][:2]
        for idx in top_hard:
            if scores[idx] > 0.25:
                nx1, ny1, nx2, ny2 = neg_candidates[int(idx)]
                x_train.append(extract_roi_features(resized[ny1:ny2, nx1:nx2]))
                y_train.append(3)
                hard_negs_added += 1

    print(f"Menambahkan {hard_negs_added} hard negatives, melatih ulang model final...")
    clf = build_classifier()
    clf.fit(np.array(x_train, dtype = np.float32), np.array(y_train, dtype = np.int64))

    ARTIFACT_PATH.parent.mkdir(parents = True, exist_ok = True)
    joblib.dump(clf, ARTIFACT_PATH)
    print(f"Model disimpan ke {ARTIFACT_PATH}")

    # evaluasi pada validation set
    recognizer = ClassicalRPSRecognizer(ARTIFACT_PATH)
    val_img_dir = DATASET_DIR/"valid"/"images"
    val_lbl_dir = DATASET_DIR/"valid"/"labels"

    correct, total = 0, 0
    for img_path in sorted(val_img_dir.glob("*.*")):
        lbl_path = val_lbl_dir/f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        gt_cls_id, _ = parse_yolo_box(lbl_path, img.shape[1], img.shape[0])
        gt_label = RPS_CLASSES[gt_cls_id]

        res = recognizer.predict(img, build_visuals = False)
        if res["label"] == gt_label:
            correct += 1
        total += 1

    print(f"Akurasi Validation Set RPS ({total} citra): {correct}/{total} ({correct/total*100: .2f}%)")

if __name__ == "__main__":
    main()
