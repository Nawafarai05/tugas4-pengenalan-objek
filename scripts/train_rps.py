import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classical_rps import (
    DET_SIZE,
    GEST_SIZE,
    RPS_CLASSES,
    ClassicalRPSRecognizer,
    compute_iou,
    extract_window_features,
    get_skin_mask,
    refine_boxes,
    resize,
    sliding_windows,
)

DATASET_DIR = Path("dataset/rock-paper-scissors")
ARTIFACT_PATH = Path("artifacts/rps_classical.joblib")
TOP_K = 10
rng = np.random.default_rng(42)

def parse_yolo_box(label_path: Path, img_w: int, img_h: int) -> tuple[int, tuple[int, int, int, int]]:
    parts = label_path.read_text(encoding="utf-8").strip().splitlines()[0].split()
    cls_id = int(parts[0])
    cx, cy, bw, bh = map(float, parts[1:5])
    x1 = max(0, int((cx-bw/2.0)*img_w))
    y1 = max(0, int((cy-bh/2.0)*img_h))
    x2 = min(img_w, int((cx+bw/2.0)*img_w))
    y2 = min(img_h, int((cy+bh/2.0)*img_h))
    return cls_id, (x1, y1, x2, y2)

def jitter_boxes(box, H, W, n, min_iou=0.6):
    # augmentasi posisi/skala kotak GT (hanya train) agar classifier tahan terhadap lokalisasi yang tidak presisi
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1
    out = []
    while len(out) < n:
        dx, dy = rng.normal(0, 0.08, 2)*(bw, bh)
        sw, sh = np.exp(rng.normal(0, 0.1, 2))
        cx, cy = (x1+x2)/2+dx, (y1+y2)/2+dy
        b = (int(max(0, cx-bw*sw/2)), int(max(0, cy-bh*sh/2)), int(min(W, cx+bw*sw/2)), int(min(H, cy+bh*sh/2)))
        if b[2]-b[0] > 8 and b[3]-b[1] > 8 and compute_iou(b, box) > min_iou:
            out.append(b)
    return out

def load_split(split: str):
    items = []
    for img_path in sorted((DATASET_DIR/split/"images").glob("*.*")):
        img, _ = resize(cv2.imread(str(img_path)))
        H, W = img.shape[:2]
        cls_id, box = parse_yolo_box(DATASET_DIR/split/"labels"/f"{img_path.stem}.txt", W, H)
        items.append((cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), get_skin_mask(img), cls_id, box))
    return items

def main():
    t0 = time.perf_counter()
    train = load_split("train")
    print(f"Memuat {len(train)} citra latih RPS")

    # 1) classifier gestur (3 kelas) dari kotak GT + jitter + flip
    xg, yg = [], []
    for gray, skin, cls_id, box in train:
        H, W = gray.shape
        boxes = [box]+jitter_boxes(box, H, W, 4)
        for flip in (False, True):
            xg.append(extract_window_features(gray, skin, boxes, GEST_SIZE, flip))
            yg += [cls_id]*len(boxes)
    gesture = Pipeline([("scaler", StandardScaler()), ("svm", SVC(C=3, gamma="scale"))]).fit(np.vstack(xg), yg)
    print(f"Classifier gestur selesai ({time.perf_counter()-t0:.0f} dtk)")

    # 2) detektor tangan linear: positif = GT (+jitter, flip), negatif = jendela acak dengan IoU < 0.3
    xd, yd, neg_cache = [], [], []
    for gray, skin, cls_id, box in train:
        H, W = gray.shape
        boxes = [box]+jitter_boxes(box, H, W, 3)
        for flip in (False, True):
            xd.append(extract_window_features(gray, skin, boxes, DET_SIZE, flip))
            yd += [1]*len(boxes)
        negs = [b for b in sliding_windows(H, W, skin) if compute_iou(b, box) < 0.3]
        neg_cache.append((gray, skin, negs))
        if negs:
            pick = [negs[i] for i in rng.choice(len(negs), min(15, len(negs)), replace=False)]
            xd.append(extract_window_features(gray, skin, pick, DET_SIZE))
            yd += [0]*len(pick)

    def make_detector():
        return Pipeline([("scaler", StandardScaler()), ("svm", LinearSVC(C=0.01, max_iter=5000, random_state=42))])

    detector = make_detector().fit(np.vstack(xd), yd)
    # hard negative mining 2 putaran: jendela non-tangan yang skornya tinggi ditambahkan sebagai negatif
    for rnd in range(2):
        added = 0
        for gray, skin, negs in neg_cache:
            if not negs:
                continue
            feats = extract_window_features(gray, skin, negs, DET_SIZE)
            scores = detector.decision_function(feats)
            top = [i for i in np.argsort(scores)[::-1][:5] if scores[i] > -0.5]
            if top:
                xd.append(feats[top])
                yd += [0]*len(top)
                added += len(top)
        detector = make_detector().fit(np.vstack(xd), yd)
        print(f"Hard negative mining putaran {rnd+1}: +{added} negatif ({time.perf_counter()-t0:.0f} dtk)")

    # 3) verifier RBF-SVM: dilatih dari 10 kandidat teratas detektor (kasus yang membingungkan detektor linear)
    xv, yv = [], []
    for gray, skin, cls_id, box in train:
        H, W = gray.shape
        windows = sliding_windows(H, W, skin) or [(0, 0, W, H)]
        scores = detector.decision_function(extract_window_features(gray, skin, windows, DET_SIZE))
        cand = [windows[i] for i in np.argsort(scores)[::-1][:TOP_K]]
        cand += refine_boxes(cand[0], H, W)[::9]
        pos = [box]+jitter_boxes(box, H, W, 3)+[b for b in cand if compute_iou(b, box) >= 0.55]
        neg = [b for b in cand if compute_iou(b, box) < 0.3]
        xv.append(extract_window_features(gray, skin, pos, GEST_SIZE))
        yv += [1]*len(pos)
        if neg:
            xv.append(extract_window_features(gray, skin, neg, GEST_SIZE))
            yv += [0]*len(neg)
    verifier = Pipeline([("scaler", StandardScaler()), ("svm", SVC(C=3, gamma="scale"))]).fit(np.vstack(xv), yv)
    print(f"Verifier selesai ({time.perf_counter()-t0:.0f} dtk)")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Support vector RBF disimpan float32 + kompresi supaya artefak < 100 MB (batas file GitHub);
    # ClassicalRPSRecognizer mengembalikannya ke float64 saat dimuat
    for svc_pipe in (verifier, gesture):
        svc_pipe[-1].support_vectors_ = svc_pipe[-1].support_vectors_.astype(np.float32)
    joblib.dump({"detector": detector, "verifier": verifier, "gesture": gesture, "top_k": TOP_K}, ARTIFACT_PATH, compress=3)
    for svc_pipe in (verifier, gesture):
        svc_pipe[-1].support_vectors_ = svc_pipe[-1].support_vectors_.astype(np.float64)
    print(f"Model disimpan ke {ARTIFACT_PATH}")

    # evaluasi pada validation set (pemilihan metode/parameter hanya berdasarkan valid)
    recognizer = ClassicalRPSRecognizer(ARTIFACT_PATH)
    correct, total = 0, 0
    for img_path in sorted((DATASET_DIR/"valid"/"images").glob("*.*")):
        img = cv2.imread(str(img_path))
        gt_cls_id, _ = parse_yolo_box(DATASET_DIR/"valid"/"labels"/f"{img_path.stem}.txt", img.shape[1], img.shape[0])
        correct += recognizer.predict(img)["label"] == RPS_CLASSES[gt_cls_id]
        total += 1

    print(f"Akurasi Validation Set RPS ({total} citra): {correct}/{total} ({correct/total*100:.2f}%)")

if __name__ == "__main__":
    main()
