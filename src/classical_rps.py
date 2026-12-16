from pathlib import Path
import cv2
import joblib
import numpy as np
from skimage.feature import hog

RPS_CLASSES = ["paper", "rock", "scissors"]
TARGET_WIDTH = 480
DET_SIZE, GEST_SIZE = 48, 64  # ukuran jendela untuk HOG detektor (ringan) & HOG klasifikasi gestur (detail)

# === PREPROCESSING ===

# resize lebar semua citra ke 480px supaya menjaga rasio aspek
def resize(image: np.ndarray, target_width: int = TARGET_WIDTH) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    if w == target_width:
        return image.copy(), 1.0
    scale = target_width/float(w)
    resized = cv2.resize(image, (target_width, int(round(h*scale))), interpolation=cv2.INTER_AREA)
    return resized, scale

def get_skin_mask(bgr_img: np.ndarray) -> np.ndarray:
    # rentang warna kulit standar di YCrCb; dipakai hanya untuk menyaring jendela (bukan untuk menentukan kotak)
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(bgr_img, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))

def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0, min(ax2, bx2)-max(ax1, bx1))
    inter_h = max(0, min(ay2, by2)-max(ay1, by1))
    inter_area = inter_w*inter_h
    if inter_area == 0:
        return 0.0
    area_a = max(1, (ax2-ax1)*(ay2-ay1))
    area_b = max(1, (bx2-bx1)*(by2-by1))
    return inter_area/float(area_a+area_b-inter_area)

# === EKSTRAKSI FITUR ===

def hog_batch(gray_windows: np.ndarray) -> np.ndarray:
    # HOG standar (9 bin orientasi unsigned, sel 8x8, blok 2x2, normalisasi L2-Hys) untuk banyak jendela
    # sekaligus dengan operasi NumPy, karena skimage.hog per jendela terlalu lambat untuk ribuan jendela
    G = gray_windows.astype(np.float32)
    n, size = G.shape[0], G.shape[1]
    cells = size//8
    gx = np.zeros_like(G)
    gy = np.zeros_like(G)
    gx[:, :, 1:-1] = G[:, :, 2:]-G[:, :, :-2]
    gy[:, 1:-1, :] = G[:, 2:, :]-G[:, :-2, :]
    mag = np.hypot(gx, gy)
    bins = (np.rad2deg(np.arctan2(gy, gx)) % 180//20).astype(np.int8) % 9
    hist = np.stack([(mag*(bins == k)).reshape(n, cells, 8, cells, 8).sum((2, 4)) for k in range(9)], -1)
    blocks = np.concatenate([hist[:, :-1, :-1], hist[:, :-1, 1:], hist[:, 1:, :-1], hist[:, 1:, 1:]], -1)
    blocks = blocks/np.sqrt((blocks**2).sum(-1, keepdims=True)+1e-6)
    blocks = np.minimum(blocks, 0.2)
    blocks = blocks/np.sqrt((blocks**2).sum(-1, keepdims=True)+1e-6)
    return blocks.reshape(n, -1)

def extract_window_features(gray: np.ndarray, skin: np.ndarray, boxes: list, size: int, flip: bool = False) -> np.ndarray:
    # fitur per jendela: HOG (bentuk tangan) + siluet kulit 8x8 + rasio aspek, ukuran relatif, & proporsi kulit
    H, W = gray.shape
    windows, extras = [], []
    for x1, y1, x2, y2 in boxes:
        g = cv2.resize(gray[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
        m = cv2.resize(skin[y1:y2, x1:x2], (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
        if flip:  # augmentasi flip horizontal (hanya dipakai saat training)
            g = cv2.flip(g, 1)
            m = cv2.flip(m, 1)
        aspect = (x2-x1)/max(1, y2-y1)
        rel_size = np.sqrt((x2-x1)*(y2-y1)/float(H*W))
        windows.append(g)
        extras.append(np.concatenate([m.ravel(), [np.log(aspect), rel_size, m.mean()]]))
    return np.hstack([hog_batch(np.array(windows)), np.array(extras, np.float32)]).astype(np.float64)

# === PEMBANGKITAN JENDELA (SLIDING WINDOW) ===

def sliding_windows(H: int, W: int, skin: np.ndarray, stride: float = 0.45) -> list[tuple[int, int, int, int]]:
    # multi-skala & multi-rasio (tangan "paper" cenderung lebar, "rock" hampir persegi);
    # jendela dengan kulit < 10% dilewati agar cepat
    out = []
    for rel in (0.2, 0.28, 0.38, 0.5):
        for ar in (0.75, 1.1, 1.6, 2.4):
            area = rel*rel*H*W
            bw, bh = int(np.sqrt(area*ar)), int(np.sqrt(area/ar))
            if bw > W or bh > H:
                continue
            step = max(12, int(stride*np.sqrt(area)))
            for y in range(0, H-bh+1, step):
                for x in range(0, W-bw+1, step):
                    if skin[y:y+bh, x:x+bw].mean()/255.0 >= 0.1:
                        out.append((x, y, x+bw, y+bh))
    return out

def refine_boxes(box: tuple[int, int, int, int], H: int, W: int) -> list[tuple[int, int, int, int]]:
    # variasi kecil (geser +-12% & skala 0.85-1.18) di sekitar kandidat untuk memperbaiki lokalisasi
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1
    out = []
    for sx in (0.85, 1.0, 1.18):
        for sy in (0.85, 1.0, 1.18):
            for dx in (-0.12, 0.0, 0.12):
                for dy in (-0.12, 0.0, 0.12):
                    cx, cy = (x1+x2)/2+dx*bw, (y1+y2)/2+dy*bh
                    nw, nh = bw*sx, bh*sy
                    b = (int(max(0, cx-nw/2)), int(max(0, cy-nh/2)), int(min(W, cx+nw/2)), int(min(H, cy+nh/2)))
                    if b[2]-b[0] > 12 and b[3]-b[1] > 12:
                        out.append(b)
    return out

# === RECOGNIZER ===

class ClassicalRPSRecognizer:
    # pipeline: sliding window -> detektor tangan linear (HOG+LinearSVC) -> verifikasi RBF-SVM pada 10 kandidat
    # teratas -> perhalus lokalisasi -> klasifikasi gestur RBF-SVM (rata-rata skor 3 kotak terbaik)
    def __init__(self, artifact_path: str | Path = "artifacts/rps_classical.joblib"):
        self.artifact_path = Path(artifact_path)
        self.models = None
        if self.artifact_path.exists():
            self.models = joblib.load(self.artifact_path)
            # Artefak menyimpan support vector RBF sebagai float32 (hemat ukuran); libsvm butuh float64
            for key in ("verifier", "gesture"):
                svc = self.models[key][-1]
                svc.support_vectors_ = np.asarray(svc.support_vectors_, dtype=np.float64)

    def predict(self, image_bgr: np.ndarray, build_visuals: bool = False) -> dict:
        if self.models is None:
            raise FileNotFoundError(f"File Not Found ({self.artifact_path})")
        detector, verifier, gesture = self.models["detector"], self.models["verifier"], self.models["gesture"]
        top_k = self.models.get("top_k", 10)

        resized, scale = resize(image_bgr)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        skin = get_skin_mask(resized)
        H, W = gray.shape

        # tahap 1: detektor linear cepat menyaring seluruh jendela
        windows = sliding_windows(H, W, skin) or [(0, 0, W, H)]
        det_scores = detector.decision_function(extract_window_features(gray, skin, windows, DET_SIZE))
        candidates = [windows[i] for i in np.argsort(det_scores)[::-1][:top_k]]

        # tahap 2: verifikasi RBF-SVM (dilatih dari kandidat sulit, mis. wajah/leher) lalu perhalus 2 terbaik
        ver_scores = verifier.decision_function(extract_window_features(gray, skin, candidates, GEST_SIZE))
        best2 = [candidates[i] for i in np.argsort(ver_scores)[::-1][:2]]
        refined = list({b for c in best2 for b in refine_boxes(c, H, W)})
        refined_feats = extract_window_features(gray, skin, refined, GEST_SIZE)
        order = np.argsort(verifier.decision_function(refined_feats))[::-1][:3]

        # klasifikasi gestur dari rata-rata skor 3 kotak terbaik (lebih stabil daripada 1 kotak)
        gest_scores = gesture.decision_function(refined_feats[order]).mean(axis=0)
        cls_idx = int(np.argmax(gest_scores))
        prob = np.exp(gest_scores-gest_scores.max())
        confidence = float(prob[cls_idx]/prob.sum())  # softmax skor SVM sebagai keyakinan relatif

        x1, y1, x2, y2 = refined[order[0]]
        orig_box = tuple(int(round(v/scale)) for v in (x1, y1, x2, y2))

        intermediate_img = None
        if build_visuals:
            mask_vis = cv2.cvtColor(skin, cv2.COLOR_GRAY2BGR)
            for cx1, cy1, cx2, cy2 in candidates:
                cv2.rectangle(mask_vis, (cx1, cy1), (cx2, cy2), (255, 180, 0), 1)  # kandidat tahap 1
            cv2.rectangle(mask_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)               # kotak akhir

            roi = cv2.resize(gray[y1:y2, x1:x2], (GEST_SIZE, GEST_SIZE), interpolation=cv2.INTER_AREA)
            _, hog_vis = hog(roi, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
            hog_norm = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            hog_bgr = cv2.resize(cv2.cvtColor(hog_norm, cv2.COLOR_GRAY2BGR), (H, H), interpolation=cv2.INTER_NEAREST)
            intermediate_img = np.hstack([mask_vis, hog_bgr])

        return {
            "label": RPS_CLASSES[cls_idx],
            "confidence": confidence,
            "bbox": orig_box,
            "intermediate_image": intermediate_img,
        }
