from pathlib import Path
import cv2
import joblib
import numpy as np 
from skimage.feature import hog, local_binary_pattern

RPS_CLASSES = ["paper", "rock", "scissors"]

# === PREPROCESSING & PROPOSAL ====

# resize lebar semua citra ke 480px supaya menjagi rasio aspek
def resize(image: np.ndarray, target_width: int = 480) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    if w == target_width:
        return image.copy(), 1.0
    scale = target_width/float(w)
    new_h = int(round(h*scale))
    resized = cv2.resize(image, (target_width, new_h), interpolation=cv2.INTER_AREA)
    
    return resized, scale

def get_skin_mask(bgr_img: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(bgr_img, (5, 5), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # rentang warna kulit standar pada YCrCb dan HSV
    mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    mask_hsv1 = cv2.inRange(hsv, np.array([0, 25, 40]), np.array([25, 255, 255]))
    mask_hsv2 = cv2.inRange(hsv, np.array([165, 25, 40]), np.array([180, 255, 255]))
    mask = cv2.bitwise_and(mask_ycrcb, cv2.bitwise_or(mask_hsv1, mask_hsv2))

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    return mask

def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w*inter_h

    if inter_area == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1)*(ay2 - ay1))
    area_b = max(1, (bx2 - bx1)*(by2 - by1))

    return inter_area/float(area_a + area_b - inter_area)

def nms_boxes(boxes: list[tuple[int, int, int, int]], iou_thresh: float = 0.72) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    kept = []
    for box in boxes:
        if all(compute_iou(box, prev) < iou_thresh for prev in kept):
            kept.append(box)
    return kept

def generate_proposals(bgr_resized: np.ndarray, skin_mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = bgr_resized.shape[:2]
    img_area = h*w
    proposals: list[tuple[int, int, int, int]] = []

    # proposal dari kontur segmentasi skin
    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.005*img_area or area > 0.65*img_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad_x = int(0.15*bw)
        pad_y = int(0.15*bh)
        x1 = max(0, x-pad_x)
        y1 = max(0, y-pad_y)
        x2 = min(w, x+bw+pad_x)
        y2 = min(h, y+bh+pad_y)
        proposals.append((x1, y1, x2, y2))

        # kalau contour memanjang, ambil subbox dari kedua ujung
        if bh > 1.3*bw:
            side = min(w, int(bw*1.40))
            proposals.append((max(0, x-10), y1, min(w, x+side), min(h, y1+side)))
            proposals.append((max(0, x-10), max(0, y2-side), min(w, x+side), y2))
        elif bw > 1.3*bh:
            side = min(h, int(bh*1.40))
            proposals.append((x1, max(0, y-10), min(w, x1+side), min(h, y+side)))
            proposals.append((max(0, x2-side), max(0, y-10), x2, min(h, y+side)))

    # fallback multiscale sliding window
    min_dim = min(h, w)
    for scale_ratio in (0.24, 0.36, 0.50):
        base = int(min_dim*scale_ratio)
        for ar_w, ar_h in ((1.0, 1.0), (1.25, 0.85), (0.85, 1.25)):
            win_w = min(w, int(base*ar_w))
            win_h = min(h, int(base*ar_h))
            step_x = max(24, int(win_w*0.45))
            step_y = max(24, int(win_h*0.45))
            for y in range(0, h - win_h + 1, step_y):
                for x in range(0, w - win_w + 1, step_x):
                    if np.mean(skin_mask[y : y + win_h, x : x + win_w] > 0) >= 0.10:
                        proposals.append((x, y, x+ win_w, y + win_h))

    return nms_boxes(proposals, iou_thresh = 0.72)

# === EXTRACTING ===

def extract_roi_features(roi_bgr: np.ndarray, return_hog_vis: bool = False):
    orig_h, orig_w = roi_bgr.shape[:2]
    aspect_ratio = orig_w / float(max(1, orig_h))
    
    roi = cv2.resize(roi_bgr, (64, 64), interpolation = cv2.INTER_AREA)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # fitur hog
    if return_hog_vis:
        hog_feat, hog_img = hog(
            gray,
            orientations = 9,
            pixels_per_cell = (8, 8),
            cells_per_block = (2, 2),
            block_norm = "L2-Hys",
            visualize = True,
            feature_vector = True,
        )
    else :
        hog_feat = hog(
            gray, 
            orientations = 9,
            pixels_per_cell = (8, 8),
            cells_per_block = (2, 2),
            block_norm = "L2-Hys",
            visualize = False,
            feature_vector = True,
        )
        hog_img = None

    # siluet skin mask 16 x 16 & histogram warna CrCb
    roi_skin = get_skin_mask(roi)
    skin_sil = cv2.resize(roi_skin, (16, 16), interpolation = cv2.INTER_AREA).flatten()/255.0
    skin_ratio = float(np.mean(roi_skin > 0))

    cnts, _ = cv2.findContours(roi_skin, cv2.RETR_EXTERNAL, cv2. CHAIN_APPROX_SIMPLE)
    if cnts:
        largest = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        _, _, cw, ch = cv2.boundingRect(largest)
        extent = area/float(max(1, cw*ch))
        hull_area = cv2.contourArea(cv2.convexHull(largest))
        solidity = area/float(max(1.0, hull_area))
    else:
        extent, solidity = 0.0, 0.0

    shape_desc = np.array([skin_ratio, aspect_ratio, extent, solidity], dtype = np.float32)

    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    hist_cr = cv2.calcHist([ycrcb], [1], None, [16], [0, 256]).flatten()
    hist_cb = cv2.calcHist([ycrcb], [2], None, [16], [0, 256]).flatten()
    hist_cr /= (hist_cr.sum() + 1e-6)
    hist_cb /= (hist_cb.sum() + 1e-6)

    # fiter tekstur LBP
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins = 10, range = (0, 10), density = True)

    feat = np.concatenate([hog_feat, skin_sil, shape_desc, hist_cr, hist_cb, lbp_hist]).astype(np.float32)
    
    return (feat, hog_img) if return_hog_vis else feat

class ClassicalRPSRecognizer:
    def __init__ (self, artifact_path: str | Path = "artifacts/rps_classical.joblib"):
        self.artifact_path = Path(artifact_path)
        self.model = None
        if self.artifact_path.exists():
            self.model = joblib.load(self.artifact_path)

    def predict(self, image_bgr: np.ndarray, build_visuals: bool = False) -> dict:
        if self.model is None:
            raise FileNotFoundError(f"File Not Found ({self.artifact_path})")
        
        resized, scale = resize(image_bgr, target_width = 480)
        skin_mask = get_skin_mask(resized)
        proposals = generate_proposals(resized, skin_mask)

        if not proposals:
            h, w = resized.shape[:2]
            proposals = [(0, 0, w, h)]

        skin_proposals = [
            b for b in proposals
            if np.mean(skin_mask[b[1]:b[3], b[0]:b[2]] > 0) >= 0.08
        ]
        if skin_proposals:
            proposals = skin_proposals

        feats = np.array([extract_roi_features(resized[y1:y2, x1:x2]) for (x1, y1, x2, y2) in proposals])
        probs = self.model.predict_proba(feats)

        # ambil proposal dengan probabilitas tertinggi pada kelas gestur
        gesture_probs = probs[:, :3]
        non_bg_weight = 1.0 - probs[:, 3:4]
        weighted_scores = gesture_probs * non_bg_weight
        
        best_idx = int(np.argmax(np.max(weighted_scores, axis = 1)))
        best_cls_idx = int(np.argmax(weighted_scores[best_idx]))
        confidence = float(gesture_probs[best_idx, best_cls_idx])
        label = RPS_CLASSES[best_cls_idx]

        x1, y1, x2, y2 = proposals[best_idx]
        orig_box = (
            int(round(x1/scale)),
            int(round(y1/scale)),
            int(round(x2/scale)),
            int(round(y2/scale)),
        )

        intermediate_img = None
        if build_visuals:
            mask_vis = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR)
            for px1, py1, px2, py2 in proposals[:15]:
                cv2.rectangle(mask_vis, (px1, py1), (px2, py2), (255, 180, 0), 1)
            cv2.rectangle(mask_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            _, hog_vis = extract_roi_features(resized[y1:y2, x1:x2], return_hog_vis = True)
            hog_norm = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            hog_bgr = cv2.cvtColor(hog_norm, cv2.COLOR_GRAY2BGR)
            hog_bgr = cv2.resize(hog_bgr, (mask_vis.shape[0], mask_vis.shape[0]), interpolation = cv2.INTER_NEAREST)

            intermediate_img = np.hstack([mask_vis, hog_bgr])

        return {
            "label": label,
            "confidence": confidence,
            "bbox": orig_box,
            "intermediate_image": intermediate_img,
        }
