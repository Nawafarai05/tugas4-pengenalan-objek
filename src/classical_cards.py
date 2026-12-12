from pathlib import Path
import cv2
import joblib
import numpy as np

CARD_RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
CARD_SUITS = ["C", "D", "H", "S"]
ALL_52_CLASSES = sorted([f"{r}{s}" for r in CARD_RANKS for s in CARD_SUITS])

WARP_W, WARP_H = 200, 300

def order_quad_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4,2).astype(np.float32)
    rect = np.zeros((4,2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]      # kiri atas
    rect[2] = pts[np.argmax(s)]      # kanan bawah
    rect[1] = pts[np.argmin(diff)]   # kanan atas
    rect[3] = pts[np.argmax(diff)]   # kiri bawah

    # memastikan posisi kartu dalam posisi potrait
    w_top = np.linalg.norm(rect[1]-rect[0])
    h_left = np.linalg.norm(rect[3]-rect[0])
    if w_top > h_left:
        rect = np.array([rect[1], rect[2], rect[3], rect[0]], dtype=np.float32)
    return rect

def warp_card(bgr_img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    ordered = order_quad_points(quad)
    dst = np.array(
        [[0, 0], [WARP_W-1, 0], [WARP_W-1, WARP_H-1], [0, WARP_H-1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(ordered, dst)

    return cv2.warpPerspective(bgr_img, M, (WARP_W, WARP_H))

def find_card_quad(bgr_img: np.ndarray) -> np.ndarray:
    h, w = bgr_img.shape[:2]
    img_area = float(h*w)

    min_bgr = np.min(bgr_img, axis=2)
    blur_min = cv2.GaussianBlur(min_bgr, (5, 5), 0)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blur_gray = cv2.GaussianBlur(gray, (5, 5), 0)

    masks = []
    _, m_otsu_min = cv2.threshold(blur_min, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    _, m_otsu_gray = cv2.threshold(blur_gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    masks.extend([m_otsu_min, m_otsu_gray])
    for th in (165, 190, 210):
        _, m_fix = cv2.threshold(blur_min, th, 255, cv2.THRESH_BINARY)
        masks.append(m_fix)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    best_quad = None
    best_score = -1e9
    fallback_quad = None
    fallback_area = 0.0

    for m in masks:
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.04*img_area or area > 0.92*img_area:
                continue

            peri = cv2.arcLength(cnt, True)
            quad = None
            for eps in (0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(cnt, eps*peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(np.float32)
                    break

            if quad is None:
                rect = cv2.minAreaRect(cnt)
                quad = cv2.boxPoints(rect).astype(np.float32)

            if area > fallback_area:
                fallback_area = area
                fallback_quad = quad

            ordered = order_quad_points(quad)
            cw = np.linalg.norm(ordered[1]-ordered[0])
            ch = np.linalg.norm(ordered[3]-ordered[0])
            if ch < 10 or cw < 10:
                continue

            ar = cw/ch
            if not (0.50 <= ar <= 0.88):
                continue

            poly_area = max(1.0, cv2.contourArea(ordered))
            rectangularity = min(1.2, area/poly_area)
            if rectangularity < 0.80:
                continue

            warped = warp_card(bgr_img, ordered)
            whiteness = float(np.mean(np.min(warped[15:-15, 15:-15], axis=2)))/255.0
            ar_score = 1.0-abs(ar-0.71)
            score = (rectangularity*2.0) + ar_score + (whiteness*2.5) + (area/img_area)

            if score > best_score:
                best_score = score
                best_quad = ordered

    if best_quad is not None:
        return best_quad
    if fallback_quad is not None:
        return order_quad_points(fallback_quad)

    return np.array(
        [[w*0.2, h*0.15], [w*0.8, h*0.15], [w*0.8, h*0.85], [w*0.2, h*0.85]],
        dtype=np.float32,
    )

def extract_corner_glyphs(warped_bgr: np.ndarray) -> dict:
    # mengambil bagian pojok kiri atas
    patch = warped_bgr[8:112, 6:54]
    min_ch = np.min(patch, axis=2)
    _, bin_inv = cv2.threshold(min_ch, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    bin_inv[:2, :] = 0
    bin_inv[:, :2] = 0
    bin_inv[-2:, :] = 0

    # klo kiri atas terdegradasi, coba ambil dari kanan bawah lalu diputar 180 derajat
    if np.mean(bin_inv > 0) < 0.025:
        warped_bgr = cv2.rotate(warped_bgr, cv2.ROTATE_180)
        patch = warped_bgr[8:112, 6:54]
        min_ch = np.min(patch, axis=2)
        _, bin_inv = cv2.threshold(min_ch, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        bin_inv[:2, :] = 0
        bin_inv[:, :2] = 0
        bin_inv[-2:, :] = 0

    contours, _ = cv2.findContours(bin_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < 18 or bh < 8 or bw < 3:
            continue
        boxes.append((x, y, x+bw, y+bh))

    boxes.sort(key=lambda b: b[1])  # urutkan dari atas ke bawah

    rank_glyph = np.zeros((48, 32), dtype=np.uint8)
    suit_glyph = np.zeros((32, 32), dtype=np.uint8)
    redness = 0.0
    rank_box = None
    suit_box = None

    if boxes:
        rx1, ry1, rx2, ry2 = boxes[0]
        rank_cy = (ry1+ry2)/2.0
        used_idx = {0}

        # menggabungan digit 1 dan 0 kalau nomornya 10
        for i in range(1, len(boxes)):
            bx1, by1, bx2, by2 = boxes[i]
            b_cy = (by1+by2)/2.0
            if abs(b_cy-rank_cy) <= 10.0:
                rx1 = min(rx1, bx1)
                ry1 = min(ry1, by1)
                rx2 = max(rx2, bx2)
                ry2 = max(ry2, by2)
                used_idx.add(i)

        rank_box = (rx1, ry1, rx2, ry2)
        rank_crop = bin_inv[ry1:ry2, rx1:rx2]
        if rank_crop.size > 0:
            rank_glyph = cv2.resize(rank_crop, (32, 48), interpolation=cv2.INTER_AREA)

        # mengambil suit kartu
        for i in range(len(boxes)):
            if i in used_idx:
                continue
            bx1, by1, bx2, by2 = boxes[i]
            if by1 >= ry2-2:
                suit_box = (bx1, by1, bx2, by2)
                suit_crop = bin_inv[by1:by2, bx1:bx2]
                if suit_crop.size > 0:
                    suit_glyph = cv2.resize(suit_crop, (32, 32), interpolation=cv2.INTER_AREA)
                    suit_bgr = patch[by1:by2, bx1:bx2]
                    ink_mask = suit_crop > 0
                    if np.any(ink_mask):
                        r_vals = suit_bgr[:, :, 2][ink_mask].astype(np.float32)
                        b_vals = suit_bgr[:, :, 0][ink_mask].astype(np.float32)
                        redness = float(np.mean(r_vals - b_vals))
                break

    return {
        "warped_bgr": warped_bgr,
        "patch_bgr": patch,
        "patch_bin": bin_inv,
        "rank_glyph": rank_glyph,
        "suit_glyph": suit_glyph,
        "redness": redness,
        "rank_box": rank_box,
        "suit_box": suit_box,
    }

class ClassicalCardRecognizer:
    def __init__(self, artifact_path: str | Path = "artifacts/cards_templates.joblib"):
        self.artifact_path = Path(artifact_path)
        self.templates = None
        if self.artifact_path.exists():
            self.templates = joblib.load(self.artifact_path)

    def predict(self, image_bgr: np.ndarray, build_visuals: bool = False) -> dict:
        if self.templates is None:
            raise FileNotFoundError(f"Artefak template kartu belum ditemukan di {self.artifact_path}")

        quad = find_card_quad(image_bgr)
        warped = warp_card(image_bgr, quad)
        glyph_data = extract_corner_glyphs(warped)

        rank_img = glyph_data["rank_glyph"].astype(np.float32)
        suit_img = glyph_data["suit_glyph"].astype(np.float32)
        redness = glyph_data["redness"]

        # matching untuk 13 ranks
        best_rank = "A"
        best_rank_score = -1.0
        for rank_name, tmpl_list in self.templates["ranks"].items():
            scores = [
                float(cv2.matchTemplate(rank_img, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                for tmpl in tmpl_list
            ]
            score = max(scores) if scores else -1.0
            if score > best_rank_score:
                best_rank_score = score
                best_rank = rank_name

        # matching untuk 4 suit dan pembobotan warna merah (D, H) vs hitam (C, S)
        is_red = redness > 28.0
        best_suit = "S"
        best_suit_score = -1.0
        for suit_name, tmpl_list in self.templates["suits"].items():
            scores = [
                float(cv2.matchTemplate(suit_img, tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                for tmpl in tmpl_list
            ]
            score = max(scores) if scores else -1.0
            suit_is_red = suit_name in ("D", "H")
            if is_red == suit_is_red:
                score += 0.15
            else:
                score -= 0.15

            if score > best_suit_score:
                best_suit_score = score
                best_suit = suit_name

        label = f"{best_rank}{best_suit}"
        conf = float(np.clip((max(0.0, best_rank_score)+max(0.0, min(1.0, best_suit_score)))/2.0, 0.0, 1.0))

        x1 = int(max(0, np.min(quad[:, 0])))
        y1 = int(max(0, np.min(quad[:, 1])))
        x2 = int(min(image_bgr.shape[1], np.max(quad[:, 0])))
        y2 = int(min(image_bgr.shape[0], np.max(quad[:, 1])))

        intermediate_img = None
        if build_visuals:
            warp_vis = glyph_data["warped_bgr"].copy()
            cv2.rectangle(warp_vis, (6, 8), (54, 112), (255, 180, 0), 2)
            if glyph_data["rank_box"] is not None:
                rx1, ry1, rx2, ry2 = glyph_data["rank_box"]
                cv2.rectangle(warp_vis, (6+rx1, 8+ry1), (6+rx2, 8+ry2), (0, 255, 0), 1)
            if glyph_data["suit_box"] is not None:
                sx1, sy1, sx2, sy2 = glyph_data["suit_box"]
                cv2.rectangle(warp_vis, (6+sx1, 8+sy1), (6+sx2, 8+sy2), (0, 0, 255), 1)

            glyph_canvas = np.zeros((WARP_H, 140, 3), dtype=np.uint8)
            r_vis = cv2.resize(glyph_data["rank_glyph"], (96, 120), interpolation=cv2.INTER_NEAREST)
            s_vis = cv2.resize(glyph_data["suit_glyph"], (96, 96), interpolation=cv2.INTER_NEAREST)
            glyph_canvas[20:140, 22:118] = cv2.cvtColor(r_vis, cv2.COLOR_GRAY2BGR)
            glyph_canvas[165:261, 22:118] = cv2.cvtColor(s_vis, cv2.COLOR_GRAY2BGR)
            cv2.putText(glyph_canvas, f"Rank: {best_rank}", (18, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(glyph_canvas, f"Suit: {best_suit}", (18, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

            intermediate_img = np.hstack([warp_vis, glyph_canvas])

        return {
            "label": label,
            "confidence": conf,
            "bbox": (x1, y1, x2, y2),
            "intermediate_image": intermediate_img,
        }