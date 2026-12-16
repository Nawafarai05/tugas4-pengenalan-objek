from pathlib import Path
import cv2
import joblib
import numpy as np
from skimage.feature import hog

CARD_RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
CARD_SUITS = ["C", "D", "H", "S"]
ALL_52_CLASSES = sorted([f"{r}{s}" for r in CARD_RANKS for s in CARD_SUITS])  # urutan sama dengan data.yaml

WARP_W, WARP_H = 200, 280   # rasio kartu remi standar 2.5 x 3.5 (0.714)
CARD_AR = WARP_W / WARP_H
CORNER = (slice(0, 72), slice(0, 40))  # area indeks rank + suit di pojok kiri atas hasil warp

# === NORMALISASI KECERAHAN ===

WHITE_TARGET = 255.0  # dipilih dari perbandingan di validation set (150/200/230/255 -> 255 terbaik)

def normalize_brightness(bgr_img: np.ndarray) -> np.ndarray:
    # ambang segmentasi kartu bersifat absolut (min kanal BGR > 130), jadi pada citra gelap kertas putih
    # tidak lolos. Citra diregangkan linear agar area paling terang (persentil 99,5 dari min kanal,
    # biasanya margin putih kartu) menjadi WHITE_TARGET. Saturasi HSV tidak berubah oleh penskalaan ini.
    ref = float(np.percentile(bgr_img.min(axis=2), 99.5))
    alpha = min(4.0, WHITE_TARGET/max(ref, 1.0))  # dibatasi 4x supaya derau citra sangat gelap tidak meledak
    if alpha <= 1.0:
        return bgr_img
    return cv2.convertScaleAbs(bgr_img, alpha=alpha, beta=0)

# === DETEKSI & KOREKSI ORIENTASI KARTU ===

def order_clockwise(pts: np.ndarray) -> np.ndarray:
    # urutkan 4 titik searah jarum jam berdasarkan sudut terhadap pusat (tahan terhadap rotasi berapa pun,
    # cara sum/diff yang lama gagal saat kartu miring sekitar 45 derajat)
    pts = pts.reshape(4, 2).astype(np.float32)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1]-c[1], pts[:, 0]-c[0]))]
    # titik pertama dipilih agar sisi pertama adalah sisi pendek -> hasil warp selalu potrait
    if np.linalg.norm(pts[1]-pts[0]) > np.linalg.norm(pts[2]-pts[1]):
        pts = np.roll(pts, -1, axis=0)
    return pts

def warp_card(bgr_img: np.ndarray, quad: np.ndarray, size: tuple[int, int] = (WARP_W, WARP_H)) -> np.ndarray:
    w, h = size
    dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(order_clockwise(quad), dst)
    return cv2.warpPerspective(bgr_img, M, (w, h))

def _margin_whiteness(bgr_img: np.ndarray, quad: np.ndarray) -> float:
    # verifikasi kandidat: kartu remi selalu punya margin putih di sepanjang tepinya
    wp = warp_card(bgr_img, quad, (100, 140))
    mn = wp.min(axis=2).astype(np.float32)
    sat = cv2.cvtColor(wp, cv2.COLOR_BGR2HSV)[:, :, 1]
    band = np.zeros(mn.shape, bool)
    band[5:12, 8:-8] = True
    band[-12:-5, 8:-8] = True
    band[8:-8, 4:8] = True
    band[8:-8, -8:-4] = True
    white = (mn > 0.75*np.percentile(mn[band], 90)) & (sat < 60)
    return float(white[band].mean())

def card_mask_candidates(bgr_img: np.ndarray) -> list[np.ndarray]:
    # segmentasi area putih (min kanal BGR tinggi & saturasi rendah) di beberapa threshold
    sat = cv2.GaussianBlur(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
    min_ch = cv2.GaussianBlur(bgr_img.min(axis=2), (5, 5), 0)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    # tepi Canny dipakai untuk memutus sambungan kartu dengan batu/latar terang di sebelahnya
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120), np.ones((3, 3), np.uint8))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    masks = []
    for t in (130, 150, 170, 190, 210):
        raw = ((min_ch > t) & (sat < 60)).astype(np.uint8)*255
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k_close)
        for k in (9, 31):
            masks.append(cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
        cut = cv2.bitwise_and(raw, cv2.bitwise_not(edges))
        masks.append(cv2.morphologyEx(cut, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return masks

def find_card_quad(bgr_img: np.ndarray) -> tuple[np.ndarray, bool]:
    h, w = bgr_img.shape[:2]
    img_area = float(h*w)
    best_quad, best_score = None, -1e9

    for m in card_mask_candidates(bgr_img):
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            hull = cv2.convexHull(cnt)
            area = cv2.contourArea(hull)
            if area < 0.02*img_area or area > 0.9*img_area:
                continue
            rect = cv2.minAreaRect(hull)
            rw, rh = rect[1]
            fill = area/max(1.0, rw*rh)                  # seberapa persegi panjang
            ar = min(rw, rh)/max(1.0, max(rw, rh))        # rasio sisi pendek/panjang
            if fill < 0.75 or abs(ar-CARD_AR) > 0.2:
                continue
            quad = cv2.boxPoints(rect).astype(np.float32)
            score = 3*fill - 4*abs(ar-CARD_AR) + 0.5*area/img_area + 3*_margin_whiteness(bgr_img, quad)
            if score > best_score:
                best_score, best_quad = score, quad

    if best_quad is not None:
        return best_quad, True
    # fallback: kotak tengah citra kalau kartu tidak ditemukan
    fallback = np.array([[w*0.25, h*0.15], [w*0.75, h*0.15], [w*0.75, h*0.85], [w*0.25, h*0.85]], dtype=np.float32)
    return fallback, False

# === EKSTRAKSI FITUR ===

def _darkness(warped_bgr: np.ndarray) -> np.ndarray:
    # normalisasi pencahayaan (bayangan/gradasi pada kartu) lalu ubah ke "tingkat tinta" 0..1
    g = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = g/max(1.0, float(np.percentile(g, 95)))
    return np.clip(1.0-g, 0.0, 1.0)

def extract_card_features(warped_bgr: np.ndarray) -> np.ndarray:
    dark = _darkness(warped_bgr)

    # HOG pojok indeks (bentuk rank & suit)
    corner = cv2.resize(dark[CORNER], (40, 72), interpolation=cv2.INTER_AREA)
    hog_corner = hog(corner, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")

    # HOG seluruh kartu (susunan pip untuk angka, gambar untuk J/Q/K)
    whole = cv2.resize(dark, (50, 70), interpolation=cv2.INTER_AREA)
    hog_whole = hog(whole, orientations=9, pixels_per_cell=(10, 10), cells_per_block=(2, 2), block_norm="L2-Hys")

    # warna tinta di pojok: membedakan merah (D, H) vs hitam (C, S)
    patch = warped_bgr[CORNER].astype(np.float32)
    ink = dark[CORNER] > 0.35
    red = (patch[:, :, 2]-np.maximum(patch[:, :, 0], patch[:, :, 1]))/255.0
    color = np.array([red[ink].mean(), (red[ink] > 0.2).mean()] if ink.any() else [0.0, 0.0], dtype=np.float32)*10

    return np.concatenate([hog_corner, hog_whole, color]).astype(np.float32)

def card_feature_views(warped_bgr: np.ndarray) -> list[np.ndarray]:
    # kartu punya indeks di pojok kiri atas & kanan bawah -> pakai kedua orientasi (0 dan 180 derajat)
    return [extract_card_features(warped_bgr), extract_card_features(cv2.rotate(warped_bgr, cv2.ROTATE_180))]

# === CLASSIFIER ===

class ClassicalCardRecognizer:
    def __init__(self, artifact_path: str | Path = "artifacts/cards_classical.joblib"):
        self.artifact_path = Path(artifact_path)
        self.model = None
        self.classes = ALL_52_CLASSES
        if self.artifact_path.exists():
            art = joblib.load(self.artifact_path)
            self.model = art["model"]
            self.classes = art["classes"]

    def predict(self, image_bgr: np.ndarray, build_visuals: bool = False) -> dict:
        if self.model is None:
            raise FileNotFoundError(f"Artefak classifier kartu belum ditemukan di {self.artifact_path}")

        # normalisasi dulu, lalu segmentasi + warp dari citra ternormalisasi (sama dengan saat pelatihan)
        norm_bgr = normalize_brightness(image_bgr)
        quad, found = find_card_quad(norm_bgr)
        warped = warp_card(norm_bgr, quad)

        # skor SVM dari kedua orientasi dijumlahkan, lalu diambil kelas dengan skor tertinggi
        scores = self.model.decision_function(np.array(card_feature_views(warped))).sum(axis=0)
        best = int(np.argmax(scores))
        label = self.classes[best]
        prob = np.exp(scores-scores.max())
        confidence = float(prob[best]/prob.sum())  # softmax skor SVM, sebagai ukuran keyakinan relatif

        x1 = int(max(0, quad[:, 0].min()))
        y1 = int(max(0, quad[:, 1].min()))
        x2 = int(min(image_bgr.shape[1], quad[:, 0].max()))
        y2 = int(min(image_bgr.shape[0], quad[:, 1].max()))

        intermediate_img = None
        if build_visuals:
            # panel kontur digambar di citra ternormalisasi agar langkah normalisasi terlihat di GUI
            intermediate_img = self._build_visuals(norm_bgr, quad, warped, label, found)

        return {
            "label": label,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2),
            "intermediate_image": intermediate_img,
        }

    def _build_visuals(self, image_bgr, quad, warped, label, found) -> np.ndarray:
        # panel 1: kontur kartu terdeteksi, panel 2: hasil warp + area pojok, panel 3-4: visualisasi HOG
        det_vis = image_bgr.copy()
        cv2.polylines(det_vis, [quad.astype(np.int32)], True, (0, 255, 0) if found else (0, 0, 255), 3)
        det_vis = cv2.resize(det_vis, (int(round(det_vis.shape[1]*WARP_H/det_vis.shape[0])), WARP_H))

        warp_vis = warped.copy()
        cv2.rectangle(warp_vis, (CORNER[1].start, CORNER[0].start), (CORNER[1].stop, CORNER[0].stop), (255, 180, 0), 2)

        dark = _darkness(warped)
        corner = cv2.resize(dark[CORNER], (40, 72), interpolation=cv2.INTER_AREA)
        _, hog_c = hog(corner, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
        whole = cv2.resize(dark, (50, 70), interpolation=cv2.INTER_AREA)
        _, hog_w = hog(whole, orientations=9, pixels_per_cell=(10, 10), cells_per_block=(2, 2), visualize=True)

        def to_panel(hog_img, width):
            norm = cv2.normalize(hog_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            h = int(round(hog_img.shape[0]*width/hog_img.shape[1]))
            panel = np.zeros((WARP_H, width, 3), np.uint8)
            panel[:min(h, WARP_H)] = cv2.cvtColor(cv2.resize(norm, (width, h), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)[:WARP_H]
            return panel

        hog_corner_panel = to_panel(hog_c, 120)
        cv2.putText(hog_corner_panel, f"Pred: {label}", (6, WARP_H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return np.hstack([det_vis, warp_vis, hog_corner_panel, to_panel(hog_w, WARP_W)])
