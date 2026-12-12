import sys
import time
from collections import defaultdict
from pathlib import Path
import cv2
import joblib
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classical_cards import (
    ALL_52_CLASSES,
    CARD_RANKS,
    CARD_SUITS,
    ClassicalCardRecognizer,
    extract_corner_glyphs,
    find_card_quad,
    warp_card,
)

DATASET_DIR = Path("dataset/playing-cards")
ARTIFACT_PATH = Path("artifacts/cards_templates.joblib")

def parse_card_class(label_path: Path) -> str:
    line = label_path.read_text(encoding="utf-8").strip().splitlines()[0]
    cls_id = int(line.split()[0])
    return ALL_52_CLASSES[cls_id]

def select_representative_templates(samples: list[np.ndarray], k: int = 5) -> list[np.ndarray]:
    if not samples:
        return []
    stack = np.array(samples, dtype=np.float32)
    mean_tmpl = np.mean(stack, axis=0)

    # pilih k sampel dengan korelasi tertinggi terhadap rata-rata kelas untuk membuang outlier
    scores = []
    for idx, sample in enumerate(stack):
        corr = float(cv2.matchTemplate(sample, mean_tmpl, cv2.TM_CCOEFF_NORMED)[0, 0])
        scores.append((corr, idx))
    scores.sort(reverse=True)

    selected = [mean_tmpl]
    for _, idx in scores[:k]:
        selected.append(stack[idx])
    return selected

def main():
    t0 = time.perf_counter()
    train_img_dir = DATASET_DIR/"train"/"images"
    train_lbl_dir = DATASET_DIR/"train"/"labels"

    rank_samples: dict[str, list[np.ndarray]] = defaultdict(list)
    suit_samples: dict[str, list[np.ndarray]] = defaultdict(list)

    img_paths = sorted(train_img_dir.glob("*.*"))
    print(f"Mengekstrak template Rank dan Suit dari {len(img_paths)} citra latih...")

    for img_path in img_paths:
        lbl_path = train_lbl_dir/f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        card_label = parse_card_class(lbl_path)
        rank_name = card_label[:-1]
        suit_name = card_label[-1]

        img = cv2.imread(str(img_path))
        quad = find_card_quad(img)
        warped = warp_card(img, quad)
        glyphs = extract_corner_glyphs(warped)

        if np.mean(glyphs["rank_glyph"] > 0) > 0.05:
            rank_samples[rank_name].append(glyphs["rank_glyph"])
        if np.mean(glyphs["suit_glyph"] > 0) > 0.05:
            suit_samples[suit_name].append(glyphs["suit_glyph"])

    templates = {"ranks": {}, "suits": {}}
    for r in CARD_RANKS:
        templates["ranks"][r] = select_representative_templates(rank_samples[r], k=5)
        print(f"  Rank {r:>2}: {len(rank_samples[r])} sampel valid -> {len(templates['ranks'][r])} template")

    for s in CARD_SUITS:
        templates["suits"][s] = select_representative_templates(suit_samples[s], k=5)
        print(f"  Suit {s:>2}: {len(suit_samples[s])} sampel valid -> {len(templates['suits'][s])} template")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(templates, ARTIFACT_PATH)
    print(f"Template kartu disimpan ke {ARTIFACT_PATH} ({time.perf_counter() - t0:.1f} dtk)")

    # eval validation set (1.040 citra, 52 kelas utuh)
    recognizer = ClassicalCardRecognizer(ARTIFACT_PATH)
    val_img_dir = DATASET_DIR/"valid"/"images"
    val_lbl_dir = DATASET_DIR/"valid"/"labels"

    correct, total = 0, 0
    for img_path in sorted(val_img_dir.glob("*.*")):
        lbl_path = val_lbl_dir/f"{img_path.stem}.txt"
        gt_label = parse_card_class(lbl_path)
        img = cv2.imread(str(img_path))

        res = recognizer.predict(img, build_visuals=False)
        if res["label"] == gt_label:
            correct+=1
        total+=1

    print(f"Akurasi Validation Set Kartu Remi 52 Kelas ({total} citra): {correct}/{total} ({correct / total * 100:.2f}%)")

if __name__ == "__main__":
    main()