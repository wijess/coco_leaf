import csv
import os
import cv2
import numpy as np

SOURCE_DIR = "dataset_clean_disease"
MANIFEST_DIR = "manifests" #manifest = inventory
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

STAGE2A_CLASSES = ["healthy", "gray_leaf_blight", "leaf_rot"]   # label 0,1,2
DEFICIENCY_CLASS = "nutrient_deficiency"

# Screening / audit settings
THRESHOLD_PERCENTILE = 10   # of the yellow ratio in the nutrient_deficiency class
THRESHOLD_FLOOR = 0.02

FOLIAGE_LO, FOLIAGE_HI = np.array([15, 30, 20]), np.array([95, 255, 255])
YELLOW_LO, YELLOW_HI = np.array([15, 40, 40]), np.array([35, 255, 255])


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMG_EXT))


def yellow_ratio(path):
    img = cv2.imread(path)
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    foliage = np.count_nonzero(cv2.inRange(hsv, FOLIAGE_LO, FOLIAGE_HI))
    if foliage == 0:
        return None
    yellow = np.count_nonzero(cv2.inRange(hsv, YELLOW_LO, YELLOW_HI))
    return yellow / foliage

def write_manifest(path, rows, class_names):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "label"])
        for p, cname in rows:
            w.writerow([p, cname, class_names.index(cname)])

def main():
    os.makedirs(MANIFEST_DIR, exist_ok=True)

    disease_files = {c: list_images(os.path.join(SOURCE_DIR, c))
                     for c in STAGE2A_CLASSES}
    nd_files = list_images(os.path.join(SOURCE_DIR, DEFICIENCY_CLASS))

    #Stage 2a manifest (3 classes, no screening)
    rows_2a = [(p, c) for c in STAGE2A_CLASSES for p in disease_files[c]]
    write_manifest(os.path.join(MANIFEST_DIR, "stage2a.csv"),
                   rows_2a, STAGE2A_CLASSES)

    #Stage 2b: full manifest
    neg_rows = [(p, "negative") for c in STAGE2A_CLASSES
                for p in disease_files[c]]
    pos_rows = [(p, "positive") for p in nd_files]
    classes_2b = ["negative", "positive"]                    # 0, 1
    write_manifest(os.path.join(MANIFEST_DIR, "stage2b_full.csv"),
                   neg_rows + pos_rows, classes_2b)

    #Yellow-ratio (also drives the ablation set)
    print("Computing yellow ratios (foliage-normalised)")
    nd_ratios = [r for r in (yellow_ratio(p) for p in nd_files) if r is not None]
    nd_ratios = np.array(nd_ratios)
    threshold = max(THRESHOLD_FLOOR,
                    float(np.percentile(nd_ratios, THRESHOLD_PERCENTILE)))
    print(f"  nutrient_deficiency: n={len(nd_ratios)}  mean={nd_ratios.mean():.4f}  "
          f"std={nd_ratios.std():.4f}  P{THRESHOLD_PERCENTILE}={threshold:.4f}")

    audit_rows, screened_neg = [], []
    print("Share of each negative class that looks 'deficiency like' "
          f"(yellow ratio >= {threshold:.4f}):")
    for c in STAGE2A_CLASSES:
        flagged = 0
        total = 0
        for p in disease_files[c]:
            r = yellow_ratio(p)
            if r is None:
                continue
            total += 1
            is_flagged = r >= threshold
            flagged += is_flagged
            audit_rows.append([c, p, f"{r:.4f}", is_flagged])
            if not is_flagged:
                screened_neg.append((p, "negative"))
        pct = 100 * flagged / total if total else 0
        print(f"  {c:18s} total={total:5d}  flagged={flagged:5d} ({pct:5.1f}%)")

    with open(os.path.join(MANIFEST_DIR, "stage2b_yellow_audit.csv"),
              "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "path", "yellow_ratio", "flagged"])
        w.writerows(audit_rows)

    write_manifest(os.path.join(MANIFEST_DIR, "stage2b_screened.csv"),
                   screened_neg + pos_rows, classes_2b)

    print(" " + "=" * 52)
    print("MANIFESTS WRITTEN (counts for the paper)")
    print("=" * 52)
    for c in STAGE2A_CLASSES:
        print(f"  Stage 2a  {c:18s}: {len(disease_files[c])}")
    print(f"  Stage 2b  positive (nutrient_deficiency): {len(pos_rows)}")
    print(f"  Stage 2b  negative, FULL     : {len(neg_rows)}   (primary)")
    print(f"  Stage 2b  negative, SCREENED : {len(screened_neg)}   (ablation)")
    print("Boron deficiency symptoms (structural malformation) are not "
          "captured by colour cues -> disclose as a limitation.")


if __name__ == "__main__":
    main()
