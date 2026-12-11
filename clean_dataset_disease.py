import csv
import hashlib
import os
import shutil
from collections import defaultdict

import cv2
import numpy as np

INPUT_DIR = "dataset_raw_disease"
CLEAN_DIR = "dataset_clean_disease"
REJECT_DIR = "rejected_disease"
REVIEW_DIR = "candidates_for_review_disease"
LOG_CSV = "cleaning_log_disease.csv"

CLASSES = ["gray_leaf_blight", "healthy", "leaf_rot", "nutrient_deficiency"]

BLUR_THRESHOLD = 100
FOLIAGE_RATIO_THRESHOLD = 0.05
HAMMING_THRESHOLDS = {
    "gray_leaf_blight": 5,
    "healthy": 3,
    "leaf_rot": 5,
    "nutrient_deficiency": 5,
}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
OVERWRITE = False
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def md5_of_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def dhash64(image_bgr):
    small = cv2.resize(image_bgr, (9, 8), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return np.packbits(bits)

def foliage_ratio(image_bgr):       #openCV 8 bit HSV: H in [0,179] (degrees/2)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([15, 30, 20]), np.array([95, 255, 255]))
    return float(np.count_nonzero(mask)) / (mask.shape[0] * mask.shape[1])

def blur_score(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def prepare_output_dirs():
    roots = [CLEAN_DIR, REJECT_DIR, REVIEW_DIR]
    non_empty = [r for r in roots
                 if os.path.isdir(r) and any(os.scandir(r))]
    if non_empty and not OVERWRITE:
        raise SystemExit(
            f"Output folder(s) already contain files- {non_empty}"
            "Delete or rename them, or set OVERWRITE = True at the top of this "
            "script. (This check prevents old and new results from mixing.)")
    if OVERWRITE:
        for r in roots:
            shutil.rmtree(r, ignore_errors=True)
    for c in CLASSES:
        for r in roots:
            os.makedirs(os.path.join(r, c), exist_ok=True)


def list_images(class_dir):
    return sorted(f for f in os.listdir(class_dir)
                  if f.lower().endswith(IMG_EXT))


def main():
    prepare_output_dirs()

    #Pass 1- find exact duplicates that appear in more than one class
    print("Pass 1- hashing files to find cross class duplicates ...")
    files = {c: list_images(os.path.join(INPUT_DIR, c)) for c in CLASSES}
    md5_classes = defaultdict(set)
    md5_cache = {}
    for c in CLASSES:
        for name in files[c]:
            h = md5_of_file(os.path.join(INPUT_DIR, c, name))
            md5_cache[(c, name)] = h
            md5_classes[h].add(c)
    conflict_hashes = {h for h, cs in md5_classes.items() if len(cs) > 1}
    print(f"cross class duplicate hashes: {len(conflict_hashes)}")

    # Pass 2- per class cleaning
    summary, log_rows = {}, []
    for c in CLASSES:
        thr = HAMMING_THRESHOLDS[c]
        seen_md5 = set()
        kept_hashes = np.zeros((max(len(files[c]), 1), 8), dtype=np.uint8)
        n_kept = 0
        counts = dict(clean=0, unreadable=0, cross_class_conflict=0,
                      exact_dup=0, near_dup_flagged=0, background_reject=0,
                      blur_reject=0)

        def reject(img_path, name, reason, folder):
            shutil.copy(img_path, os.path.join(folder, c, name))
            counts[reason] += 1
            log_rows.append([c, name, reason])

        for name in files[c]:
            path = os.path.join(INPUT_DIR, c, name)
            image = cv2.imread(path)
            if image is None:
                counts["unreadable"] += 1
                log_rows.append([c, name, "unreadable"])
                continue

            h = md5_cache[(c, name)]
            if h in conflict_hashes:                    # same file, other class
                reject(path, name, "cross_class_conflict", REJECT_DIR)
                continue
            if h in seen_md5:                           # same file, same class
                reject(path, name, "exact_dup", REJECT_DIR)
                continue
            seen_md5.add(h)

            ph = dhash64(image)
            if n_kept and (POPCOUNT[np.bitwise_xor(kept_hashes[:n_kept], ph)]
                           .sum(axis=1).min() <= thr):
                reject(path, name, "near_dup_flagged", REVIEW_DIR)
                continue

            if foliage_ratio(image) < FOLIAGE_RATIO_THRESHOLD:
                reject(path, name, "background_reject", REJECT_DIR)
                continue
            if blur_score(image) < BLUR_THRESHOLD:
                reject(path, name, "blur_reject", REJECT_DIR)
                continue

            shutil.copy(path, os.path.join(CLEAN_DIR, c, name))
            kept_hashes[n_kept] = ph          # only KEPT images become references
            n_kept += 1
            counts["clean"] += 1
            log_rows.append([c, name, "clean"])

        counts["raw_total"] = len(files[c])
        summary[c] = counts

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "image", "status"])
        w.writerows(log_rows)

    print("Dataset cleaning finished")
    for c in CLASSES:
        s = summary[c]
        print("-" * 44)
        print(c)
        print(f"raw images               : {s['raw_total']}")
        print(f"unreadable               : {s['unreadable']}")
        print(f"cross class conflicts    : {s['cross_class_conflict']}")
        print(f"exact duplicates         : {s['exact_dup']}")
        print(f"near duplicates (review) : {s['near_dup_flagged']}")
        print(f"non foliage (bg) rejects : {s['background_reject']}")
        print(f"blurry rejects           : {s['blur_reject']}")
        print(f"CLEAN                    : {s['clean']}")

    print(f"Per image log: {LOG_CSV}")
    print("NEXT - inspect candidates_for_review_disease/<class>/ manually.")
    print("Genuinely different images -> MOVE them into "
          "dataset_clean_disease/<class>/ (and record how many you restored).")
    print("Real near-duplicates -> leave them where they are.")
    print("Only then run 02_build_stage2_manifests.py.")


if __name__ == "__main__":
    main()
