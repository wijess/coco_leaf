
"""
Stage 1 : coconut vs non-coconut          (sigmoid = P(non-coconut); 0 = coconut)
Stage 2a: healthy / gray_leaf_blight / leaf_rot   (softmax)
Stage 2b: nutrient deficiency absent/present      (sigmoid = P(deficiency))
Stage 2a and 2b are INDEPENDENT heads run on every confirmed coconut leaf, so a
leaf can be e.g. "gray_leaf_blight + deficiency present".
"""
import sys
import os
import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

IMG_SIZE = 224

# Project root (script eka root eke nam: dirname(abspath(__file__))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STAGE1_PATH = os.path.join(BASE_DIR, "coconut_finetuned_best.keras")
STAGE2A_PATH = os.path.join(BASE_DIR, "models", "stage2a_kfold_best.keras")
STAGE2B_PATH = os.path.join(BASE_DIR, "models", "stage2b_full_kfold_best.keras")  # primary (unscreened) dataset


STAGE2A_CLASSES = ["healthy", "gray_leaf_blight", "leaf_rot"]   # = manifest label order
MIN_CONF_2A = 0.60
MIN_CONF_2B = 0.60

stage1 = load_model(STAGE1_PATH, compile=False)
stage2a = load_model(STAGE2A_PATH, compile=False)
stage2b = load_model(STAGE2B_PATH, compile=False)


def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return preprocess_input(np.expand_dims(img.astype("float32"), axis=0))


def predict_pipeline(path):
    x = preprocess_image(path)
    print("=" * 56)
    print(f"Image: {path}")
    print("=" * 56)

    #Stage 1
    p_non = float(stage1.predict(x, verbose=0)[0][0])      # P(non-coconut)
    if p_non >= 0.5:
        print(f"Stage 1 : REJECTED - not a coconut leaf "
              f"({p_non*100:.2f}% non-coconut)")
        return {"coconut": False}
    coconut_conf = (1 - p_non) * 100
    print(f"Stage 1 : coconut leaf ({coconut_conf:.2f}% confidence)")

    #Stage 2a
    probs = stage2a.predict(x, verbose=0)[0]
    k = int(np.argmax(probs))
    conf_a = float(probs[k])
    disease = STAGE2A_CLASSES[k] if conf_a >= MIN_CONF_2A else "uncertain"
    print(f"Stage 2a: disease type = {disease} ({conf_a*100:.2f}%)")
    for name, p in zip(STAGE2A_CLASSES, probs):
        print(f"{name:18s}{p*100:6.2f}%")

    #Stage 2b
    p_def = float(stage2b.predict(x, verbose=0)[0][0])      # P(deficiency present)
    conf_b = max(p_def, 1 - p_def)
    if conf_b < MIN_CONF_2B:
        deficiency = "uncertain"
    else:
        deficiency = "PRESENT" if p_def > 0.5 else "ABSENT"
    print(f"Stage 2b: nutrient deficiency = {deficiency} "
          f"(P(deficiency) = {p_def*100:.2f}%)")

    print("-" * 56)
    print(f"FINAL  leaf: coconut | disease: {disease} | "
          f"nutrient deficiency: {deficiency}")
    if deficiency == "PRESENT":
        print("NOTE   Stage 2a was trained without deficiency leaves, so its "
              "disease label is less reliable for this image.")
    return {"coconut": True, "disease": disease, "disease_conf": conf_a,
            "deficiency": deficiency, "p_deficiency": p_def}


if __name__ == "__main__":
    images = sys.argv[1:] or [os.path.join(BASE_DIR, "test_images", "leaf4.jpg")]
    for p in images:
        predict_pipeline(p)
