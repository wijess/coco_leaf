"""
  python train_stage.py --manifest manifests/stage2a.csv       --mode holdout
  python train_stage.py --manifest manifests/stage2a.csv       --mode kfold (stratified 5 fold)
  python train_stage.py --manifest manifests/stage2b_full.csv  --mode holdout (stratified hold out)
  python train_stage.py --manifest manifests/stage2b_full.csv  --mode kfold
  python train_stage.py --manifest manifests/stage2b_screened.csv --mode kfold
"""
import os
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"

import argparse
import csv
import json
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             classification_report, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout,
                                     GlobalAveragePooling2D)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
NEAR_DUP_HAMMING = 5
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = {int(r["label"]): r["class"] for r in rows}
    class_names = [names[i] for i in sorted(names)]
    paths = np.array([r["path"] for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    return paths, labels, class_names


def dhash64(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).flatten())


def load_all(paths, labels):
    """Decode every image ONCE as uint8 RGB 224x224 + a 64-bit dHash."""
    X = np.empty((len(paths), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    H = np.empty((len(paths), 8), dtype=np.uint8)
    keep = np.zeros(len(paths), dtype=bool)
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            print(f"  skipping unreadable file: {p}")
            continue
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE))
        X[i], H[i], keep[i] = img, dhash64(img), True
    if not keep.all():
        X, H, labels, paths = X[keep], H[keep], labels[keep], paths[keep]
    return X, H, labels, paths


def leakage_audit(H_train, H_test, thr=NEAR_DUP_HAMMING):
    n = 0
    for h in H_test:
        if POPCOUNT[np.bitwise_xor(H_train, h)].sum(axis=1).min() <= thr:
            n += 1
    return n

def make_datagen():
    return ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=30, zoom_range=0.3, horizontal_flip=True,
        vertical_flip=True, width_shift_range=0.2, height_shift_range=0.2,
        shear_range=0.2, brightness_range=[0.8, 1.2])


def build_model(num_classes):
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    head = (Dense(1, activation="sigmoid") if num_classes == 2
            else Dense(num_classes, activation="softmax"))
    model = Sequential([
        base, GlobalAveragePooling2D(), BatchNormalization(),
        Dense(256, activation="relu"), Dropout(0.5),
        Dense(128, activation="relu"), Dropout(0.3), head])
    return model, base


def train_model(X_tr, y_tr, X_va, y_va, num_classes):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    loss = ("binary_crossentropy" if num_classes == 2
            else "sparse_categorical_crossentropy")

    classes = np.unique(y_tr)
    w = compute_class_weight("balanced", classes=classes, y=y_tr)
    class_weight = {int(c): float(x) for c, x in zip(classes, w)}
    print(f"class weights: {class_weight}")

    Xtr = X_tr.astype("float32")
    Xva = preprocess_input(X_va.astype("float32"))
    model, base = build_model(num_classes)
    datagen = make_datagen()

    model.compile(optimizer=Adam(learning_rate=1e-3), loss=loss, metrics=["accuracy"])
    print("Phase 1 - frozen base")
    h1 = model.fit(datagen.flow(Xtr, y_tr, batch_size=BATCH_SIZE, seed=SEED),
                   epochs=25, validation_data=(Xva, y_va), class_weight=class_weight,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=5,
                                            restore_best_weights=True)], verbose=1)

    base.trainable = True
    for layer in base.layers[:-50]:
        layer.trainable = False
    model.compile(optimizer=Adam(learning_rate=1e-5), loss=loss, metrics=["accuracy"])
    print("Phase 2- fine-tuning last 50 base layers")
    h2 = model.fit(datagen.flow(Xtr, y_tr, batch_size=BATCH_SIZE, seed=SEED),
                   epochs=30, validation_data=(Xva, y_va), class_weight=class_weight,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=7,
                                            restore_best_weights=True)], verbose=1)

    hist = {k: h1.history[k] + h2.history[k] for k in h1.history}
    val_loss, val_acc = model.evaluate(Xva, y_va, verbose=0)
    del Xtr
    return model, hist, len(h1.history["loss"]), float(val_loss), float(val_acc)

def evaluate(model, X_te, y_te, num_classes):
    Xte = preprocess_input(X_te.astype("float32"))
    prob = model.predict(Xte, batch_size=32, verbose=0)
    if num_classes == 2:
        score = prob.ravel()
        pred = (score > 0.5).astype(int)
    else:
        pred = prob.argmax(axis=1)

    labels = list(range(num_classes))
    p, r, f, s = precision_recall_fscore_support(y_te, pred, labels=labels,
                                                 zero_division=0)
    try:
        if num_classes == 2:
            auc = roc_auc_score(y_te, score)
            ap = average_precision_score(y_te, score)
        else:
            auc = roc_auc_score(y_te, prob, multi_class="ovr", average="macro")
            ap = float("nan")
    except ValueError:
        auc = ap = float("nan")

    return dict(
        accuracy=float(np.mean(pred == y_te)),
        macro_precision=float(p.mean()), macro_recall=float(r.mean()),
        macro_f1=float(f.mean()),
        per_class_precision=p.tolist(), per_class_recall=r.tolist(),
        per_class_f1=f.tolist(), support=s.tolist(),
        roc_auc=float(auc), pr_auc=float(ap),
        confusion_matrix=confusion_matrix(y_te, pred, labels=labels).tolist(),
        y_true=y_te, y_pred=pred)

def plot_history(hist, n_phase1, out_png, title):
    ep = np.arange(1, len(hist["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, key, name in zip(ax, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        a.plot(ep, hist[key], label="train")
        a.plot(ep, hist["val_" + key], label="validation")
        a.axvline(n_phase1 + 0.5, ls="--", c="gray", label="fine-tuning starts")
        a.set_xlabel("Epoch"); a.set_ylabel(name); a.legend(); a.grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def strip_arrays(res):
    return {k: v for k, v in res.items() if k not in ("y_true", "y_pred")}

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


def save_split(out_dir, paths, y, parts, suffix=""):
    with open(os.path.join(out_dir, f"split{suffix}.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subset", "path", "label"])
        for subset, idx in parts.items():
            for i in idx:
                w.writerow([subset, paths[i], int(y[i])])


def print_report(y_true, y_pred, class_names, cm_title):
    print("Classification report")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    print(cm_title)
    print(confusion_matrix(y_true, y_pred))

def run_holdout(X, H, y, class_names, name, out_dir, paths):
    K = len(class_names)
    idx = np.arange(len(y))
    tv, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
    tr, va = train_test_split(tv, test_size=0.10, stratify=y[tv], random_state=SEED)
    print(f"Train: {len(tr)}  Val: {len(va)}  Test: {len(te)}  (72:8:20)")
    save_split(out_dir, paths, y, {"train": tr, "val": va, "test": te})

    model, hist, n1, vloss, vacc = train_model(X[tr], y[tr], X[va], y[va], K)
    res = evaluate(model, X[te], y[te], K)
    res["leaked_test_images"] = leakage_audit(H[tv], H[te])
    res["val_loss"], res["val_accuracy"] = vloss, vacc

    print(f"Stratified hold-out test accuracy: {res['accuracy']*100:.2f}%")
    print(f"Test images with a near-duplicate in train/val: "
          f"{res['leaked_test_images']} / {len(te)}")
    print_report(res["y_true"], res["y_pred"], class_names, "Confusion matrix:")

    plot_history(hist, n1, os.path.join(out_dir, "learning_curves.png"),
                 f"{name} - stratified hold-out")
    save_json(strip_arrays(res), os.path.join(out_dir, "metrics.json"))
    os.makedirs("models", exist_ok=True)
    model.save(os.path.join("models", f"{name}_holdout.keras"))
    print(f"Saved: models/{name}_holdout.keras")


def run_kfold(X, H, y, class_names, name, out_dir, paths):
    K = len(class_names)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds, all_true, all_pred = [], [], []
    best_key, best_fold = (-1.0, -np.inf), -1
    os.makedirs("models", exist_ok=True)
    best_path = os.path.join("models", f"{name}_kfold_best.keras")

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        print(f"{'=' * 44}  Fold {fold} / 5{'=' * 44}")
        tr_in, va_in = train_test_split(tr, test_size=0.10, stratify=y[tr],
                                        random_state=SEED)
        save_split(out_dir, paths, y, {"train": tr_in, "val": va_in, "test": te},
                   suffix=f"_fold{fold}")
        model, hist, n1, vloss, vacc = train_model(X[tr_in], y[tr_in],
                                                   X[va_in], y[va_in], K)
        res = evaluate(model, X[te], y[te], K)
        res["leaked_test_images"] = leakage_audit(H[tr], H[te])
        res["val_loss"], res["val_accuracy"], res["fold"] = vloss, vacc, fold
        print(f"Fold {fold} test acc: {res['accuracy']*100:.2f}%  "
              f"(val acc {vacc*100:.2f}%)  near-dup leak: "
              f"{res['leaked_test_images']}/{len(te)}")

        all_true.extend(res["y_true"]); all_pred.extend(res["y_pred"])
        plot_history(hist, n1, os.path.join(out_dir, f"learning_curves_fold{fold}.png"),
                     f"{name} - fold {fold}")

 # best fold chosen on validation data only (never on its test fold)
        key = (vacc, -vloss)
        if key > best_key:
            best_key, best_fold = key, fold
            model.save(best_path)
            print(f"  new best model saved (fold {fold})")
        folds.append(strip_arrays(res))

    acc = np.array([f["accuracy"] for f in folds])
    mf1 = np.array([f["macro_f1"] for f in folds])
    mrc = np.array([f["macro_recall"] for f in folds])
    print(f"{'=' * 44} FINAL 5-FOLD RESULTS{'=' * 44}")
    print(f"Accuracy : {acc.mean()*100:.2f}% (+/- {acc.std()*100:.2f}%)")
    print(f"Macro-F1 : {mf1.mean():.4f} (+/- {mf1.std():.4f})")
    print(f"Macro-Rec: {mrc.mean():.4f} (+/- {mrc.std():.4f})")
    print(f"Best model: fold {best_fold}  ->  {best_path}")
    print_report(all_true, all_pred, class_names,
                 "Aggregated confusion matrix (all folds):")

    summary = dict(accuracy_mean=acc.mean(), accuracy_std=acc.std(),
                   macro_f1_mean=mf1.mean(), macro_f1_std=mf1.std(),
                   macro_recall_mean=mrc.mean(), macro_recall_std=mrc.std(),
                   best_fold=best_fold, folds=folds,
                   aggregated_confusion_matrix=confusion_matrix(
                       all_true, all_pred, labels=list(range(K))).tolist())
    save_json(summary, os.path.join(out_dir, "metrics.json"))
    with open(os.path.join(out_dir, "folds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "accuracy", "macro_precision", "macro_recall",
                    "macro_f1", "roc_auc", "val_accuracy", "leaked_test_images"])
        for r in folds:
            w.writerow([r["fold"], f"{r['accuracy']:.4f}",
                        f"{r['macro_precision']:.4f}", f"{r['macro_recall']:.4f}",
                        f"{r['macro_f1']:.4f}", f"{r['roc_auc']:.4f}",
                        f"{r['val_accuracy']:.4f}", r["leaked_test_images"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifests/stage2a.csv")
    ap.add_argument("--mode", choices=["holdout", "kfold"], default="kfold")
    ap.add_argument("--name", default=None,
                    help="default: manifest file name without extension")
    args = ap.parse_args()

    name = args.name or os.path.splitext(os.path.basename(args.manifest))[0]
    out_dir = os.path.join("results", f"{name}_{args.mode}")
    os.makedirs(out_dir, exist_ok=True)

    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)

    paths, labels, class_names = read_manifest(args.manifest)
    print(f"Manifest: {args.manifest}   classes: {class_names}")
    X, H, y, paths = load_all(paths, labels)
    print(f"Total images: {len(y)}")
    for i, c in enumerate(class_names):
        print(f"{c}: {int(np.sum(y == i))}")

    if args.mode == "holdout":
        run_holdout(X, H, y, class_names, name, out_dir, paths)
    else:
        run_kfold(X, H, y, class_names, name, out_dir, paths)
    print(f"Results folder- {out_dir}")


if __name__ == "__main__":
    main()
