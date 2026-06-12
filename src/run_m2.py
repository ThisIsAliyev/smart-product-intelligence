"""
M2 — Computer Vision (CNN + transfer learning).

Predicts a rating band from product images. Majority-class baseline first
(CLAUDE.md rule #2), then a small CNN from scratch, then a MobileNetV2 transfer
model (pretrained weights, frozen backbone — CLAUDE.md rule #4). Reads cached
images + product labels from the M0 kernel output; if images aren't mounted it
caches a small set itself. macro-F1 is the headline metric (CLAUDE.md).
"""
import glob
import os
import sys

def _bootstrap_src():
    """Add the dir holding our modules to sys.path (local package OR Kaggle dataset)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (here, os.getcwd()):
        if os.path.exists(os.path.join(p, "src", "data.py")) and p not in sys.path:
            sys.path.insert(0, p)
    for h in glob.glob("/kaggle/input/**/data.py", recursive=True):
        d = os.path.dirname(h)
        if d not in sys.path:
            sys.path.insert(0, d)

_bootstrap_src()
try:
    from src import data, models, utils
except ImportError:
    import data, models, utils

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
PLOTS_DIR = os.path.join(OUT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
IMG_SIZE = 160  # smaller than 224 to keep the small image set fast

# Dump any uncaught traceback to a downloadable artifact (Kaggle logs are flaky).
import traceback
def _excepthook(et, e, tb):
    with open(os.path.join(OUT, "m2_trace.txt"), "w") as f:
        traceback.print_exception(et, e, tb, file=f)
    traceback.print_exception(et, e, tb)
sys.excepthook = _excepthook

print("[M2] GPU:", tf.config.list_physical_devices("GPU"))


def find_file(name, extra=()):
    cands = list(extra) + ["/kaggle/input/spi-m0", os.path.join(OUT, "splits"), OUT, "data/splits"]
    for c in cands:
        p = os.path.join(c, name)
        if os.path.exists(p):
            return p
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def find_image_dir():
    for c in ["/kaggle/input/spi-m0/images", os.path.join(OUT, "images"), "data/images"]:
        if os.path.isdir(c) and any(f.endswith(".jpg") for f in os.listdir(c)):
            return c
    # search anywhere under /kaggle/input for a dir of cached jpgs
    for j in glob.glob("/kaggle/input/**/images/*.jpg", recursive=True):
        return os.path.dirname(j)
    return None


# --- products table (labels) ---
prod_csv = find_file("products.csv")
if prod_csv:
    print(f"[M2] products from {prod_csv}")
    products = pd.read_csv(prod_csv)
else:
    print("[M2] products.csv not found — regenerating from src.data")
    df = data.load_and_join(category="Toys_and_Games", max_reviews=50000)
    products = data.clean_tabular(data.build_product_table(df))
    tr, va, te = data.split_by_product(products, seed=42)
    sp = {a: n for n, part in (("train", tr), ("val", va), ("test", te)) for a in part["parent_asin"]}
    products["split"] = products["parent_asin"].map(sp)

# --- images: use mounted M0 cache if present, else download from image_url ---
image_dir = find_image_dir()
if image_dir is None:
    import requests
    from io import BytesIO
    from PIL import Image
    image_dir = os.path.join(OUT, "images")
    os.makedirs(image_dir, exist_ok=True)
    cap = 600 if ON_KAGGLE else 40
    cand = products.dropna(subset=["image_url"]) if "image_url" in products.columns else products.iloc[0:0]
    print(f"[M2] downloading up to {cap} images from {len(cand):,} image_url rows")
    got = 0
    for _, row in cand.iterrows():
        if got >= cap:
            break
        p = os.path.join(image_dir, f"{row['parent_asin']}.jpg")
        if os.path.exists(p):
            got += 1
            continue
        try:
            r = requests.get(row["image_url"], timeout=10)
            r.raise_for_status()
            Image.open(BytesIO(r.content)).convert("RGB").save(p, "JPEG", quality=90)
            got += 1
        except Exception:
            pass
    print(f"[M2] downloaded {got} images")
print(f"[M2] image_dir={image_dir}")

# --- build rating-band label from average_rating (balanced quantile bins) ---
products = products.dropna(subset=["average_rating", "split"]).copy()
products["label"] = pd.qcut(products["average_rating"], q=3, duplicates="drop").cat.codes
NUM_CLASSES = int(products["label"].nunique())
print(f"[M2] rating-band classes: {NUM_CLASSES}  dist={products['label'].value_counts().to_dict()}")

# --- attach available image paths ---
def rows_with_images(split):
    sub = products[products["split"] == split]
    paths, labels = [], []
    for _, r in sub.iterrows():
        p = os.path.join(image_dir, f"{r['parent_asin']}.jpg")
        if os.path.exists(p):
            paths.append(p); labels.append(int(r["label"]))
    return paths, labels


def make_ds(split, shuffle=False):
    paths, labels = rows_with_images(split)
    if not paths:
        return None, 0

    def _load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(min(len(paths), 1024), seed=42)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
    return ds, len(paths)


train_ds, n_tr = make_ds("train", shuffle=True)
val_ds, n_va = make_ds("val")
test_ds, n_te = make_ds("test")
print(f"[M2] images: train={n_tr} val={n_va} test={n_te}")
assert train_ds is not None and test_ds is not None, "not enough images to train M2"

y_test = np.concatenate([y.numpy() for _, y in test_ds])
y_train = np.concatenate([y.numpy() for _, y in train_ds])

# --- Baseline: majority class (CLAUDE.md rule #2) ---
majority = int(np.bincount(y_train).argmax())
base_pred = np.full_like(y_test, majority)
base_f1 = utils.macro_f1(y_test, base_pred)
print(f"[M2] Baseline (majority={majority})  macro-F1={base_f1:.4f}  acc={accuracy_score(y_test, base_pred):.4f}")

# --- Model A: small CNN from scratch ---
cnn = models.build_cnn(num_classes=NUM_CLASSES, img_size=IMG_SIZE)
cnn.fit(train_ds, validation_data=val_ds, epochs=8, verbose=2)
cnn_pred = cnn.predict(test_ds, verbose=0).argmax(1)
cnn_f1 = utils.macro_f1(y_test, cnn_pred)
print(f"[M2] CNN(scratch)  macro-F1={cnn_f1:.4f}  acc={accuracy_score(y_test, cnn_pred):.4f}")

# --- Model B: MobileNetV2 transfer (frozen backbone) ---
tl = models.build_transfer_model(num_classes=NUM_CLASSES, backbone="MobileNetV2",
                                 img_size=IMG_SIZE, fine_tune=False)
tl.fit(train_ds, validation_data=val_ds, epochs=8, verbose=2)
tl_pred = tl.predict(test_ds, verbose=0).argmax(1)
tl_f1 = utils.macro_f1(y_test, tl_pred)
print(f"[M2] MobileNetV2(transfer)  macro-F1={tl_f1:.4f}  acc={accuracy_score(y_test, tl_pred):.4f}")

# --- Confusion matrix for the best model ---
try:
    best_pred = tl_pred if tl_f1 >= cnn_f1 else cnn_pred
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, best_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues"); fig.colorbar(im, ax=ax)
    ax.set_title("M2 confusion (best model)"); ax.set_xlabel("pred"); ax.set_ylabel("true")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS_DIR, "m2_confusion.png"), dpi=110); plt.close(fig)
except Exception as e:
    print("[M2] confusion plot skipped:", e)

summary = (
    "✅ M2 complete\n"
    f"  Baseline macro-F1:   {base_f1:.4f}\n"
    f"  CNN macro-F1:        {cnn_f1:.4f}\n"
    f"  Transfer macro-F1:   {tl_f1:.4f}\n"
    f"  Images used: train={n_tr} val={n_va} test={n_te}\n"
)
print("\n" + summary)
with open(os.path.join(OUT, "m2_metrics.txt"), "w", encoding="utf-8") as fh:
    fh.write(summary)
