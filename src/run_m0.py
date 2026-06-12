"""
M0 — Data Preparation & EDA.

Loads + joins reviews/meta, builds a product table, plots EDA, splits BY
parent_asin (70/15/15), caches a sample of images, and saves all artifacts.

Runs on Kaggle (artifacts -> /kaggle/working) or locally (-> ./data).
Outputs consumed by later milestones:
    products.csv         product-level cleaned table (with `split` column)  -> M1, M2
    train/val/test.csv   product-level splits                               -> M1
    reviews.csv          review-level text + rating + split                 -> M3
    images/              cached product images                              -> M2
    plots/               EDA figures
"""
import glob
import os
import sys

# --- bootstrap: make src modules importable (local package OR Kaggle dataset) ---
def _bootstrap_src():
    """Add the dir holding our modules to sys.path, for either layout."""
    # Local: <project_root>/src/data.py
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (here, os.getcwd()):
        if os.path.exists(os.path.join(p, "src", "data.py")) and p not in sys.path:
            sys.path.insert(0, p)
    # Kaggle: dataset mounts at an unknown depth under /kaggle/input — find data.py.
    hits = glob.glob("/kaggle/input/**/data.py", recursive=True)
    print("[boot] data.py candidates:", hits)
    for h in hits:
        d = os.path.dirname(h)
        if d not in sys.path:
            sys.path.insert(0, d)

if os.path.isdir("/kaggle/input"):
    print("[boot] /kaggle/input contents:", os.listdir("/kaggle/input"))
_bootstrap_src()
try:
    from src import data            # local: src/ is a package
except ImportError:
    import data                     # Kaggle: flat modules from the spi-src dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- paths ---
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
SPLITS_DIR = OUT if ON_KAGGLE else os.path.join(OUT, "splits")
PLOTS_DIR = os.path.join(OUT, "plots")
IMAGE_DIR = os.path.join(OUT, "images")
for d in (SPLITS_DIR, PLOTS_DIR, IMAGE_DIR):
    os.makedirs(d, exist_ok=True)

# --- config (CLAUDE.md rule #8: full-ish dataset on Kaggle) ---
MAX_REVIEWS = 50000
MAX_PRODUCTS = 15000
MAX_IMAGES = 400 if ON_KAGGLE else 40

print(f"[M0] ON_KAGGLE={ON_KAGGLE}  out={OUT}")
print(f"[M0] MAX_REVIEWS={MAX_REVIEWS} MAX_PRODUCTS={MAX_PRODUCTS} MAX_IMAGES={MAX_IMAGES}")

# --- 1. Load + join reviews/meta on parent_asin ---
df = data.load_and_join(category="Toys_and_Games", max_reviews=MAX_REVIEWS)

# Cap unique products to MAX_PRODUCTS (deterministic).
prod_ids = df["parent_asin"].dropna().unique()
if len(prod_ids) > MAX_PRODUCTS:
    rng = np.random.RandomState(42)
    keep = set(rng.choice(prod_ids, MAX_PRODUCTS, replace=False))
    df = df[df["parent_asin"].isin(keep)].reset_index(drop=True)
print(f"[M0] reviews={len(df):,}  unique products={df['parent_asin'].nunique():,}")

# --- 2. Product-level table + tabular cleaning ---
products = data.build_product_table(df)
products = data.clean_tabular(products)

# Extract a plain-string image URL per product (survives CSV round-trips, unlike
# the raw list-of-dicts `images` field). Inlined here so it does not depend on
# which version of the bundled data.py the kernel happens to mount.
def _img_url(images):
    if isinstance(images, (list, tuple)) and len(images):
        for im in images:
            if isinstance(im, dict) and im.get("variant") == "MAIN" and im.get("large"):
                return im["large"]
        for im in images:
            if isinstance(im, dict) and im.get("large"):
                return im["large"]
    if isinstance(images, dict) and images.get("large"):
        lg = images["large"]
        return lg[0] if isinstance(lg, (list, tuple)) else lg
    return None

# Reviews ALSO carry an `images` field (reviewer photos, usually empty); the
# merge renamed the product/meta images to `images_meta`. Use that when present.
img_col = "images_meta" if "images_meta" in df.columns else "images"
n_img = df[img_col].apply(lambda x: isinstance(x, (list, tuple)) and len(x) > 0).sum()
print(f"[M0] product-image column={img_col}; rows with a non-empty list: {n_img:,} of {len(df):,}")
df["image_url"] = df[img_col].apply(_img_url)
url_map = df.dropna(subset=["image_url"]).groupby("parent_asin")["image_url"].first()
products["image_url"] = products["parent_asin"].map(url_map)
print(f"[M0] products with an image URL: {products['image_url'].notna().sum():,} of {len(products):,}")

# --- 3. Missing-data report ---
print("\n[M0] Missing-data report (top 12 columns by null fraction):")
miss = df.isna().mean().sort_values(ascending=False)
print(miss[miss > 0].head(12).to_string())

# --- 4. EDA plots ---
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
df["rating"].dropna().plot(kind="hist", bins=5, ax=ax[0, 0], title="Review rating distribution")
np.log1p(products["price"].clip(lower=0)).plot(kind="hist", bins=40, ax=ax[0, 1], title="log(1+price)")
df["text"].dropna().astype(str).str.len().clip(upper=2000).plot(
    kind="hist", bins=40, ax=ax[1, 0], title="Review length (chars, capped 2000)")
has_img = products["images"].notna().sum()
ax[1, 1].bar(["has image", "no image"], [has_img, len(products) - has_img])
ax[1, 1].set_title("Product image availability")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "eda_overview.png"), dpi=110)
plt.close(fig)
print(f"[M0] saved EDA plot -> {os.path.join(PLOTS_DIR, 'eda_overview.png')}")

# Drop bulky raw list columns (they serialize to useless strings in CSV); the
# `*_text` versions and `image_url` carry everything downstream needs.
products = products.drop(columns=[c for c in ["images", "features", "description"]
                                  if c in products.columns])

# --- 5. Split BY parent_asin (70/15/15) — CLAUDE.md rule #1 ---
train_df, val_df, test_df = data.split_by_product(products, seed=42)

split_of = {}
for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
    for a in part["parent_asin"]:
        split_of[a] = name
products["split"] = products["parent_asin"].map(split_of)

# Persist product-level splits + full product table.
train_df.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(SPLITS_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)
products.to_csv(os.path.join(SPLITS_DIR, "products.csv"), index=False)

# --- 6. Review-level table for M3 (text + rating + split), no leakage ---
reviews_out = df[["parent_asin", "rating", "title", "text"]].copy()
reviews_out["split"] = reviews_out["parent_asin"].map(split_of)
reviews_out = reviews_out.dropna(subset=["split", "text"])
reviews_out.to_csv(os.path.join(SPLITS_DIR, "reviews.csv"), index=False)

# --- 7. Cache a sample of product images from image_url (inlined; only fetch point) ---
import requests
from io import BytesIO
from PIL import Image

cand = products.dropna(subset=["image_url"])
print(f"[M0] attempting to cache up to {MAX_IMAGES} of {len(cand):,} image-bearing products")
n_cached = 0
for _, row in cand.iterrows():
    if n_cached >= MAX_IMAGES:
        break
    path = os.path.join(IMAGE_DIR, f"{row['parent_asin']}.jpg")
    if os.path.exists(path):
        n_cached += 1
        continue
    try:
        r = requests.get(row["image_url"], timeout=10)
        r.raise_for_status()
        Image.open(BytesIO(r.content)).convert("RGB").save(path, "JPEG", quality=90)
        n_cached += 1
    except Exception:
        pass
print(f"[M0] cached {n_cached} images to {IMAGE_DIR}")

# --- 8. Summary ---
print("\n✅ M0 complete")
print(f"  Products: {len(products):,}")
print(f"  Reviews:  {len(reviews_out):,}")
print(f"  Splits:   train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
print(f"  Images cached: {n_cached}")
print(f"  Artifacts in: {SPLITS_DIR}")
