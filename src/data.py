"""
src/data.py — data loading, cleaning, splitting, and image caching utilities.

Shared across all milestones. Notebooks import from here rather than
re-implementing data logic (see CLAUDE.md rule #5).

Key invariant (CLAUDE.md rule #1): all train/val/test splitting is done by
`parent_asin` (product ID), never by individual review, to prevent leakage.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import pandas as pd


CATEGORY = "Toys_and_Games"
SEED = 42


# --------------------------------------------------------------------------- #
# Loading & joining
# --------------------------------------------------------------------------- #
def load_and_join(category: str = CATEGORY, max_reviews: int | None = 50000,
                  meta_scan_cap: int | None = None) -> pd.DataFrame:
    """Load reviews + meta for `category` from HuggingFace and join on parent_asin.

    Returns a review-level DataFrame with product metadata columns attached.

    The raw category files are huge (Toys_and_Games: ~7.3 GB reviews, ~2.6 GB
    meta) and the dataset's old loading script is no longer runnable on modern
    `datasets` (`trust_remote_code` is unsupported). So we stream the underlying
    `.jsonl` files directly from the Hub line-by-line via `HfFileSystem` — only
    the bytes we actually read are fetched (HTTP range requests), nothing is
    fully downloaded.

    Parameters
    ----------
    category : str
        Amazon Reviews 2023 category slug (default "Toys_and_Games").
    max_reviews : int | None
        Cap on reviews read from the start of the file. None = read all
        (not recommended on Colab — the file is multi-GB). Default 50,000
        matches the project target in CLAUDE.md.
    meta_scan_cap : int | None
        Optional cap on how many meta rows to scan when matching products.
        None = scan until every needed product is found (or the file ends).
    """
    import json
    from huggingface_hub import HfFileSystem
    from tqdm.auto import tqdm

    fs = HfFileSystem()
    repo = "datasets/McAuley-Lab/Amazon-Reviews-2023"
    review_path = f"{repo}/raw/review_categories/{category}.jsonl"
    meta_path = f"{repo}/raw/meta_categories/meta_{category}.jsonl"

    # --- 1. Stream reviews from the top of the file, capped. ---
    rev_rows = []
    with fs.open(review_path, "rb") as f:
        for i, line in enumerate(tqdm(f, total=max_reviews, desc="reviews")):
            if max_reviews is not None and i >= max_reviews:
                break
            rev_rows.append(json.loads(line))
    reviews_df = pd.DataFrame(rev_rows)
    asins = set(reviews_df["parent_asin"].dropna().unique())
    print(f"loaded {len(reviews_df):,} reviews across {len(asins):,} unique products")

    # --- 2. Stream meta, keeping only the products our reviews reference. ---
    # Early-stops once every needed product is found; otherwise scans the file.
    meta_cols = [
        "parent_asin", "main_category", "categories", "price",
        "average_rating", "rating_number", "features", "description", "images",
    ]
    meta_rows = []
    remaining = set(asins)
    with fs.open(meta_path, "rb") as f:
        pbar = tqdm(f, desc="meta scan")
        for j, line in enumerate(pbar):
            if meta_scan_cap is not None and j >= meta_scan_cap:
                break
            ex = json.loads(line)
            pa = ex.get("parent_asin")
            if pa in remaining:
                meta_rows.append({c: ex.get(c) for c in meta_cols})
                remaining.discard(pa)
                pbar.set_postfix(matched=len(meta_rows), missing=len(remaining))
                if not remaining:
                    break
    meta_df = pd.DataFrame(meta_rows, columns=meta_cols).drop_duplicates(subset="parent_asin")
    print(f"matched meta for {len(meta_df):,}/{len(asins):,} products")

    df = reviews_df.merge(meta_df, on="parent_asin", how="left", suffixes=("", "_meta"))
    return df


def build_product_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a review-level frame into one row per product (parent_asin)."""
    agg = (
        df.groupby("parent_asin")
        .agg(
            n_reviews=("rating", "size"),
            mean_review_rating=("rating", "mean"),
            main_category=("main_category", "first"),
            price=("price", "first"),
            average_rating=("average_rating", "first"),
            rating_number=("rating_number", "first"),
            features=("features", "first"),
            description=("description", "first"),
            images=("images", "first"),
        )
        .reset_index()
    )
    return agg


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _join_text_list(x) -> str:
    """Join a list[str] field (features/description) into a single string."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return " ".join(str(t) for t in x)
    if pd.isna(x):
        return ""
    return str(x)


def clean_tabular(df: pd.DataFrame) -> pd.DataFrame:
    """Impute, encode, and log-transform tabular features for M1.

    Adds columns: log_price, log_rating_number, len_features, len_description,
    main_category_code. Median-imputes price (CLAUDE.md), drops impossible rows.
    """
    out = df.copy()

    # Price: many nulls — median impute, then log1p.
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out.loc[out["price"] <= 0, "price"] = np.nan
    out["price"] = out["price"].fillna(out["price"].median())
    out["log_price"] = np.log1p(out["price"])

    # Review count: log-transform.
    out["rating_number"] = pd.to_numeric(out["rating_number"], errors="coerce").fillna(0)
    out["log_rating_number"] = np.log1p(out["rating_number"])

    # Text-length features from list fields.
    out["features_text"] = out["features"].apply(_join_text_list)
    out["description_text"] = out["description"].apply(_join_text_list)
    out["len_features"] = out["features_text"].str.len()
    out["len_description"] = out["description_text"].str.len()

    # Category: label-encode (one-hot can be done downstream if preferred).
    out["main_category"] = out["main_category"].fillna("unknown").astype(str)
    out["main_category_code"] = out["main_category"].astype("category").cat.codes

    return out


# --------------------------------------------------------------------------- #
# Splitting (BY PRODUCT — never by review)
# --------------------------------------------------------------------------- #
def split_by_product(
    df: pd.DataFrame, seed: int = SEED, ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into (train, val, test) by unique `parent_asin`.

    All reviews of a product land in the same split — this is the single most
    important guard against leakage in this project (CLAUDE.md rule #1).
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1.0"
    assert "parent_asin" in df.columns, "df must contain parent_asin"

    rng = np.random.RandomState(seed)
    products = df["parent_asin"].dropna().unique()
    rng.shuffle(products)

    n = len(products)
    n_train = int(ratios[0] * n)
    n_val = int(ratios[1] * n)

    train_ids = set(products[:n_train])
    val_ids = set(products[n_train:n_train + n_val])
    test_ids = set(products[n_train + n_val:])

    train_df = df[df["parent_asin"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["parent_asin"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["parent_asin"].isin(test_ids)].reset_index(drop=True)

    # Leakage assertion: the three ID sets must be disjoint.
    assert not (train_ids & val_ids), "train/val product overlap"
    assert not (train_ids & test_ids), "train/test product overlap"
    assert not (val_ids & test_ids), "val/test product overlap"

    return train_df, val_df, test_df


def save_splits(train_df, val_df, test_df, splits_dir: str) -> None:
    """Persist frozen splits to CSV under splits_dir."""
    os.makedirs(splits_dir, exist_ok=True)
    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(splits_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False)


# --------------------------------------------------------------------------- #
# Image caching & loading
# --------------------------------------------------------------------------- #
def _first_large_url(images) -> str | None:
    """Extract a 'large' image URL from a meta `images` value.

    The Amazon Reviews 2023 meta schema stores `images` as a LIST of per-image
    dicts: [{"thumb":..., "large":..., "variant":"MAIN", "hi_res":...}, ...].
    We prefer the MAIN variant, else the first entry that has a large URL.
    A dict-of-lists fallback ({"large": [...]}) is also handled.
    """
    if images is None:
        return None
    # List of image-dicts (the real schema).
    if isinstance(images, (list, tuple)):
        if len(images) == 0:
            return None
        for img in images:
            if isinstance(img, dict) and img.get("variant") == "MAIN" and img.get("large"):
                return img["large"]
        for img in images:
            if isinstance(img, dict) and img.get("large"):
                return img["large"]
        return None
    # Dict-of-lists fallback.
    if isinstance(images, dict):
        large = images.get("large")
        if large:
            return large[0] if isinstance(large, (list, tuple)) else large
    return None


def cache_images(meta_df: pd.DataFrame, out_dir: str, max_n: int = 7000) -> None:
    """Download up to max_n product images to out_dir/{parent_asin}.jpg.

    Only ~3% of Toys_and_Games products carry images, so we SCAN all products
    and cap on the number SUCCESSFULLY cached (not on rows scanned). Accepts a
    pre-computed `image_url` column if present, else derives it from `images`.
    Skips already-cached products. Live fetching happens ONLY here (CLAUDE.md
    rule #3) — never during training.
    """
    from tqdm.auto import tqdm
    try:
        from .utils import download_image  # local package layout (src.data)
    except ImportError:
        from utils import download_image    # flat-module layout (Kaggle dataset)

    os.makedirs(out_dir, exist_ok=True)
    rows = meta_df.drop_duplicates(subset="parent_asin")
    has_url_col = "image_url" in rows.columns

    n_ok = 0
    pbar = tqdm(rows.iterrows(), total=len(rows), desc="caching images")
    for _, row in pbar:
        if n_ok >= max_n:
            break
        asin = row["parent_asin"]
        path = os.path.join(out_dir, f"{asin}.jpg")
        if os.path.exists(path):
            n_ok += 1
            continue
        url = row["image_url"] if has_url_col else _first_large_url(row.get("images"))
        if isinstance(url, str) and url and download_image(url, path):
            n_ok += 1
            pbar.set_postfix(cached=n_ok)
    print(f"cached {n_ok} images to {out_dir}")


def load_image_dataset(split_csv: str, image_dir: str, label_col: str = "label",
                       img_size=(224, 224), batch_size: int = 32, shuffle: bool = False):
    """Build a tf.data.Dataset of (image, label) from a split CSV + cached images.

    Only products with a cached image at image_dir/{parent_asin}.jpg are kept.
    Reads from disk only — no network access (CLAUDE.md rule #3).
    """
    import tensorflow as tf

    df = pd.read_csv(split_csv).drop_duplicates(subset="parent_asin")
    paths, labels = [], []
    for _, row in df.iterrows():
        p = os.path.join(image_dir, f"{row['parent_asin']}.jpg")
        if os.path.exists(p):
            paths.append(p)
            labels.append(row[label_col])

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 2048), seed=SEED)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
