"""
src/utils.py — metrics, plotting, image, and search helpers.

Small, dependency-light utilities shared across milestones (CLAUDE.md rule #5).
"""

from __future__ import annotations

import os
from typing import List

import numpy as np


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_learning_curves(history) -> None:
    """Plot loss + primary metric over epochs from a Keras History object."""
    import matplotlib.pyplot as plt

    hist = history.history if hasattr(history, "history") else history
    metrics = [k for k in hist if not k.startswith("val_")]

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        ax.plot(hist[m], label=f"train {m}")
        if f"val_{m}" in hist:
            ax.plot(hist[f"val_{m}"], label=f"val {m}")
        ax.set_title(m)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, labels: List[str] | None = None) -> None:
    """Plot a normalized confusion matrix."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax)

    ticks = range(len(cm))
    tick_labels = labels if labels is not None else list(ticks)
    ax.set_xticks(ticks, tick_labels, rotation=45, ha="right")
    ax.set_yticks(ticks, tick_labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")

    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_title("Confusion matrix (row-normalized)")
    fig.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def macro_f1(y_true, y_pred) -> float:
    """Macro-averaged F1 — the project's primary classification metric.

    Reported instead of raw accuracy because the rating distribution is heavily
    skewed to 5★ (CLAUDE.md metrics reference).
    """
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro"))


def mrr_at_k(ranked_relevance: List[List[int]], k: int = 5) -> float:
    """Mean Reciprocal Rank @ k for semantic-search evaluation.

    ranked_relevance: per-query list of 0/1 flags ordered by predicted rank.
    """
    rr = []
    for rel in ranked_relevance:
        score = 0.0
        for rank, is_rel in enumerate(rel[:k], start=1):
            if is_rel:
                score = 1.0 / rank
                break
        rr.append(score)
    return float(np.mean(rr)) if rr else 0.0


# --------------------------------------------------------------------------- #
# Semantic search
# --------------------------------------------------------------------------- #
def cosine_sim_topk(query_emb, corpus_emb, k: int = 5) -> List[int]:
    """Return indices of the top-k corpus rows most cosine-similar to query_emb."""
    query = np.asarray(query_emb, dtype=np.float32).reshape(-1)
    corpus = np.asarray(corpus_emb, dtype=np.float32)

    query = query / (np.linalg.norm(query) + 1e-8)
    corpus = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-8)

    sims = corpus @ query
    topk = np.argsort(-sims)[:k]
    return topk.tolist()


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def download_image(url: str, path: str, timeout: int = 10) -> bool:
    """Download a single image URL to `path`. Returns True on success.

    Used only for offline pre-caching (CLAUDE.md rule #3) — never call during
    training.
    """
    import requests
    from PIL import Image
    from io import BytesIO

    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        img.save(path, "JPEG", quality=90)
        return True
    except Exception:
        return False
