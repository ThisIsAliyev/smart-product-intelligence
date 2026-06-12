"""
M3 — Text Vectorization & Embeddings.

Part A — review-text rating classifier:
    Baseline TF-IDF + LogisticRegression (CLAUDE.md rule #2), then a Keras
    Embedding -> GlobalAveragePooling -> Dense classifier.
Part B — semantic product search:
    Embed product descriptions with all-MiniLM-L6-v2, save embeddings, demo
    top-5 cosine search.

Reads review-level + product tables from the M0 kernel output (regenerates
from src.data if not mounted). macro-F1 is the headline metric.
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

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
os.makedirs(OUT, exist_ok=True)

# Dump any uncaught traceback to a downloadable artifact (Kaggle logs are flaky).
import traceback
def _excepthook(et, e, tb):
    with open(os.path.join(OUT, "m3_trace.txt"), "w") as f:
        traceback.print_exception(et, e, tb, file=f)
    traceback.print_exception(et, e, tb)
sys.excepthook = _excepthook


def find_file(name):
    for c in ["/kaggle/input/spi-m0", os.path.join(OUT, "splits"), OUT, "data/splits"]:
        p = os.path.join(c, name)
        if os.path.exists(p):
            return p
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def to_label(r):
    return int(np.clip(round(float(r)) - 1, 0, 4))


# --- load review-level data (text + rating + split) ---
rev_csv = find_file("reviews.csv")
if rev_csv:
    print(f"[M3] reviews from {rev_csv}")
    reviews = pd.read_csv(rev_csv)
else:
    print("[M3] reviews.csv not found — regenerating from src.data")
    df = data.load_and_join(category="Toys_and_Games", max_reviews=50000)
    products = data.clean_tabular(data.build_product_table(df))
    tr, va, te = data.split_by_product(products, seed=42)
    sp = {a: n for n, part in (("train", tr), ("val", va), ("test", te)) for a in part["parent_asin"]}
    reviews = df[["parent_asin", "rating", "title", "text"]].copy()
    reviews["split"] = reviews["parent_asin"].map(sp)

reviews = reviews.dropna(subset=["text", "rating", "split"]).copy()
reviews["text"] = reviews["text"].astype(str)
reviews["label"] = reviews["rating"].apply(to_label)

tr = reviews[reviews["split"] == "train"]
te = reviews[reviews["split"] == "test"]
print(f"[M3] review rows: train={len(tr)} test={len(te)}  class dist(train)={tr['label'].value_counts().sort_index().to_dict()}")

# ============================ Part A ============================
# --- Baseline: TF-IDF + LogisticRegression (CLAUDE.md rule #2) ---
vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
Xtr = vec.fit_transform(tr["text"]); Xte = vec.transform(te["text"])
clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, tr["label"])
base_pred = clf.predict(Xte)
base_f1 = utils.macro_f1(te["label"], base_pred)
print(f"[M3] Baseline TF-IDF+LogReg  macro-F1={base_f1:.4f}  acc={accuracy_score(te['label'], base_pred):.4f}")

# --- Keras embedding classifier ---
VOCAB, MAXLEN = 20000, 200
vectorize = layers.TextVectorization(max_tokens=VOCAB, output_sequence_length=MAXLEN)
vectorize.adapt(tr["text"].values)
Xtr_seq = vectorize(tr["text"].values)
Xte_seq = vectorize(te["text"].values)

emb_model = models.build_text_classifier(vocab_size=VOCAB, num_classes=5, max_len=MAXLEN)
emb_model.fit(Xtr_seq, tr["label"].values, validation_split=0.1,
              epochs=6, batch_size=128, verbose=2)
emb_pred = emb_model.predict(Xte_seq, verbose=0).argmax(1)
emb_f1 = utils.macro_f1(te["label"], emb_pred)
print(f"[M3] Keras embedding clf     macro-F1={emb_f1:.4f}  acc={accuracy_score(te['label'], emb_pred):.4f}")

# ============================ Part B ============================
# --- Semantic search over product descriptions ---
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    os.system("pip install -q sentence-transformers")
    from sentence_transformers import SentenceTransformer

prod_csv = find_file("products.csv")
if prod_csv:
    products = pd.read_csv(prod_csv)
else:
    products = data.clean_tabular(data.build_product_table(
        data.load_and_join(category="Toys_and_Games", max_reviews=50000)))

corpus = products["description_text"].fillna("").astype(str)
mask = corpus.str.len() > 0
products_emb = products[mask].reset_index(drop=True)
corpus = corpus[mask].tolist()

# Force CPU: the Kaggle GPU torch build can't run the MiniLM CUDA kernels
# ("no kernel image available"), and MiniLM embedding is fast enough on CPU.
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
emb = embedder.encode(corpus, batch_size=64, show_progress_bar=False)
np.save(os.path.join(OUT, "product_embeddings.npy"), emb)
print(f"[M3] saved product_embeddings.npy  shape={np.asarray(emb).shape}")

# Demo query.
q = embedder.encode(["wooden puzzle for toddlers"])[0]
idx = utils.cosine_sim_topk(q, emb, k=5)
print("[M3] top-5 for 'wooden puzzle for toddlers':")
show_cols = [c for c in ["parent_asin", "main_category", "average_rating", "price"] if c in products_emb.columns]
print(products_emb.iloc[idx][show_cols].to_string(index=False))

summary = (
    "✅ M3 complete\n"
    f"  Baseline TF-IDF macro-F1: {base_f1:.4f}\n"
    f"  Embedding clf macro-F1:   {emb_f1:.4f}\n"
    f"  Product embeddings:       {np.asarray(emb).shape}\n"
)
print("\n" + summary)
with open(os.path.join(OUT, "m3_metrics.txt"), "w", encoding="utf-8") as fh:
    fh.write(summary)
