"""
M5 — LLMs & RAG.

Feature 1: a review summarizer (flan-t5) that turns a product's reviews into a
           concise pros/cons summary.
Feature 2: a grounded RAG Q&A assistant — retrieve the most relevant review
           chunks for a question via MiniLM embeddings, then answer from them.

Runs entirely on CPU: the models are small (flan-t5-base ~250M, MiniLM ~22M) and
the Kaggle GPU's torch build can't run these CUDA kernels reliably (see M3).
"""
import glob
import os
import sys

def _bootstrap_src():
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
    from src import utils
except ImportError:
    import utils

import numpy as np
import pandas as pd

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
os.makedirs(OUT, exist_ok=True)

import traceback
def _excepthook(et, e, tb):
    with open(os.path.join(OUT, "m5_trace.txt"), "w") as f:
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


# --- load reviews (grouped per product) ---
rev_csv = find_file("reviews.csv")
reviews = pd.read_csv(rev_csv)
reviews = reviews.dropna(subset=["text"]).copy()
reviews["text"] = reviews["text"].astype(str)
# pick 2 products that have a decent number of reviews for a meaningful demo
counts = reviews.groupby("parent_asin").size().sort_values(ascending=False)
demo_products = counts.index[:2].tolist()
print(f"[M5] demo products: {demo_products} (review counts {counts.iloc[:2].tolist()})")

# --- models (CPU) ---
# Load flan-t5 directly (this transformers build dropped the
# "text2text-generation" pipeline task) and call .generate().
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer

gen_tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
gen_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
gen_model.eval()
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def generate(prompt, max_new_tokens=160):
    inputs = gen_tok(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = gen_model.generate(**inputs, max_new_tokens=max_new_tokens)
    return gen_tok.decode(out[0], skip_special_tokens=True)


def summarize_reviews(texts):
    joined = " ".join(texts)[:4000]
    prompt = ("Summarize these product reviews into short bullet lists of PROS and CONS.\n\n"
              f"Reviews:\n{joined}")
    return generate(prompt, max_new_tokens=180)


def rag_answer(question, chunks, k=4):
    chunk_emb = embedder.encode(chunks)
    q_emb = embedder.encode([question])[0]
    idx = utils.cosine_sim_topk(q_emb, chunk_emb, k=min(k, len(chunks)))
    context = "\n".join(chunks[i] for i in idx)[:3500]
    prompt = (f"Answer the question using ONLY the context. If unknown, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
    return generate(prompt, max_new_tokens=120)


lines = ["✅ M5 complete\n"]
for pa in demo_products:
    texts = reviews[reviews["parent_asin"] == pa]["text"].tolist()[:30]
    print("\n" + "=" * 70)
    print(f"[M5] PRODUCT {pa}  ({len(texts)} reviews used)")
    summ = summarize_reviews(texts)
    print("--- Pros/Cons summary ---\n" + summ)
    q = "Is this product good for young children and is it durable?"
    ans = rag_answer(q, texts)
    print(f"--- RAG Q: {q}\n--- A: {ans}")
    lines.append(f"Product {pa}: summary+RAG generated ({len(texts)} reviews)\n")

summary = "".join(lines)
print("\n" + summary)
with open(os.path.join(OUT, "m5_metrics.txt"), "w", encoding="utf-8") as fh:
    fh.write(summary)
