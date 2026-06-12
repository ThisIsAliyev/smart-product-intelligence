"""
app/app.py — Milestone 7 unified Gradio demo.

Wires the artifacts produced by M0–M6 into one product-intelligence app:

    M0  product table + reviews              data the whole app runs on
    M1  rating prediction                    LinearRegression (the M1 winner) on tabular features
    M3  semantic product search              product_embeddings.npy + MiniLM query encoding
    M5  review summarizer (pros/cons) + RAG  flan-t5-base, grounded on a product's reviews
    M6  product image generation             small Stable Diffusion (+ a pre-generated example)

Artifacts are read from ./artifacts (override with $SPI_ARTIFACTS):
    products.csv  reviews.csv  product_embeddings.npy  m6_generated.png

Heavy models (MiniLM / flan-t5 / Stable Diffusion) are loaded lazily on first
use and cached, so the app starts in seconds and still works if an optional
dependency is missing (the feature reports a friendly message instead of
crashing). Light features (search, rating) work immediately.

Run:
    pip install gradio sentence-transformers transformers diffusers torch scikit-learn pandas numpy
    python app/app.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

ARTIFACTS = os.environ.get("SPI_ARTIFACTS",
                           os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts"))

# Tabular features used by the M1 rating model.
FEATURES = ["log_price", "log_rating_number", "main_category_code", "len_features", "len_description"]
TARGET = "average_rating"


# --------------------------------------------------------------------------- #
# Artifact loading (once, at startup)
# --------------------------------------------------------------------------- #
class Store:
    """Loads M0/M3 artifacts and trains the light M1 model at startup.

    Heavy models are lazy (see the `_lazy_*` methods).
    """

    def __init__(self, artifacts_dir: str):
        self.dir = artifacts_dir
        self.products = None
        self.reviews = None
        self.embeddings = None     # M3 product embeddings (aligned to products_emb)
        self.products_emb = None   # product rows aligned 1:1 with `embeddings`
        self.rating_model = None   # M1 LinearRegression
        self._embedder = None      # MiniLM (lazy)
        self._gen = None           # (tokenizer, model) for flan-t5 (lazy)
        self._sd = None            # Stable Diffusion pipeline (lazy)

    # ---- startup ----
    def load(self):
        self.products = pd.read_csv(os.path.join(self.dir, "products.csv"))
        self.reviews = pd.read_csv(os.path.join(self.dir, "reviews.csv"))
        self.reviews = self.reviews.dropna(subset=["text"]).copy()
        self.reviews["text"] = self.reviews["text"].astype(str)

        emb_path = os.path.join(self.dir, "product_embeddings.npy")
        if os.path.exists(emb_path):
            self.embeddings = np.load(emb_path)
            # Reconstruct the exact M3 row order: description_text non-empty.
            mask = self.products["description_text"].fillna("").astype(str).str.len() > 0
            self.products_emb = self.products[mask].reset_index(drop=True)
            if len(self.products_emb) != len(self.embeddings):
                print(f"[warn] embedding/product misalignment "
                      f"({len(self.products_emb)} vs {len(self.embeddings)}); search disabled")
                self.embeddings = None

        self._train_rating_model()
        print(f"[store] products={len(self.products)} reviews={len(self.reviews)} "
              f"embeddings={None if self.embeddings is None else self.embeddings.shape}")

    def _train_rating_model(self):
        from sklearn.linear_model import LinearRegression
        d = self.products.dropna(subset=FEATURES + [TARGET])
        if len(d):
            self.rating_model = LinearRegression().fit(d[FEATURES].values, d[TARGET].values)

    # ---- lazy heavy models ----
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        return self._embedder

    def gen(self):
        if self._gen is None:
            import torch  # noqa: F401
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
            model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
            model.eval()
            self._gen = (tok, model)
        return self._gen

    def sd(self):
        if self._sd is None:
            import torch
            from diffusers import StableDiffusionPipeline
            model_id = ("runwayml/stable-diffusion-v1-5"
                        if torch.cuda.is_available() else "OFA-Sys/small-stable-diffusion-v0")
            pipe = StableDiffusionPipeline.from_pretrained(model_id, safety_checker=None)
            pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
            self._sd = pipe
        return self._sd

    # ---- helpers ----
    def generate_text(self, prompt: str, max_new_tokens: int = 160) -> str:
        import torch
        tok, model = self.gen()
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens)
        return tok.decode(out[0], skip_special_tokens=True)

    def product_label(self, asin: str) -> str:
        row = self.products[self.products["parent_asin"] == asin]
        if len(row) == 0:
            return asin
        r = row.iloc[0]
        cat = str(r.get("main_category", ""))
        rat = r.get("average_rating", "")
        return f"{asin} · {cat} · ★{rat}"


STORE = Store(ARTIFACTS)


def _cosine_topk(query_vec, matrix, k=5):
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    M = np.asarray(matrix, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-8)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
    return np.argsort(-(M @ q))[:k].tolist()


# --------------------------------------------------------------------------- #
# Feature functions
# --------------------------------------------------------------------------- #
def search_products(query: str, k: int = 5) -> str:
    """M3 — semantic search over product descriptions."""
    if not query or not query.strip():
        return "_Enter a search query._"
    if STORE.embeddings is None:
        return "_Search unavailable: product_embeddings.npy not loaded._"
    try:
        q = STORE.embedder().encode([query])[0]
    except Exception as e:  # noqa: BLE001
        return f"_Embedder unavailable ({e}). `pip install sentence-transformers`._"
    idx = _cosine_topk(q, STORE.embeddings, k=int(k))
    rows = STORE.products_emb.iloc[idx]
    lines = ["| # | parent_asin | category | ★ avg | price | description |",
             "|---|---|---|---|---|---|"]
    for rank, (_, r) in enumerate(rows.iterrows(), 1):
        desc = str(r.get("description_text", ""))[:110].replace("|", "/").replace("\n", " ")
        lines.append(f"| {rank} | {r.get('parent_asin','')} | {str(r.get('main_category',''))[:24]} "
                     f"| {r.get('average_rating','')} | {r.get('price','')} | {desc}… |")
    return "\n".join(lines)


def predict_rating(asin: str) -> str:
    """M1 — predicted rating from tabular features vs the actual average."""
    if STORE.rating_model is None:
        return "_Rating model unavailable._"
    row = STORE.products[STORE.products["parent_asin"] == asin]
    if len(row) == 0 or row[FEATURES].isna().any(axis=1).iloc[0]:
        return "_No usable features for this product._"
    x = row[FEATURES].values
    pred = float(STORE.rating_model.predict(x)[0])
    actual = row[TARGET].iloc[0]
    return (f"**Predicted rating:** {pred:.2f} ★\n\n"
            f"**Actual average_rating:** {actual:.2f} ★\n\n"
            f"_Model: LinearRegression (M1 baseline, test RMSE ≈ 0.37)._")


def summarize_reviews(asin: str) -> str:
    """M5 — pros/cons summary of a product's reviews (flan-t5)."""
    texts = STORE.reviews[STORE.reviews["parent_asin"] == asin]["text"].tolist()[:30]
    if not texts:
        return "_No reviews for this product._"
    try:
        joined = " ".join(texts)[:4000]
        prompt = ("Summarize these product reviews into short bullet lists of PROS and CONS.\n\n"
                  f"Reviews:\n{joined}")
        return STORE.generate_text(prompt, max_new_tokens=180)
    except Exception as e:  # noqa: BLE001
        return f"_Summarizer unavailable ({e}). `pip install transformers torch`._"


def answer_question(asin: str, question: str) -> str:
    """M5 — grounded RAG answer over a product's reviews."""
    if not question or not question.strip():
        return "_Enter a question._"
    chunks = STORE.reviews[STORE.reviews["parent_asin"] == asin]["text"].tolist()[:40]
    if not chunks:
        return "_No reviews for this product._"
    try:
        q_emb = STORE.embedder().encode([question])[0]
        chunk_emb = STORE.embedder().encode(chunks)
        idx = _cosine_topk(q_emb, chunk_emb, k=min(4, len(chunks)))
        context = "\n".join(chunks[i] for i in idx)[:3500]
        prompt = (f"Answer the question using ONLY the context. If unknown, say you don't know.\n\n"
                  f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
        return STORE.generate_text(prompt, max_new_tokens=120)
    except Exception as e:  # noqa: BLE001
        return f"_RAG unavailable ({e})._"


def generate_image(asin: str):
    """M6 — generate a product image (slow on CPU); falls back to the example."""
    row = STORE.products[STORE.products["parent_asin"] == asin]
    cat = str(row["main_category"].iloc[0]) if len(row) else "toy"
    feats = str(row["features_text"].iloc[0])[:160] if len(row) and "features_text" in row else ""
    prompt = f"product photo of a {cat} toy, {feats}, studio lighting, white background, high detail"
    try:
        img = STORE.sd()(prompt, num_inference_steps=15, guidance_scale=7.5).images[0]
        return img, f"Generated for prompt:\n{prompt}"
    except Exception as e:  # noqa: BLE001
        example = os.path.join(ARTIFACTS, "m6_generated.png")
        if os.path.exists(example):
            from PIL import Image
            return Image.open(example), f"_Live generation unavailable ({e}). Showing the M6 example image._"
        return None, f"_Image generation unavailable ({e})._"


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #
def _sample_asins(n=40):
    """Products that have several reviews (good for summarize/RAG/image demos)."""
    counts = STORE.reviews.groupby("parent_asin").size().sort_values(ascending=False)
    return counts.index[:n].tolist()


def build_demo():
    import gradio as gr

    asins = _sample_asins()
    default = asins[0] if asins else ""

    with gr.Blocks(title="Smart Product Intelligence") as demo:
        gr.Markdown("# 🧸 Smart Product Intelligence\n"
                    "Unified demo over milestones M0–M6 (Amazon Reviews 2023, *Toys & Games*).")

        with gr.Tab("🔎 Semantic Search (M3)"):
            q = gr.Textbox(label="Search query", value="wooden puzzle for toddlers")
            k = gr.Slider(3, 10, value=5, step=1, label="results")
            btn = gr.Button("Search", variant="primary")
            out = gr.Markdown()
            btn.click(search_products, [q, k], out)

        with gr.Tab("⭐ Rating Prediction (M1)"):
            a1 = gr.Dropdown(asins, value=default, label="Product")
            b1 = gr.Button("Predict rating", variant="primary")
            o1 = gr.Markdown()
            b1.click(predict_rating, a1, o1)

        with gr.Tab("📝 Summary & Q&A (M5)"):
            a2 = gr.Dropdown(asins, value=default, label="Product")
            b2 = gr.Button("Summarize reviews → pros/cons")
            o2 = gr.Markdown()
            b2.click(summarize_reviews, a2, o2)
            qq = gr.Textbox(label="Ask about this product",
                            value="Is it good for young children and is it durable?")
            b3 = gr.Button("Answer (RAG)")
            o3 = gr.Markdown()
            b3.click(answer_question, [a2, qq], o3)

        with gr.Tab("🎨 Image Generation (M6)"):
            a4 = gr.Dropdown(asins, value=default, label="Product")
            b4 = gr.Button("Generate image (slow on CPU)")
            img = gr.Image(label="Generated image")
            cap = gr.Markdown()
            b4.click(generate_image, a4, [img, cap])

    return demo


if __name__ == "__main__":
    STORE.load()
    build_demo().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
