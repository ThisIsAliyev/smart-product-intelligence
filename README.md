# Smart Product Intelligence — Amazon Toys & Games

An end-to-end deep-learning capstone that treats a single e-commerce category as a laboratory for the full
modelling toolkit — tabular, computer vision, text, transformers, LLMs with retrieval-augmented generation,
and image diffusion — and integrates the resulting models into one interactive demo.

The guiding question throughout: **across very different tasks, where do deep models earn their keep, and
where does a well-built classical baseline remain the right answer?**

---

## Dataset

- **Source:** [`McAuley-Lab/Amazon-Reviews-2023`](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (Hugging Face)
- **Category:** `Toys_and_Games`
- **Scale used:** ~50,000 streamed reviews → **15,000 products / 21,745 reviews** after product-level aggregation
- The raw category files are large (~7.3 GB reviews, ~2.6 GB metadata), so they are **streamed line-by-line**
  from the Hub rather than downloaded in full.

**Key rule — split by product, never by review.** All reviews of a product land in the same partition; the
splitter asserts the train/validation/test `parent_asin` sets are disjoint, so there is **zero leakage**.

---

## Repository structure

```
smart-product-intelligence/
├── README.md
├── requirements.txt
├── artifacts/                  # demo-ready outputs (tracked)
│   ├── products.csv            #   15,000 product rows (features + image_url)
│   ├── reviews.csv             #   21,745 reviews with split labels
│   ├── product_embeddings.npy  #   (9559, 384) MiniLM product embeddings (M3)
│   └── m6_generated.png        #   example generated product image (M6)
├── data/                       # raw/ images/ splits/ (gitignored working dirs)
├── src/                        # shared library + one runner per milestone
│   ├── data.py                 #   loading, cleaning, splitting, image caching
│   ├── models.py               #   reusable Keras model builders
│   ├── utils.py                #   metrics, plotting, search helpers
│   └── run_m0.py … run_m6.py   #   milestone runner scripts
├── notebooks/                  # explained notebooks with results
│   ├── 00_eda.ipynb            #   M0 — data prep & EDA
│   ├── 01_tabular_mlp.ipynb    #   M1 — tabular MLP
│   ├── 02_vision_cnn_transfer.ipynb   # M2 — CNN + transfer learning
│   ├── 03_text_embeddings.ipynb       # M3 — text classifier + semantic search
│   ├── 04_transformers.ipynb          # M4 — DistilBERT fine-tuning
│   ├── 05_llm_rag_finetune.ipynb      # M5 — LLM summariser + RAG
│   ├── 06_diffusion.ipynb             # M6 — Stable Diffusion
│   └── 07_integration.ipynb           # M7 — launch the demo app
├── app/
│   └── app.py                  # M7 — unified Gradio demo
└── report/
    └── final_report.pdf        # full written report (13 pages)
```

---

## Milestones

| # | Milestone | What it does |
|---|-----------|--------------|
| M0 | Data Preparation & EDA | Stream + join data, build product table, EDA, extract image URLs, leakage-free 70/15/15 split |
| M1 | Tabular MLP | Predict `average_rating` from metadata; linear baseline vs Keras MLP |
| M2 | Computer Vision | Rating-band from product image; majority baseline vs CNN vs MobileNetV2 transfer |
| M3 | Text & Embeddings | TF-IDF vs Keras text classifier; MiniLM embeddings + semantic search |
| M4 | Transformers | Fine-tune DistilBERT for rating classification |
| M5 | LLMs & RAG | flan-t5 review summariser (pros/cons) + grounded RAG question answering |
| M6 | Diffusion | Generate a product image with Stable Diffusion |
| M7 | Integration | Unified Gradio app over all milestones |

---

## Setup

```bash
git clone https://github.com/ThisIsAliyev/smart-product-intelligence.git
cd smart-product-intelligence
pip install -r requirements.txt
```

---

## How to run each milestone

Each milestone exists both as a **notebook** (with explanations and captured results) and as a **runner
script** in `src/`.

**Option A — notebooks (recommended for reading):**
```bash
jupyter lab        # then open notebooks/00_eda.ipynb … 07_integration.ipynb in order
```

**Option B — runner scripts:**
```bash
python src/run_m0.py     # data prep & EDA  → writes splits/products/reviews + cached images
python src/run_m1.py     # tabular MLP
python src/run_m2.py     # vision
python src/run_m3.py     # text + embeddings
python src/run_m4.py     # DistilBERT
python src/run_m5.py     # LLM summariser + RAG
python src/run_m6.py     # diffusion
```
Run **M0 first** — it produces the splits/products/reviews that the other milestones consume.

> The runner scripts are environment-aware: on a Kaggle kernel they read/write `/kaggle/working` and mount
> prior outputs; locally they stream the dataset from Hugging Face and write to `./data`. The heavier vision,
> transformer and diffusion milestones benefit from a GPU.

---

## Launch the demo

```bash
python app/app.py        # serves on http://localhost:7860
```

The Gradio app loads the artifacts in `artifacts/` and exposes four tabs:

- **🔎 Semantic Search (M3)** — natural-language product search over the saved embeddings
- **⭐ Rating Prediction (M1)** — predicted vs actual average rating for a product
- **📝 Summary & Q&A (M5)** — pros/cons review summary and grounded RAG answers
- **🎨 Image Generation (M6)** — generate a product image from its metadata

Search and rating work immediately; the summariser, RAG and image-generation tabs download their small
models on first use. The app starts in seconds because heavy models load lazily and degrade gracefully if an
optional dependency is missing.

---

## Results summary

| Milestone | Task | Metric | Baseline | Deep / final | Winner |
|-----------|------|--------|----------|--------------|--------|
| M0 | Data prep | products / reviews | — | **15,000 / 21,745** | zero leakage |
| M1 | Rating regression | RMSE | **0.3675** (linear) | 0.4299 (MLP) | baseline |
| M2 | Image rating band | macro-F1 | 0.188 (majority) | **0.299** (MobileNetV2) | transfer |
| M3a | Text rating clf | macro-F1 | **0.46** (TF-IDF) | 0.014 (Keras emb.) | baseline |
| M3b | Semantic search | embeddings | — | **(9559, 384)** saved | deployed |
| M4 | DistilBERT clf | macro-F1 / acc | 0.46 (TF-IDF) | 0.4175 / 0.695 | baseline |
| M5 | Summary + RAG | qualitative | — | flan-t5 + RAG | working |
| M6 | Image generation | qualitative | — | Stable Diffusion | working |
| M7 | Gradio demo | service | — | 4 tabs, HTTP 200 | verified |

**Headline findings.** Strong classical baselines won three of four supervised head-to-heads (M1, M3a, M4);
transfer learning won the fourth (M2) in the small-data regime. Deep learning's unambiguous wins are the
representation-and-generation tasks with no simple baseline: semantic embeddings (M3b), RAG (M5) and
diffusion (M6). The Keras text classifier (M3a) collapsed under the 5★ class imbalance — a vivid argument for
always scoring a baseline first. See `report/final_report.pdf` for full per-milestone error analysis.

---

## Tech stack

- **Language:** Python 3
- **Deep learning:** TensorFlow / Keras, PyTorch
- **NLP / LLM:** Hugging Face `transformers`, `sentence-transformers` (MiniLM), flan-t5
- **Generative:** `diffusers` (Stable Diffusion)
- **Classical ML:** scikit-learn
- **Data:** pandas, numpy, Hugging Face `datasets` / `huggingface_hub` (streaming)
- **Viz / app:** matplotlib, seaborn, Gradio
- **Compute:** Kaggle kernels (GPU/CPU) driven via the Kaggle API

---

## License

Educational capstone project. The Amazon Reviews 2023 dataset is © its authors (McAuley Lab); see the dataset
page for its terms.
