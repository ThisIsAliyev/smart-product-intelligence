"""
M4 — Transformers (DistilBERT fine-tuning).

Fine-tunes DistilBERT for 5-class rating classification from review text and
compares macro-F1 against the M3 TF-IDF baseline.

Runs on CPU with PyTorch: this Kaggle image's `transformers` has no TF model
classes, and its torch CUDA build can't run transformer kernels on the GPU
(see M3). So we fine-tune a modest sample on CPU. Class weights counter the
heavy 5-star skew so the model doesn't collapse to one class.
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
    from src import data, utils
except ImportError:
    import data, utils

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
os.makedirs(OUT, exist_ok=True)

import traceback
def _excepthook(et, e, tb):
    with open(os.path.join(OUT, "m4_trace.txt"), "w") as f:
        traceback.print_exception(et, e, tb, file=f)
    traceback.print_exception(et, e, tb)
sys.excepthook = _excepthook

# CPU-sized fine-tune.
MAX_TRAIN = 2500
MAX_TEST = 1500
MAXLEN = 96
EPOCHS = 2
BATCH = 16
M3_BASELINE_F1 = 0.46  # TF-IDF + LogReg from M3, for reference


def find_file(name):
    for c in ["/kaggle/input/spi-m0", os.path.join(OUT, "splits"), OUT, "data/splits"]:
        p = os.path.join(c, name)
        if os.path.exists(p):
            return p
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def to_label(r):
    return int(np.clip(round(float(r)) - 1, 0, 4))


# --- load review text + labels (split by product upstream — no leakage) ---
rev_csv = find_file("reviews.csv")
if rev_csv:
    print(f"[M4] reviews from {rev_csv}")
    reviews = pd.read_csv(rev_csv)
else:
    print("[M4] reviews.csv not found — regenerating from src.data")
    df = data.load_and_join(category="Toys_and_Games", max_reviews=50000)
    products = data.clean_tabular(data.build_product_table(df))
    tr, va, te = data.split_by_product(products, seed=42)
    sp = {a: n for n, part in (("train", tr), ("val", va), ("test", te)) for a in part["parent_asin"]}
    reviews = df[["parent_asin", "rating", "text"]].copy()
    reviews["split"] = reviews["parent_asin"].map(sp)

reviews = reviews.dropna(subset=["text", "rating", "split"]).copy()
reviews["text"] = reviews["text"].astype(str)
reviews["label"] = reviews["rating"].apply(to_label)

tr = reviews[reviews["split"] == "train"].sample(frac=1, random_state=42).head(MAX_TRAIN)
te = reviews[reviews["split"] == "test"].head(MAX_TEST)
print(f"[M4] train={len(tr)} test={len(te)} class dist(train)={tr['label'].value_counts().sort_index().to_dict()}")

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = torch.device("cpu")
torch.set_num_threads(max(1, os.cpu_count() or 2))
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")


class ReviewDS(Dataset):
    def __init__(self, texts, labels):
        self.enc = tok(texts, truncation=True, padding=True, max_length=MAXLEN, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        return item, self.labels[i]


y_tr = tr["label"].values
y_te = te["label"].values
train_dl = DataLoader(ReviewDS(tr["text"].tolist(), y_tr.tolist()), batch_size=BATCH, shuffle=True)
test_dl = DataLoader(ReviewDS(te["text"].tolist(), y_te.tolist()), batch_size=32)

# --- class weights (counter 5-star skew) ---
present = np.unique(y_tr)
cw = compute_class_weight("balanced", classes=present, y=y_tr)
weights = np.ones(5, dtype="float32")
for c, w in zip(present, cw):
    weights[int(c)] = w
print("[M4] class weights:", weights.tolist())
loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights))

# --- fine-tune DistilBERT (pretrained weights, CLAUDE.md rule #4) ---
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=5).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)

model.train()
for epoch in range(EPOCHS):
    for step, (enc, lab) in enumerate(train_dl):
        opt.zero_grad()
        out = model(**{k: v.to(device) for k, v in enc.items()})
        loss = loss_fn(out.logits, lab.to(device))
        loss.backward()
        opt.step()
        if step % 25 == 0:
            print(f"[M4] epoch {epoch} step {step}/{len(train_dl)} loss {loss.item():.4f}")

# --- evaluate ---
model.eval()
preds = []
with torch.no_grad():
    for enc, lab in test_dl:
        out = model(**{k: v.to(device) for k, v in enc.items()})
        preds.append(out.logits.argmax(1).cpu().numpy())
pred = np.concatenate(preds)
f1 = utils.macro_f1(y_te, pred)
acc = accuracy_score(y_te, pred)
print(f"[M4] DistilBERT macro-F1={f1:.4f} acc={acc:.4f}")

summary = (
    "✅ M4 complete\n"
    f"  DistilBERT macro-F1:   {f1:.4f}\n"
    f"  DistilBERT accuracy:   {acc:.4f}\n"
    f"  M3 TF-IDF baseline F1: {M3_BASELINE_F1:.4f} (reference)\n"
    f"  Winner: {'DistilBERT' if f1 > M3_BASELINE_F1 else 'TF-IDF baseline'}\n"
    f"  train={len(tr)} test={len(te)} (CPU fine-tune)\n"
)
print("\n" + summary)
with open(os.path.join(OUT, "m4_metrics.txt"), "w", encoding="utf-8") as fh:
    fh.write(summary)
