"""
M1 — Tabular MLP.

Predict product `average_rating` from metadata features. Baseline
(LinearRegression) before the Keras MLP (CLAUDE.md rule #2). Reads the
product-level splits produced by M0 (mounted from the M0 kernel output if
available, otherwise regenerated deterministically from src.data).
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
PLOTS_DIR = os.path.join(OUT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

FEATURES = ["log_price", "log_rating_number", "main_category_code",
            "len_features", "len_description"]
TARGET = "average_rating"


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def find_artifact(name):
    """Locate an M0 artifact: explicit paths first, then anywhere under /kaggle/input."""
    for c in ["/kaggle/input/spi-m0", os.path.join(OUT, "splits"), OUT, "data/splits"]:
        p = os.path.join(c, name)
        if os.path.exists(p):
            return p
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def load_splits():
    """Find M0's product splits; regenerate from src.data if not present."""
    tr = find_artifact("train.csv")
    if tr:
        d = os.path.dirname(tr)
        print(f"[M1] using splits from {d}")
        return (pd.read_csv(os.path.join(d, "train.csv")),
                pd.read_csv(os.path.join(d, "val.csv")),
                pd.read_csv(os.path.join(d, "test.csv")))
    print("[M1] M0 splits not found — regenerating from src.data")
    df = data.load_and_join(category="Toys_and_Games", max_reviews=50000)
    products = data.clean_tabular(data.build_product_table(df))
    return data.split_by_product(products, seed=42)


train_df, val_df, test_df = load_splits()


def xy(d):
    d = d.dropna(subset=FEATURES + [TARGET])
    return d[FEATURES].values.astype("float32"), d[TARGET].values.astype("float32")


X_train, y_train = xy(train_df)
X_val, y_val = xy(val_df)
X_test, y_test = xy(test_df)
print(f"[M1] train={X_train.shape} val={X_val.shape} test={X_test.shape}")

# --- Baseline: LinearRegression (CLAUDE.md rule #2) ---
base = LinearRegression().fit(X_train, y_train)
base_pred = base.predict(X_test)
base_rmse = _rmse(y_test, base_pred)
print(f"[M1] Baseline LinearRegression  RMSE={base_rmse:.4f}  MAE={mean_absolute_error(y_test, base_pred):.4f}")

# --- MLP: 3-layer, BatchNorm + Dropout ---
mlp = models.build_mlp(input_dim=X_train.shape[1], output_dim=1, task="regression")
history = mlp.fit(X_train, y_train, validation_data=(X_val, y_val),
                  epochs=60, batch_size=256, verbose=2)
mlp_pred = mlp.predict(X_test, verbose=0).ravel()
mlp_rmse = _rmse(y_test, mlp_pred)
print(f"[M1] MLP                        RMSE={mlp_rmse:.4f}  MAE={mean_absolute_error(y_test, mlp_pred):.4f}")

# --- Learning curve plot ---
try:
    utils.plot_learning_curves(history)  # no-op display under Agg; we save explicitly below
except Exception:
    pass
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(history.history["loss"], label="train loss")
ax.plot(history.history.get("val_loss", []), label="val loss")
ax.set_title("M1 MLP learning curve"); ax.set_xlabel("epoch"); ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "m1_learning_curve.png"), dpi=110)
plt.close(fig)

print("\n✅ M1 complete")
print(f"  Baseline RMSE: {base_rmse:.4f}")
print(f"  MLP RMSE:      {mlp_rmse:.4f}")
print(f"  Winner:        {'MLP' if mlp_rmse < base_rmse else 'baseline'}")
print(f"  Plot: {os.path.join(PLOTS_DIR, 'm1_learning_curve.png')}")
