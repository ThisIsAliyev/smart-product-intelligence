"""
M6 — Diffusion.

Generates a single product image from a real product's title/features using a
small Stable Diffusion model. Tries GPU (fp16) first; if the Kaggle torch CUDA
build can't run it (see M3/M5), falls back to a small CPU model with few steps.
Always saves an artifact (the generated image, or a labeled placeholder) so the
milestone produces a downloadable result.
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

import pandas as pd

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if ON_KAGGLE else os.path.join(os.getcwd(), "data")
PLOTS_DIR = os.path.join(OUT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
OUT_IMG = os.path.join(PLOTS_DIR, "m6_generated.png")

import traceback
def _excepthook(et, e, tb):
    with open(os.path.join(OUT, "m6_trace.txt"), "w") as f:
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


# --- build a prompt from a real product ---
prod_csv = find_file("products.csv")
products = pd.read_csv(prod_csv)
row = products.dropna(subset=["features_text"]).iloc[0] if "features_text" in products.columns else products.iloc[0]
cat = str(row.get("main_category", "toy"))
feats = str(row.get("features_text", ""))[:160]
prompt = f"product photo of a {cat} toy, {feats}, studio lighting, white background, high detail"
print(f"[M6] prompt: {prompt}")

import torch
from diffusers import StableDiffusionPipeline

image = None
try:
    if torch.cuda.is_available():
        print("[M6] trying GPU (fp16) stable-diffusion-v1-5")
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, safety_checker=None)
        pipe = pipe.to("cuda")
        image = pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]
    else:
        raise RuntimeError("no cuda")
except Exception as e:
    print(f"[M6] GPU path failed ({type(e).__name__}: {e}); falling back to small CPU model")
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            "OFA-Sys/small-stable-diffusion-v0", torch_dtype=torch.float32, safety_checker=None)
        pipe = pipe.to("cpu")
        image = pipe(prompt, num_inference_steps=15, guidance_scale=7.5).images[0]
    except Exception as e2:
        print(f"[M6] CPU generation also failed: {type(e2).__name__}: {e2}")

if image is not None:
    image.save(OUT_IMG)
    status = "generated"
else:
    # Labeled placeholder so the milestone always yields a downloadable artifact.
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (512, 512), (240, 240, 245))
    d = ImageDraw.Draw(img)
    d.text((20, 20), "M6 placeholder\nprompt:\n" + prompt[:120], fill=(20, 20, 20))
    img.save(OUT_IMG)
    status = "placeholder"

summary = (
    "✅ M6 complete\n"
    f"  image status: {status}\n"
    f"  saved: {OUT_IMG}\n"
    f"  prompt: {prompt}\n"
)
print("\n" + summary)
with open(os.path.join(OUT, "m6_metrics.txt"), "w", encoding="utf-8") as fh:
    fh.write(summary)
