"""Shared pieces: folders, image conditions, model loading, metrics."""
import argparse, io, os, random
from pathlib import Path

import certifi

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # python.org builds on macOS lack certificates

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
pd.set_option("display.width", 200, "display.max_columns", 20)
CROP = 224
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP_NORM = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
CLIP_NAME = "openai/clip-vit-large-patch14"


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--smoke", action="store_true", help="tiny run that only checks the code works")
    return p


def folders(smoke):
    """Smoke runs never touch the real data or results."""
    data = ROOT / ("data_smoke" if smoke else "data")
    out = ROOT / ("outputs_smoke" if smoke else "outputs")
    for d in (out / "models", out / "scores"):
        d.mkdir(parents=True, exist_ok=True)
    return data, out


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---------- What happens to an image while it is being shared ----------

def jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def shrink(img, scale):
    w, h = img.size
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def restore(img, size):
    return img.resize(size, Image.BICUBIC)


# The detector always sees an image of the original size, so a shrunken image is scaled back up.
CONDITIONS = {
    "clean": lambda im: im,
    "jpeg_90": lambda im: jpeg(im, 90),
    "jpeg_75": lambda im: jpeg(im, 75),
    "jpeg_50": lambda im: jpeg(im, 50),
    "jpeg_30": lambda im: jpeg(im, 30),
    "resize_75": lambda im: restore(shrink(im, 0.75), im.size),
    "resize_50": lambda im: restore(shrink(im, 0.50), im.size),
    "resize_50_jpeg_75": lambda im: restore(jpeg(shrink(im, 0.50), 75), im.size),
}


def random_share(img):
    """Training augmentation: half the images are randomly shrunk, half randomly compressed."""
    size = img.size
    if random.random() < 0.5:
        img = shrink(img, random.uniform(0.5, 1.0))
    if random.random() < 0.5:
        img = jpeg(img, random.randint(30, 95))
    return restore(img, size) if img.size != size else img


# ---------- Data ----------

def list_images(folder):
    """Return [(path, label)], label 0 = real, 1 = fake."""
    items = [(p, y) for y, name in enumerate(("real", "fake")) for p in sorted((folder / name).glob("*.jpg"))]
    if not items:
        raise SystemExit(f"No images in {folder}. Run src/prepare_data.py first.")
    return items


class Faces(Dataset):
    def __init__(self, items, norm, change=None, train=False):
        self.items, self.change = items, change
        crop = [T.RandomCrop(CROP), T.RandomHorizontalFlip()] if train else [T.CenterCrop(CROP)]
        self.tf = T.Compose(crop + [T.ToTensor(), T.Normalize(*norm)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.change:
            img = self.change(img)
        if min(img.size) < CROP:
            s = CROP / min(img.size)
            img = img.resize((max(CROP, round(img.width * s)), max(CROP, round(img.height * s))), Image.BICUBIC)
        return self.tf(img), y


def loader(ds, batch, shuffle=False):
    # workers=0: conditions are lambdas, and decoding 256px files is not the bottleneck
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0)


# ---------- CLIP ----------

def load_clip(dev):
    from transformers import CLIPVisionModelWithProjection
    from transformers.utils import logging
    logging.set_verbosity_error(); logging.disable_progress_bar()
    dtype = torch.float32 if dev == "cpu" else torch.float16
    return CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME, dtype=dtype).to(dev).eval()


@torch.no_grad()
def clip_features(model, ds, dev, batch=32):
    """768 numbers per image, from CLIP's frozen image encoder."""
    dtype = next(model.parameters()).dtype
    return np.concatenate([model(pixel_values=x.to(dev, dtype)).image_embeds.float().cpu().numpy()
                           for x, _ in loader(ds, batch)])


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


# ---------- Metrics ----------

def metrics(y, p, boots=500):
    """y: true labels (1 = fake). p: the detector's probability that the image is fake."""
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= 0.5
    rng = np.random.default_rng(SEED)
    accs, aucs = [], []
    for _ in range(boots):
        i = rng.integers(0, len(y), len(y))
        accs.append((pred[i] == y[i]).mean())
        if 0 < y[i].sum() < len(i):
            aucs.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    alo, ahi = np.percentile(aucs, [2.5, 97.5])
    return dict(n=len(y), accuracy=(pred == y).mean(), acc_low=lo, acc_high=hi,
                auc=roc_auc_score(y, p), auc_low=alo, auc_high=ahi,
                fakes_caught=pred[y == 1].mean(), reals_wrongly_flagged=pred[y == 0].mean())
