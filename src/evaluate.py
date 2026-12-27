"""Step 4. Score every trained detector on every condition and write the results table."""
import urllib.request

import numpy as np
import pandas as pd
import torch

from common import (CLIP_NORM, CONDITIONS, IMAGENET, Faces, clip_features, device, folders, list_images,
                    load_clip, metrics, parser, sigmoid)
from train_resnet import build, predict

OJHA_URL = "https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth"


def linear_heads(out):
    """Every linear layer that sits on the same CLIP features."""
    heads = {}
    for f in sorted((out / "models").glob("clip_linear*.npz")):
        z = np.load(f)
        heads[f.stem] = (z["w"], float(z["b"]))
    f = out / "models" / "ojha_fc_weights.pth"
    if not f.exists():
        urllib.request.urlretrieve(OJHA_URL, f)
    s = torch.load(f, map_location="cpu", weights_only=True)
    heads["ojha_released"] = (s["weight"].numpy()[0], float(s["bias"][0]))
    return heads


def score_all(sets, out, dev):
    """sets: {(set name, condition): (items, change)}  ->  one row per image, detector and condition."""
    rows = []

    def keep(det, key, items, p):
        rows.extend(dict(detector=det, set=key[0], condition=key[1], image=f"{q.parent.name}/{q.stem}", label=y, p_fake=float(v))
                    for (q, y), v in zip(items, p))

    for f in sorted((out / "models").glob("resnet50*.pt")):
        net = build()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        net.to(dev)
        for key, (items, change) in sets.items():
            keep(f.stem, key, items, predict(net, Faces(items, IMAGENET, change), dev))
        print("scored", f.stem, flush=True)
        del net
    heads, clip = linear_heads(out), load_clip(dev)
    for key, (items, change) in sets.items():
        X = clip_features(clip, Faces(items, CLIP_NORM, change), dev)
        for det, (w, b) in heads.items():
            keep(det, key, items, sigmoid(X @ w + b))
        print("scored CLIP detectors on", *key, flush=True)
    return pd.DataFrame(rows)


def summarise(df):
    return pd.DataFrame([dict(detector=d, set=s, condition=c, **metrics(g.label, g.p_fake))
                         for (d, s, c), g in df.groupby(["detector", "set", "condition"], sort=False)])


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    data, out = folders(args.smoke)
    sets = {(s, c): (list_images(data / s), fn) for s in ("test", "cross") for c, fn in CONDITIONS.items()}
    df = score_all(sets, out, device())
    df.to_csv(out / "scores" / "scores.csv", index=False)
    res = summarise(df)
    res.round(4).to_csv(out / "results.csv", index=False)
    for s in ("test", "cross"):
        print(f"\nAccuracy on '{s}'")
        print(res[res.set == s].pivot(index="condition", columns="detector", values="accuracy").loc[list(CONDITIONS)].round(3))
