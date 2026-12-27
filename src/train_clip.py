"""Step 3. Frozen CLIP features + one linear layer, after Ojha et al. (CVPR 2023)."""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import (CLIP_NORM, Faces, clip_features, device, folders, list_images, load_clip, parser,
                    random_share, seed_all)

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--augment", action="store_true", help="also train on randomly shrunk/compressed images")
    args = p.parse_args()
    seed_all()
    dev = device()
    data, out = folders(args.smoke)
    name = "clip_linear_aug" if args.augment else "clip_linear"
    clip = load_clip(dev)
    train, val = list_images(data / "train"), list_images(data / "val")
    t = time.time()
    X = clip_features(clip, Faces(train, CLIP_NORM, random_share if args.augment else None), dev)
    print(f"{len(train)/(time.time()-t):.0f} img/s")
    Xv = clip_features(clip, Faces(val, CLIP_NORM), dev)
    y, yv = np.array([v for _, v in train]), np.array([v for _, v in val])

    mean, std = X.mean(0), X.std(0) + 1e-6
    best = None
    for alpha in (1000, 100, 10, 1):  # regularisation strength (higher = simpler), chosen on validation
        m = LogisticRegression(alpha=alpha, max_iter=2000).fit((X - mean) / std, y)
        acc = m.score((Xv - mean) / std, yv)
        print(f"{name} alpha={alpha}: val accuracy {acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, m)
    np.savez(out / "models" / f"{name}.npz", w=best[1].coef_[0] / std,
             b=best[1].intercept_[0] - (best[1].coef_[0] * mean / std).sum())
    print("best val accuracy", round(float(best[0]), 4))
