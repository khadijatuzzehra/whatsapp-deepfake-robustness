"""Step 2. Fine-tune an ImageNet ResNet-50 to separate real from StyleGAN faces."""
import time

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from common import IMAGENET, Faces, device, folders, list_images, loader, parser, random_share, seed_all


def build(weights=None):
    net = resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, 1)  # one output: how fake the image looks
    return net


@torch.no_grad()
def predict(net, ds, dev, batch=64):
    net.eval()
    return np.concatenate([torch.sigmoid(net(x.to(dev))).squeeze(1).cpu().numpy() for x, _ in loader(ds, batch)])


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--augment", action="store_true", help="also train on randomly shrunk/compressed images")
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()
    seed_all()
    dev = device()
    data, out = folders(args.smoke)
    name = "resnet50_aug" if args.augment else "resnet50"
    train = Faces(list_images(data / "train"), IMAGENET, random_share if args.augment else None, train=True)
    val_items = list_images(data / "val")
    val, y = Faces(val_items, IMAGENET), np.array([v for _, v in val_items])

    net = build(ResNet50_Weights.IMAGENET1K_V2).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn, best = nn.BCEWithLogitsLoss(), -1.0
    for epoch in range(1 if args.smoke else args.epochs):
        net.train()
        t, losses = time.time(), []
        for x, t_y in loader(train, 32, shuffle=True):
            loss = loss_fn(net(x.to(dev)).squeeze(1), t_y.float().to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        acc = ((predict(net, val, dev) >= 0.5) == y).mean()
        print(f"{name} epoch {epoch+1}: loss {np.mean(losses):.4f}  val accuracy {acc:.4f}  "
              f"{len(train)/(time.time()-t):.0f} img/s", flush=True)
        if acc > best:  # keep the epoch that does best on validation, never on test
            best = acc
            torch.save(net.state_dict(), out / "models" / f"{name}.pt")
    print("best val accuracy", round(float(best), 4))
