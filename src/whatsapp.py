"""Step 5. Test on images that really went through WhatsApp.

  python src/whatsapp.py pack      choose 200 test images -> whatsapp_send/real and whatsapp_send/fake
  (send them as photos, save the received copies into whatsapp_received/real and /fake)
  python src/whatsapp.py score     match, measure the compression, score the detectors
"""
import io, random, shutil

import numpy as np
import pandas as pd
from PIL import Image

from common import CONDITIONS, ROOT, SEED, device, folders, list_images, parser
from evaluate import score_all, summarise

SEND, RECEIVED = ROOT / "whatsapp_send", ROOT / "whatsapp_received"


def thumb(path):
    v = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.BILINEAR), float).ravel()
    return (v - v.mean()) / (v.std() + 1e-9)


def match(received, originals):
    """WhatsApp renames files, so find each original by comparing tiny grey thumbnails."""
    A = np.stack([thumb(p) for p in received]); B = np.stack([thumb(p) for p, _ in originals])
    sim = A @ B.T / A.shape[1]
    best, top2 = sim.argmax(1), np.sort(sim, 1)[:, -2:]
    pairs, used = [], set()
    for i, j in enumerate(best):
        if top2[i, 1] < 0.95 or top2[i, 1] - top2[i, 0] < 0.02 or j in used:
            print("skipped (no safe match):", received[i].name)
            continue
        used.add(j)
        pairs.append((received[i], originals[j]))
    return pairs


def jpeg_quality(path):
    """Closest standard JPEG quality, judged by the brightness quantisation table in the file."""
    im = Image.open(path)
    if im.format != "JPEG":
        return None
    q, tables = np.array(im.quantization[0]), []
    for k in range(1, 101):
        b = io.BytesIO(); Image.new("RGB", (8, 8)).save(b, "JPEG", quality=k)
        tables.append(np.abs(np.array(Image.open(b).quantization[0]) - q).mean())
    return int(np.argmin(tables)) + 1, float(min(tables))


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("step", choices=["pack", "score"])
    args = p.parse_args()
    data, out = folders(args.smoke)
    if args.smoke:
        SEND, RECEIVED = data / "send", data / "received"
    items = list_images(data / "test")
    rng, n = random.Random(SEED), 10 if args.smoke else 100
    chosen = [x for y in (0, 1) for x in rng.sample([i for i in items if i[1] == y], n)]
    if args.step == "pack":
        for q, _ in chosen:
            for folder in (SEND, RECEIVED):
                (folder / q.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(q, SEND / q.parent.name / f"{q.parent.name}_{q.name}")
        print(f"{len(chosen)} images in {SEND}. Send as photos (not documents), standard quality.")
    else:
        got = sorted(f for f in RECEIVED.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        if not got:
            raise SystemExit(f"Put the received images in {RECEIVED} first.")
        pairs = match(got, chosen)
        if len({y for _, (_, y) in pairs}) < 2:
            raise SystemExit("Need matched images of both classes.")
        print(f"matched {len(pairs)} of {len(chosen)} sent")
        # The label always comes from the matched original, so a photo saved in the wrong folder does no harm.
        wrong = [r.name for r, (o, _) in pairs if r.parent.name in ("real", "fake") and r.parent.name != o.parent.name]
        print(f"in the wrong real/fake folder (corrected automatically): {len(wrong)}", *wrong)
        info = pd.DataFrame([dict(size=str(Image.open(r).size), kb_before=o.stat().st_size / 1024, kb_after=r.stat().st_size / 1024,
                                  quality=(jpeg_quality(r) or (None, None))[0], table_error=(jpeg_quality(r) or (None, None))[1])
                             for r, (o, _) in pairs])
        info.to_csv(out / "whatsapp_files.csv", index=False)
        print(info.groupby(["size", "quality"], dropna=False).agg(images=("size", "count"), kb_before=("kb_before", "mean"),
                                                    kb_after=("kb_after", "mean"), table_error=("table_error", "mean")).round(2))
        same = [o for _, o in pairs]  # the same images before WhatsApp, so the comparison is fair
        sets = {("whatsapp", c): (same, CONDITIONS[c]) for c in ("clean", "jpeg_90", "jpeg_75", "jpeg_50")}
        sets[("whatsapp", "real_whatsapp")] = ([(r, y) for r, (_, y) in pairs], None)
        df = score_all(sets, out, device())
        df.to_csv(out / "scores" / "whatsapp_scores.csv", index=False)
        res = summarise(df)
        res.round(4).to_csv(out / "whatsapp_results.csv", index=False)
        print(res.pivot(index="condition", columns="detector", values="accuracy").round(3))
