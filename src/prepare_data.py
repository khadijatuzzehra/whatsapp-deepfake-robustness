"""Step 1. Download a balanced slice of each dataset (not the full 4 GB each)."""
import io
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

from common import folders, parser

STYLEGAN = "datasets/TheKernel01/140k-Real-and-Fake-Faces/data/"
SDXL = ("datasets/bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_untransformed_faces/"
        "data/train-00000-of-00008.parquet")
# images per class
SIZES = {"train": 4000, "val": 500, "test": 1000, "cross": 500}
SMOKE = {"train": 60, "val": 20, "test": 20, "cross": 10}
SHARDS = {"train": "train-00000-of-00006", "val": "validation-00000-of-00002", "test": "test-00000-of-00002"}


def rows(path, columns):
    pf = pq.ParquetFile(HfFileSystem(skip_instance_cache=True).open(path))
    for g in range(pf.num_row_groups):
        yield from pf.read_row_group(g, columns=columns).to_pylist()


def folder(out, split, label):
    d = out / split / ("real", "fake")[label]
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_stylegan(split, per_class, out, extra_real=0):
    """Real = FFHQ photos, fake = StyleGAN. Files are saved byte for byte, with no re-compression.

    extra_real: further real photos from the same shard, used as the real half of 'cross'.
    They come after the test photos, so the two sets never share an image.
    """
    want, count = [per_class + extra_real, per_class], [0, 0]
    for r in rows(STYLEGAN + SHARDS[split] + ".parquet", ["image", "label"]):
        y = r["label"]
        if count[y] < want[y]:
            extra = count[y] >= per_class
            d = folder(out, "cross" if extra else split, y)
            (d / f"{count[y] - per_class if extra else count[y]:05d}.jpg").write_bytes(r["image"]["bytes"])
            count[y] += 1
        if count == want:
            break
    assert count == want, count
    print(split, "real/fake:", count, flush=True)


def save_sdxl(per_class, out):
    """Unseen generator: Stable Diffusion XL faces modelled on FFHQ photos.

    They are PNG files. Real photos are JPEG, so a detector could spot the format instead of the
    fake. Each one is therefore saved with the same JPEG quantisation tables as the real photos.
    """
    first = next(rows(STYLEGAN + SHARDS["test"] + ".parquet", ["image"]))
    tables = Image.open(io.BytesIO(first["image"]["bytes"])).quantization
    d = folder(out, "cross", 1)
    for i, r in enumerate(rows(SDXL, ["image"])):
        if i == per_class:
            break
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        assert im.size == (256, 256), im.size
        im.save(d / f"{i:05d}.jpg", "JPEG", qtables=tables, subsampling="4:2:0")
    print("cross fake:", per_class, flush=True)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    data, _ = folders(args.smoke)
    n = SMOKE if args.smoke else SIZES
    with ThreadPoolExecutor(4) as ex:  # the downloads do not depend on each other
        jobs = [ex.submit(save_stylegan, s, n[s], data, n["cross"] if s == "test" else 0) for s in SHARDS]
        jobs.append(ex.submit(save_sdxl, n["cross"], data))
        for j in jobs:
            j.result()
