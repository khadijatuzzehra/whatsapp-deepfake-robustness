# Do deepfake face detectors survive WhatsApp?

An independent project. It tests whether detectors that separate real photos from AI-generated faces still work after the images have been compressed and shrunk the way messaging apps do it.

There are five detectors. `resnet50` is an ImageNet ResNet-50 fine-tuned on real and StyleGAN faces. `clip_linear` is a single linear layer on frozen CLIP ViT-L/14 features, following [Ojha et al., CVPR 2023](https://arxiv.org/abs/2302.10174). Each also has an `_aug` version trained on randomly compressed and shrunk images. `ojha_released` uses the linear layer those authors published, unchanged.

## Results

Accuracy on the same 200 test images (100 real, 100 StyleGAN), before and after sending them through WhatsApp:

| detector | before | after WhatsApp |
|---|---|---|
| `resnet50` | 99.5% | 74.5% |
| `resnet50_aug` | 98.0% | 92.5% |
| `clip_linear` | 98.5% | 96.5% |
| `clip_linear_aug` | 98.0% | 97.5% |
| `ojha_released` | 65.5% | 60.0% |

After WhatsApp, `resnet50` still caught every fake but called 51 of the 100 real photos fake. On faces from a generator not seen in training (SDXL), no detector passed 70%. See [REPORT.md](REPORT.md) for the method and limits, and [outputs/tables.md](outputs/tables.md) for every number.

## Setup

Python 3.12. Tested on an Apple M3 with 16 GB of memory.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Run

Add `--smoke` to any command for a tiny run that only checks the code. Smoke results mean nothing.

```bash
.venv/bin/python src/prepare_data.py
.venv/bin/python src/train_resnet.py
.venv/bin/python src/train_resnet.py --augment
.venv/bin/python src/train_clip.py
.venv/bin/python src/train_clip.py --augment
.venv/bin/python src/evaluate.py
.venv/bin/python src/whatsapp.py pack
.venv/bin/python src/whatsapp.py score
.venv/bin/python src/tables.py
```

Between `pack` and `score`, send the images in `whatsapp_send/real` and `whatsapp_send/fake` through WhatsApp and save the received copies in `whatsapp_received/real` and `whatsapp_received/fake`.

## Data

Real and StyleGAN faces come from [140k Real and Fake Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces) (real photos from FFHQ). The unseen generator is Stable Diffusion XL, from [bitmind's FFHQ-based set](https://huggingface.co/datasets/bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_untransformed_faces). No images are stored in this repository.

| split | real | fake | use |
|---|---|---|---|
| train | 4000 | 4000 StyleGAN | training |
| val | 500 | 500 StyleGAN | choosing the epoch and regularisation |
| test | 1000 | 1000 StyleGAN | results |
| cross | 500 | 500 SDXL | results on an unseen generator |
