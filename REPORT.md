# Do deepfake face detectors survive WhatsApp?

Khadija Tuz Zehra. Independent project, December 2026. The code is in this repository.

## 1. Question

Many people receive images through WhatsApp, which compresses the photos it sends. Deepfake detectors are often tested on clean images. This project asks whether detectors that separate real faces from AI-generated ones still work after an image has been sent through WhatsApp.

## 2. Related work

Ojha et al. (CVPR 2023) trained a linear layer on frozen CLIP features and reported better results on unseen generators than a fully trained network. TrueFake (Dell'Anna et al., 2025) tested detectors on images shared through Facebook, X and Telegram. This project looks at faces and at WhatsApp.

## 3. Setup

Data: 8,000 training, 1,000 validation and 2,000 test images from 140k Real and Fake Faces, half FFHQ photos and half StyleGAN. A second test set has 500 FFHQ photos and 500 Stable Diffusion XL faces. No test image was used in training. All images are 256x256 JPEGs with the same quantisation tables.

Detectors: a ResNet-50 fine-tuned for 3 epochs (AdamW, learning rate 1e-4), and logistic regression on CLIP ViT-L/14 features. Both were also trained with random shrinking and JPEG compression. The linear layer released by Ojha et al. was tested unchanged.

Conditions: JPEG quality 90, 75, 50 and 30; shrinking to 75% and 50%; shrinking to 50% followed by JPEG 75.

Real WhatsApp test: 100 real and 100 StyleGAN images from the test set were sent as photos in WhatsApp on 27 December 2026 and downloaded on an Android phone. All 200 received files were matched to their originals.

Accuracy uses a fixed cut-off of 0.5, so 50% is the same as guessing. Intervals are 95% bootstrap intervals over the test images. AUC measures how well a detector ranks fakes above real photos, without a cut-off.

## 4. Results

### Real WhatsApp images

Accuracy % on the same 200 images (100 real, 100 StyleGAN):

| condition | ResNet-50 | ResNet-50, augmented | CLIP linear | CLIP linear, augmented |
|---|---|---|---|---|
| before sending | 99.5 [98.5, 100.0] | 98.0 [96.0, 99.5] | 98.5 [96.5, 100.0] | 98.0 [96.0, 99.5] |
| simulated JPEG 75 | 76.0 [69.5, 81.5] | 92.5 [88.5, 95.5] | 96.0 [93.2, 98.5] | 96.0 [92.7, 98.3] |
| after WhatsApp | 74.5 [68.0, 80.0] | 92.5 [88.5, 95.5] | 96.5 [94.0, 98.5] | 97.5 [95.0, 99.0] |

WhatsApp kept the images at 256x256 and saved all of them with the standard JPEG quality 75 table. The average file went from 28.1 KB to 10.6 KB. For these images, simulated JPEG 75 gave accuracy within 1.5 points of the real result for all four detectors.

### Simulated compression and shrinking

Accuracy % on the full test set (1,000 real, 1,000 StyleGAN):

| condition | ResNet-50 | ResNet-50, augmented | CLIP linear | CLIP linear, augmented |
|---|---|---|---|---|
| clean | 97.9 | 96.7 | 98.1 | 96.9 |
| JPEG 75 | 72.7 | 91.7 | 92.8 | 94.2 |
| JPEG 50 | 68.3 | 88.9 | 89.2 | 92.5 |
| shrunk to 50% | 72.5 | 92.3 | 92.0 | 93.8 |
| shrunk to 50%, then JPEG 75 | 71.9 | 83.4 | 81.3 | 89.9 |

### A generator not seen in training

Accuracy % on 500 real photos and 500 Stable Diffusion XL faces:

| condition | ResNet-50 | ResNet-50, augmented | CLIP linear | CLIP linear, augmented |
|---|---|---|---|---|
| clean | 49.4 | 54.7 | 58.2 | 63.9 |
| JPEG 75 | 29.7 | 58.7 | 59.9 | 63.9 |

No detector passed 70% under any condition. On clean images the plain ResNet caught 1% of the SDXL faces, and the best detector caught 30%.

The layer released by Ojha et al. scored 67.0% on the clean StyleGAN test set at the 0.5 cut-off, with an AUC of 0.903. Every condition, with AUC and error rates, is in [outputs/tables.md](outputs/tables.md).

## 5. What failed

The plain ResNet did not fail by missing fakes. After WhatsApp it still caught all 100 fakes, but it also called 51 of the 100 real photos fake, up from 1 before sending. Its AUC was still 0.968, so much of the drop comes from scores moving across the fixed cut-off. Shrinking alone did the opposite: the ResNet caught only 46% of fakes and rarely flagged real photos.

Training on compressed and shrunk images brought most of the ResNet's accuracy back, at a cost of about one point on clean images. It did not solve the unseen generator.

A possible explanation is that the fine-tuned ResNet relied on fine detail that compression changes, while the frozen CLIP features depend on it less. This project did not test that.

## 6. Limits

- One training run per model, so the variation between runs is unknown.
- The WhatsApp test has 200 images, one sender and one receiving phone.
- The images are 256x256. WhatsApp did not resize them, and larger photos may be treated differently.
- All real photos come from one source (FFHQ), and StyleGAN is an older generator.
- The augmented detectors were tested on the same kinds of damage they were trained with.
- The SDXL faces look softer than photos and come from a single dataset.

## 7. Next step

Train on faces from several generators, with and without compression, and test on one that was left out. This would show whether one detector can handle both compression and an unseen generator.

## References

Ojha, Li and Lee. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023. arXiv:2302.10174.

Dell'Anna et al. TrueFake: A Real World Case Dataset of Last Generation Fake Images also Shared on Social Networks. 2025. arXiv:2504.20658.
