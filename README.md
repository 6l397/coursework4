\# Animal Breed Classification



This repository provides a PyTorch-based reference implementation for fine-tuning an EfficientNet backbone to classify dog and cat breeds, with optional zero-shot CLIP fallback. It follows the hybrid pipeline described in the technical plan:



```

Input Image -> Quality Check -> Fine-tuned CNN -> Confidence Gate -> GPT-4V/CLIP Fallback

```



\## Features

\- \*\*Fine-tuning first\*\*: EfficientNet-B3 (via `timm`) with top-1/top-5 metrics and cosine scheduler.

\- \*\*Data module\*\*: Lightning `DataModule` wrapping `torchvision.datasets.ImageFolder` with albumentations-based augmentation.

\- \*\*Training CLI\*\*: Single entry point for freezing/unfreezing the backbone and logging checkpoints.

\- \*\*Inference CLI\*\*: Predict top-k breeds on individual images or folders.

\- \*\*Extensible\*\*: Swap the backbone (ResNet/ViT via `timm`) or plug in a CLIP/GPT-4V fallback.



\## Project Layout

```

breed\_classifier/

├── config.py                # Training/inference configuration dataclasses

├── data/

│   ├── datamodule.py        # LightningDataModule for ImageFolder datasets

│   └── transforms.py        # Albumentations pipelines for train/val/test

├── models/

│   └── efficientnet.py      # LightningModule wrapping a timm backbone

├── predict.py               # Inference script (single image or directory)

└── train.py                 # Training entry point

configs/

└── example.yaml             # Example training configuration

requirements.txt             # Python dependencies

```



\## Installation

Use Python 3.10+.



```bash

python -m venv .venv

source .venv/bin/activate

pip install --upgrade pip

pip install -r requirements.txt

```



\## Data Preparation

Place your dataset in ImageFolder format:

```

data/

&nbsp; train/

&nbsp;   breed\_a/\*.jpg

&nbsp;   breed\_b/\*.jpg

&nbsp; val/

&nbsp;   breed\_a/\*.jpg

&nbsp;   breed\_b/\*.jpg

&nbsp; test/

&nbsp;   breed\_a/\*.jpg

&nbsp;   breed\_b/\*.jpg

```

\- Stanford Dogs / Oxford-IIIT Pet can be reorganized into this layout.

\- Update `configs/example.yaml` with the data paths.



\## Training

```bash

python -m breed\_classifier.train --config configs/example.yaml

```

Key flags:

\- `--config`: Path to a YAML file with overrides.

\- `--unfreeze-epoch`: Epoch at which to unfreeze the backbone (0 keeps it frozen).

\- `--precision`: Trainer precision (e.g., 16 for mixed precision).



\## Inference

```bash

python -m breed\_classifier.predict \\

&nbsp; --checkpoint outputs/best.ckpt \\

&nbsp; --image path/to/dog.jpg \\

&nbsp; --top-k 5

```



\## Notes

\- This repo does not bundle datasets. Use the URLs in the technical plan to download them.

\- The CLIP/GPT-4V fallback is intentionally left as an integration point; you can add it in `predict.py` when confidence is low.

\- Default image size is 300 (EfficientNet-B3). Override with `--image-size`.

