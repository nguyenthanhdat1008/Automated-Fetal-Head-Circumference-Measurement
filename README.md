# Automated Fetal Head Circumference Measurement in 2D Ultrasound Images

This repo contains a PyTorch model for fetal head segmentation on HC18 ultrasound images. It combines a pretrained ResNet101 encoder, an ASPP module, and a UNet3+ style decoder.

## What the model does

The input is one grayscale ultrasound image. The output is a binary mask showing the fetal head. The network returns logits at the input size, so you apply sigmoid to get probabilities and threshold at 0.5.

Here is the main structure:

- Encoder: torchvision ResNet101 with IMAGENET1K_V2 weights. It gives four feature maps at 1/4, 1/8, 1/16, and 1/32 resolution, with 256, 512, 1024, and 2048 channels. The first convolution keeps its original 3 channels, and dataset.py reads grayscale images as RGB.
- ASPP: placed after the last encoder map. It has a 1x1 branch, three dilated 3x3 branches with rates 6, 12, and 18, plus global average pooling. The five outputs are concatenated and projected to 256 channels.
- Decoder: four FullScaleFusion blocks at 1/16, 1/8, 1/4, and 1/2 resolution. Each one resizes every encoder map and the ASPP map to the same size, projects them to 256 channels, concatenates them, and merges them with two convolutions.
- Head: ConvBNReLU from 256 to 128 channels, then a 1x1 convolution to one channel. The result is upsampled back to the input size.

Training uses DiceBCELoss (half BCE, half Dice), AdamW with lr 1e-4 and weight decay 1e-4, gradient clipping at 1.0, and ReduceLROnPlateau on validation Dice with factor 0.5 and patience 8. The seed is set to 42.

During training, images are resized to 320x320 and augmented with horizontal flip, vertical flip, rotation up to 15 degrees, brightness and contrast changes, and Gaussian noise. Validation only uses resize and ImageNet normalization.

## Folder layout

```
Automated Fetal Head Circumference Measurement in 2D Ultrasound Images/
|-- README.md
|-- requirements.txt
|-- preprocess.py
|-- dataset.py
|-- model.py
|-- losses.py
|-- train.py
|-- data/
|   |-- train/
|   |   |-- images/
|   |   `-- masks/
|   `-- val/
|       |-- images/
|       `-- masks/
`-- checkpoints/
    |-- best_model.pt
    `-- last_model.pt
```

The `data` and `checkpoints` folders are created when you run the scripts. They are ignored by git.

Each file has a clear job:

- preprocess.py turns HC18 annotations into filled binary masks and splits the data into train and val.
- dataset.py loads matching image and mask pairs.
- model.py defines the network.
- losses.py has the loss and the Dice metric.
- train.py runs training and saves checkpoints.

## Data format

The original HC18 training set is not in this repo. It should look like this:

```
training_set/
|-- 000_HC.png
|-- 000_HC_Annotation.png
|-- 001_HC.png
`-- 001_HC_Annotation.png
```

preprocess.py takes the largest contour from each annotation, fills it in as 255 for the fetal head and 0 for the background, and saves it with the suffix `_Mask.png`. The split is random, 85% train and 15% val, with random_state 42.

After preprocessing, each image `name.png` must have a mask called `name_Mask.png`. Files with `_Annotation` or `_Mask` in their name are skipped when the dataset lists images. Masks are thresholded at pixel value 127 and converted to 0.0 or 1.0.

## Install

Python 3.9 or newer is recommended, along with a PyTorch build that matches your hardware.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The main packages are torch, torchvision, albumentations, opencv-python, numpy, scikit-learn, and tqdm.

## Prepare the data

1. Download and unzip the HC18 training set.
2. Run the script from the repo root and point it at the unzipped folder:

```
python preprocess.py --raw_dir /path/to/training_set --output_dir ./data
```

`--raw_dir` defaults to ./training_set and `--output_dir` defaults to ./data. The split keeps 15% of the images for validation and uses seed 42. Use `--val_size` and `--seed` if you want different values.

## Train

With all defaults, training reads from ./data and writes checkpoints to ./checkpoints:

```
python train.py
```

You can change the settings:

```
python train.py \
  --data_dir ./data \
  --checkpoint_dir ./checkpoints \
  --epochs 100 \
  --batch_size 4 \
  --image_size 320 \
  --lr 1e-4 \
  --num_workers 0
```

The arguments are:

- `--data_dir`: folder with train and val subfolders. Default is ./data.
- `--checkpoint_dir`: where checkpoints are saved. Default is ./checkpoints.
- `--epochs`: number of epochs. Default is 100.
- `--batch_size`: batch size for train and val. Default is 4.
- `--image_size`: resize target, used for both sides. Default is 320.
- `--lr`: starting learning rate. Default is 1e-4.
- `--num_workers`: DataLoader workers. Default is 0.
- `--device`: set mps, cuda, or cpu. By default it picks mps, then cuda, then cpu.

Every epoch prints train loss, train Dice, validation loss, and validation Dice. last_model.pt is overwritten each epoch, while best_model.pt only changes when validation Dice improves.

A checkpoint stores the epoch, model weights, optimizer state, validation Dice, and image size. To load one:

```python
import torch
from model import HybridDeepLabUNet3Plus

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridDeepLabUNet3Plus(pretrained=False).to(device)
ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

For inference, use the same resize and normalization as val_transform in train.py. The mask is `torch.sigmoid(model(x)) > 0.5`.

Note that both loaders use drop_last=True, so a final batch smaller than batch_size is skipped. If your validation set is small, pick a batch size that fits or change that flag.

## Use a different dataset

You do not have to run preprocess.py if you already have binary masks. Just put images in `data/train/images` and masks in `data/train/masks`, with the same naming rule, then point train.py at the folder with `--data_dir`.

## Data source

The dataset comes from the HC18 Challenge for fetal head segmentation in ultrasound. Please follow its terms of use if you publish results.
