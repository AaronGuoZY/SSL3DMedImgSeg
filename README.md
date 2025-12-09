# Self-Supervised Learning for 3D CT Images

This module provides a self-supervised pretraining pipeline for 3D CT medical images using masked autoencoding techniques.

## Overview

The pipeline implements three self-supervised learning approaches:

1. **Masked Autoencoder (MAE)**: Patches the input volume and masks a portion of patches, then reconstructs the masked patches.
2. **SimMIM (Simple Masked Image Modeling)**: A simpler approach that masks 3D regions directly without patchification.
3. **Rubik's Cube SSL**: Divides the volume into cube pieces (default 3x3x3 = 27 pieces), applies random 3D rotations to pieces, and predicts which rotations were applied.

Both methods use the UNet encoder from the base model as the backbone, making it easy to transfer learned representations to downstream tasks.

## Features

- **No labels required**: Trains on raw 3D CT nifti files without segmentation masks
- **Flexible masking**: Configurable mask ratios and patch sizes
- **Data augmentation**: Built-in augmentation for robust training
- **Checkpointing**: Automatic saving of best models and encoder weights
- **Tensorboard logging**: Visualize training progress and reconstructions
- **Easy transfer**: Save encoder weights for fine-tuning on downstream tasks

## Installation

Make sure you have the required dependencies:

```bash
pip install torch torchvision nibabel numpy tqdm tensorboard
```

## Usage

### Basic Training

```bash
cd SSL_3D
python train_ssl.py \
    --image_dir /path/to/nifti/images \
    --split_file /path/to/split.json \
    --output_dir ./ssl_checkpoints \
    --model_type simmim \
    --batch_size 1 \
    --epochs 100 \
    --learning_rate 1e-4
```

### With Custom Configuration

```bash
python train_ssl.py \
    --image_dir /path/to/nifti/images \
    --split_file /path/to/split.json \
    --model_type mae \
    --mask_ratio 0.75 \
    --patch_size 16 16 16 \
    --target_size 128 128 128 \
    --batch_size 1 \
    --epochs 200
```

### Rubik's Cube SSL

```bash
python train_ssl.py \
    --image_dir /path/to/nifti/images \
    --split_file /path/to/split.json \
    --model_type rubiks_cube \
    --cube_size 3 \
    --num_rotations_per_sample 4 \
    --batch_size 1 \
    --epochs 100 \
    --learning_rate 1e-4
```

Note: `--cube_size 3` is the default (3x3x3 = 27 pieces). Use `--cube_size 2` for 2x2x2 (8 pieces).

### Resume Training

```bash
python train_ssl.py \
    --image_dir /path/to/nifti/images \
    --resume ./ssl_checkpoints/ssl_simmim_20240101_120000 \
    --epochs 200
```

## Arguments

### Data Arguments
- `--image_dir`: Directory containing nifti (.nii.gz or .nii) files
- `--split_file`: (Optional) JSON file with train/val/test splits
- `--output_dir`: Directory to save checkpoints and logs

### Model Arguments
- `--model_type`: Type of SSL model (`mae`, `simmim`, or `rubiks_cube`)
- `--mask_ratio`: Ratio of patches/regions to mask (default: 0.6)
- `--patch_size`: Patch size for MAE in format H W D (default: 16 16 16)
- `--mask_patch_size`: Mask patch size for SimMIM in format H W D (default: 32 32 32)
- `--norm_pix_loss`: Normalize pixel loss (for MAE only)
- `--cube_size`: Cube size for Rubik's cube SSL (default: 3 for 3x3x3, use 2 for 2x2x2)
- `--num_rotations_per_sample`: Number of pieces to rotate per sample (None = rotate all)

### Training Arguments
- `--batch_size`: Batch size (default: 1, adjust based on GPU memory)
- `--epochs`: Number of training epochs (default: 100)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--weight_decay`: Weight decay (default: 0.05)
- `--num_workers`: Number of data loading workers (default: 4)

### Data Preprocessing
- `--target_size`: Target size for resizing in format H W D (optional)
- `--clip_intensity`: Intensity clipping range in format min max (optional)

### Checkpointing
- `--resume`: Path to checkpoint directory to resume from
- `--save_encoder_every`: Save encoder weights every N epochs (default: 10)

## Split File Format

If using a split file, it should be a JSON file with the following format:

```json
{
  "train": ["image1", "image2", "image3", ...],
  "val": ["image4", "image5", ...],
  "test": ["image6", "image7", ...]
}
```

The filenames should be without extensions (e.g., "image1" not "image1.nii.gz").

## Output Structure

After training, the output directory will contain:

```
ssl_checkpoints/
└── ssl_simmim_20240101_120000/
    ├── config.json              # Training configuration
    ├── checkpoint_latest.pth    # Latest checkpoint
    ├── checkpoint_best.pth      # Best checkpoint (lowest validation loss)
    ├── encoder_epoch_10.pth     # Encoder weights at epoch 10
    ├── encoder_epoch_20.pth     # Encoder weights at epoch 20
    └── logs/                    # Tensorboard logs
```

## Using Pretrained Encoder for Downstream Tasks

To use the pretrained encoder for downstream tasks (e.g., segmentation):

```python
import sys
import os
sys.path.append('SSL_3D')
from utils import load_pretrained_encoder, create_segmentation_model_with_pretrained_encoder

# Option 1: Load encoder and use in your model
encoder = load_pretrained_encoder('ssl_checkpoints/.../encoder_epoch_100.pth')

# Option 2: Create segmentation model with pretrained encoder
model = create_segmentation_model_with_pretrained_encoder(
    encoder_checkpoint_path='ssl_checkpoints/.../encoder_epoch_100.pth',
    num_classes=5,
    freeze_encoder=False,  # Set to True to freeze encoder weights
)
```

## Monitoring Training

View training progress with Tensorboard:

```bash
tensorboard --logdir ./ssl_checkpoints/ssl_simmim_20240101_120000/logs
```

## Tips

1. **Memory Management**: 3D volumes are memory-intensive. Start with `batch_size=1` and adjust based on your GPU memory.

2. **Mask Ratio**: Higher mask ratios (0.7-0.8) force the model to learn better representations but may be harder to train. Start with 0.6.

3. **Patch Size**: For MAE, smaller patches (8x8x8) provide more fine-grained learning but require more memory. Larger patches (32x32x32) are more memory-efficient.

4. **Target Size**: If your volumes are very large, consider resizing to a standard size (e.g., 128x128x128) for faster training.

5. **Data Augmentation**: The pipeline includes automatic augmentation during training. Adjust augmentation parameters in `dataloader_ssl.py` if needed.

## Model Architecture

All models use the UNet encoder from the base architecture:
- **Encoder**: 6-stage UNet encoder with features [32, 64, 128, 256, 320, 320]
- **Decoder**: UNet decoder that reconstructs the input volume (for MAE/SimMIM)
- **Masking**: Random masking of patches (MAE) or regions (SimMIM)
- **Rubik's Cube**: Divides volume into cube pieces (default 3x3x3 = 27 pieces, or 2x2x2 = 8 pieces), applies rotations, predicts rotation labels (24 classes per piece)

## Rubik's Cube SSL Details

The Rubik's cube SSL approach:

1. **Division**: Divides the 3D volume into cube pieces (default 3x3x3 = 27 pieces, or 2x2x2 = 8 pieces)
2. **Rotation**: Applies random 3D rotations to selected pieces (24 possible orientations per piece)
3. **Prediction**: Uses the encoder to extract features from each piece and predicts which rotation was applied
4. **Loss**: Cross-entropy loss for rotation classification (24 classes per piece)

This approach encourages the model to learn spatial relationships and orientation-invariant features, which is particularly useful for medical imaging where anatomical structures can appear in different orientations.

## Testing

Test the Rubik's cube implementation:

```bash
cd SSL_3D
python test_rubiks_cube.py
```

## Citation

If you use this code, please consider citing the original papers:
- MAE: "Masked Autoencoders Are Scalable Vision Learners" (He et al., 2021)
- SimMIM: "SimMIM: A Simple Framework for Masked Image Modeling" (Xie et al., 2021)
- Rubik's Cube SSL: Inspired by jigsaw puzzle and rotation prediction SSL methods

