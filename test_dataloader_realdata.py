import os
import sys
import tempfile
import shutil
import torch
import numpy as np
import nibabel as nib
from pathlib import Path
from glob import glob
import argparse

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from dataloader_ssl import CT3DSSLDataset, create_ssl_dataloader

def test_dataloader_with_realdata(images_dir: str, labels_dir: str):
    """Test dataloader with real data."""
    print("Testing dataloader with real data...")
    
    # Test with labels directory
    dataset = CT3DSSLDataset(
        image_dir=images_dir,
        labels_dir=labels_dir,
        train_val_test_mode='train',
        normalize=True,
    )
    
    print(f"Dataset length: {len(dataset)}")
    assert len(dataset) > 0, "Dataset should not be empty"
    
    # Test loading a sample - should return tuple (image, label)
    result = dataset[0]
    assert isinstance(result, tuple), "Should return tuple when labels_dir is provided"
    assert len(result) == 2, "Should return (image, label) tuple"
    image, label = result
    
    print(f"Image shape: {image.shape}")
    print(f"Label shape: {label.shape}")
    assert isinstance(image, torch.Tensor), "Image should be a torch.Tensor"
    assert isinstance(label, torch.Tensor), "Label should be a torch.Tensor"
    assert image.dim() == 3, "Image should be 3D [H, W, D]"
    assert label.dim() == 3, "Label should be 3D [H, W, D]"
    
    # Test that image values are normalized
    assert image.min() >= 0.0 and image.max() <= 1.0, \
        "Image should be normalized to [0, 1]"
    
    # Test that image and label shapes match
    assert image.shape == label.shape, \
        f"Image and label shapes should match: {image.shape} vs {label.shape}"
    
    print("Dataloader with real data test passed! ✓\n")
    print(f"Image shape: {image.shape}, Label shape: {label.shape}")


if __name__ == '__main__':
    # use two arguments
    parser = argparse.ArgumentParser(description='Test dataloader with real data')
    parser.add_argument('--images_dir', type=str, required=True, help='Path to the images directory', 
                        default='/data/nnUNet-data/nnUNet_raw/Dataset680_LiverTumor/imagesTr')
    parser.add_argument('--labels_dir', type=str, required=True, help='Path to the labels directory', 
                        default='/data/nnUNet-data/nnUNet_raw/Dataset680_LiverTumor/labelsTr')
    args = parser.parse_args()
    
    # test dataloader with real data
    test_dataloader_with_realdata(args.images_dir, args.labels_dir)
    