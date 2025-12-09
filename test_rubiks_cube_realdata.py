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
import matplotlib.pyplot as plt

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from dataloader_ssl import CT3DSSLDataset, create_ssl_dataloader
from rubiks_cube_ssl import RubiksCube3D


def plot_slices(image: torch.Tensor, label: torch.Tensor, output_dir: str, prefix: str, cube_size: int = 3):
    """
    Plot slices from the middle of each dimension for visualization with grid lines.
    
    Args:
        image: Image tensor [H, W, D]
        label: Label tensor [H, W, D]
        output_dir: Directory to save plots
        prefix: Prefix for output filenames
        cube_size: Size of the cube (2 for 2x2x2, 3 for 3x3x3, etc.)
    """
    # Convert to numpy if needed
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    if isinstance(label, torch.Tensor):
        label = label.cpu().numpy()
    
    H, W, D = image.shape
    
    # Get middle slices
    mid_h = H // 2
    mid_w = W // 2
    mid_d = D // 2
    
    # Calculate grid line positions
    # Ensure dimensions are divisible by cube_size
    H_new = (H // cube_size) * cube_size
    W_new = (W // cube_size) * cube_size
    D_new = (D // cube_size) * cube_size
    
    h_step = H_new // cube_size
    w_step = W_new // cube_size
    d_step = D_new // cube_size
    
    # Calculate grid line positions
    h_grid_lines = [i * h_step for i in range(1, cube_size)]
    w_grid_lines = [i * w_step for i in range(1, cube_size)]
    d_grid_lines = [i * d_step for i in range(1, cube_size)]
    
    # Create figure with 3 rows (one for each slice) and 2 columns (image and label)
    fig, axes = plt.subplots(3, 2, figsize=(12, 18))
    
    # Helper function to draw grid lines
    def draw_grid_lines(ax, grid_lines_h, grid_lines_w, shape_h, shape_w):
        """Draw grid lines on an axis."""
        for line in grid_lines_h:
            if line < shape_h:
                ax.axhline(y=line, color='red', linewidth=1.5, alpha=0.7)
        for line in grid_lines_w:
            if line < shape_w:
                ax.axvline(x=line, color='red', linewidth=1.5, alpha=0.7)
    
    # H-slice (YZ plane) - shows W and D dimensions
    axes[0, 0].imshow(image[mid_h, :, :], cmap='gray')
    draw_grid_lines(axes[0, 0], w_grid_lines, d_grid_lines, W, D)
    axes[0, 0].set_title(f'{prefix} - H-slice (YZ plane) at H={mid_h}')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(label[mid_h, :, :], cmap='jet', vmin=0, vmax=label.max())
    draw_grid_lines(axes[0, 1], w_grid_lines, d_grid_lines, W, D)
    axes[0, 1].set_title(f'{prefix} - Label H-slice')
    axes[0, 1].axis('off')
    
    # W-slice (XZ plane) - shows H and D dimensions
    axes[1, 0].imshow(image[:, mid_w, :], cmap='gray')
    draw_grid_lines(axes[1, 0], h_grid_lines, d_grid_lines, H, D)
    axes[1, 0].set_title(f'{prefix} - W-slice (XZ plane) at W={mid_w}')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(label[:, mid_w, :], cmap='jet', vmin=0, vmax=label.max())
    draw_grid_lines(axes[1, 1], h_grid_lines, d_grid_lines, H, D)
    axes[1, 1].set_title(f'{prefix} - Label W-slice')
    axes[1, 1].axis('off')
    
    # D-slice (XY plane) - shows H and W dimensions
    axes[2, 0].imshow(image[:, :, mid_d], cmap='gray')
    draw_grid_lines(axes[2, 0], h_grid_lines, w_grid_lines, H, W)
    axes[2, 0].set_title(f'{prefix} - D-slice (XY plane) at D={mid_d}')
    axes[2, 0].axis('off')
    
    axes[2, 1].imshow(label[:, :, mid_d], cmap='jet', vmin=0, vmax=label.max())
    draw_grid_lines(axes[2, 1], h_grid_lines, w_grid_lines, H, W)
    axes[2, 1].set_title(f'{prefix} - Label D-slice')
    axes[2, 1].axis('off')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{prefix}_slices.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {output_path}")


def test_rubiks_cube_realdata(images_dir: str, labels_dir: str):
    """Test Rubik's cube SSL operations with real data."""
    print("Testing Rubik's cube SSL operations with real data...")
    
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
        
        
        
    # apply rubiks cube ssl
    cube_size = 3  # Can be changed to 2 for 2x2x2
    rubiks_cube = RubiksCube3D(cube_size=cube_size)
    rotated_image, rotations, permutation = rubiks_cube.apply_random_rotations(image, num_rotations=4)
    print(f"Applied rotations to {len([r for r in rotations if r != (0,0,0)])} pieces")
    print(f"Rotated image shape: {rotated_image.shape}")
    print(f"Sample rotations: {rotations[:4]}")
    print(f"Permutation (identity): {permutation[:4]}")
    
    # test that rotated image and label shapes match
    assert rotated_image.shape == label.shape, \
        f"Rotated image and label shapes should match: {rotated_image.shape} vs {label.shape}"
        
        
    # plot slices and output to output_figs folder (both original and rotated)
    output_figs_dir = os.path.join(current_dir, 'output_figs')
    os.makedirs(output_figs_dir, exist_ok=True)
    plot_slices(image, label, output_figs_dir, 'original', cube_size=cube_size)
    plot_slices(rotated_image, label, output_figs_dir, 'rotated', cube_size=cube_size)
    
    print("Rubik's cube SSL operations with real data test passed! ✓\n")
    print(f"Rotated image shape: {rotated_image.shape}, Label shape: {label.shape}")


if __name__ == '__main__':
    # use two arguments
    parser = argparse.ArgumentParser(description="Test Rubik's cube SSL operations with real data")
    parser.add_argument('--images_dir', type=str, required=True, help='Path to the images directory', 
                        default='/data/nnUNet-data/nnUNet_raw/Dataset680_LiverTumor/imagesTr')
    parser.add_argument('--labels_dir', type=str, required=True, help='Path to the labels directory', 
                        default='/data/nnUNet-data/nnUNet_raw/Dataset680_LiverTumor/labelsTr')
    args = parser.parse_args()
    
    # Run the test
    test_rubiks_cube_realdata(args.images_dir, args.labels_dir)