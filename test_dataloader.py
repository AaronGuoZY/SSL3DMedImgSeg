"""
Test script for dataloader with images and labels directories.
Tests file matching where labels have "_0000" before .nii extension.
"""
import os
import sys
import tempfile
import shutil
import torch
import numpy as np
import nibabel as nib
from pathlib import Path
from glob import glob

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from dataloader_ssl import CT3DSSLDataset, create_ssl_dataloader


def create_dummy_nifti_file(filepath: str, shape: tuple = (64, 64, 64), dtype: np.dtype = np.float32):
    """Create a dummy nifti file for testing."""
    data = np.random.rand(*shape).astype(dtype)
    affine = np.eye(4)
    nii = nib.Nifti1Image(data, affine)
    nib.save(nii, filepath)


def setup_test_directories():
    """Create temporary directories with test nifti files."""
    temp_dir = tempfile.mkdtemp()
    images_dir = os.path.join(temp_dir, 'images')
    labels_dir = os.path.join(temp_dir, 'labels')
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    # Create test files with matching names
    test_files = [
        'case_001',
        'case_002',
        'case_003',
        'patient_001',
        'patient_002',
    ]
    
    for filename in test_files:
        # Create image file: case_001.nii.gz
        img_path = os.path.join(images_dir, f'{filename}.nii.gz')
        create_dummy_nifti_file(img_path, shape=(64, 64, 64))
        
        # Create label file: case_001_0000.nii.gz
        label_path = os.path.join(labels_dir, f'{filename}_0000.nii.gz')
        create_dummy_nifti_file(label_path, shape=(64, 64, 64), dtype=np.int32)
    
    # Also create some files with .nii extension (without .gz)
    img_path_nii = os.path.join(images_dir, 'case_004.nii')
    create_dummy_nifti_file(img_path_nii, shape=(64, 64, 64))
    
    label_path_nii = os.path.join(labels_dir, 'case_004_0000.nii')
    create_dummy_nifti_file(label_path_nii, shape=(64, 64, 64), dtype=np.int32)
    
    return temp_dir, images_dir, labels_dir


def test_file_matching(images_dir: str, labels_dir: str):
    """Test that files are correctly matched between images and labels directories."""
    print("Testing file matching logic...")
    
    # Get all image files
    image_files = []
    for ext in ['.nii.gz', '.nii']:
        pattern = os.path.join(images_dir, f'*{ext}')
        image_files.extend([os.path.basename(f) for f in glob(pattern)])
    
    # Remove extensions to get base names
    image_basenames = []
    for f in image_files:
        name = f.replace('.nii.gz', '').replace('.nii', '')
        image_basenames.append(name)
    
    print(f"Found {len(image_basenames)} image files: {image_basenames}")
    
    # Check that corresponding label files exist
    matched_pairs = []
    for img_basename in image_basenames:
        # Try to find matching label file with _0000 suffix
        label_found = False
        for ext in ['.nii.gz', '.nii']:
            label_path = os.path.join(labels_dir, f'{img_basename}_0000{ext}')
            if os.path.exists(label_path):
                matched_pairs.append((img_basename, f'{img_basename}_0000{ext}'))
                label_found = True
                break
        
        if not label_found:
            print(f"Warning: No matching label found for {img_basename}")
    
    print(f"Matched {len(matched_pairs)} image-label pairs:")
    for img_name, label_name in matched_pairs:
        print(f"  {img_name}.nii.gz <-> {label_name}")
    
    assert len(matched_pairs) == len(image_basenames), \
        f"Expected {len(image_basenames)} matches, found {len(matched_pairs)}"
    
    print("File matching test passed! ✓\n")
    return matched_pairs


def test_dataloader_with_images(images_dir: str):
    """Test dataloader with images directory only."""
    print("Testing dataloader with images directory...")
    
    dataset = CT3DSSLDataset(
        image_dir=images_dir,
        train_val_test_mode='train',
        normalize=True,
    )
    
    print(f"Dataset length: {len(dataset)}")
    assert len(dataset) > 0, "Dataset should not be empty"
    
    # Test loading a sample (no labels_dir, so should return just image)
    sample = dataset[0]
    print(f"Sample shape: {sample.shape}")
    assert isinstance(sample, torch.Tensor), "Sample should be a torch.Tensor"
    assert sample.dim() == 3, "Sample should be 3D [H, W, D]"
    
    # Test that values are normalized
    assert sample.min() >= 0.0 and sample.max() <= 1.0, \
        "Sample should be normalized to [0, 1]"
    
    print("Dataloader with images test passed! ✓\n")


def test_dataloader_with_labels(images_dir: str, labels_dir: str):
    """Test dataloader with both images and labels directories."""
    print("Testing dataloader with images and labels...")
    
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
    
    print(f"Image shape: {image.shape}, Label shape: {label.shape}")
    assert isinstance(image, torch.Tensor), "Image should be a torch.Tensor"
    assert isinstance(label, torch.Tensor), "Label should be a torch.Tensor"
    assert image.dim() == 3, "Image should be 3D [H, W, D]"
    assert label.dim() == 3, "Label should be 3D [H, W, D]"
    assert image.shape == label.shape, "Image and label shapes should match"
    
    # Test that image values are normalized
    assert image.min() >= 0.0 and image.max() <= 1.0, \
        "Image should be normalized to [0, 1]"
    
    # Test that label is integer type
    assert label.dtype == torch.int64, "Label should be int64"
    
    print("Dataloader with labels test passed! ✓\n")


def test_dataloader_file_loading(images_dir: str, labels_dir: str):
    """Test that dataloader can correctly identify and load files."""
    print("Testing dataloader file loading...")
    
    # Test with images and labels directories
    dataset = CT3DSSLDataset(
        image_dir=images_dir,
        labels_dir=labels_dir,
        train_val_test_mode='train',
        normalize=False,  # Don't normalize to check raw values
    )
    
    # Verify all expected files are loaded
    print(f"Dataset contains {len(dataset)} files")
    print(f"File list: {dataset.file_list[:3]}...")  # Show first 3
    
    # Test loading each file
    for i in range(min(3, len(dataset))):
        result = dataset[i]
        filename = dataset.file_list[i]
        
        # Should return tuple (image, label) when labels_dir is provided
        assert isinstance(result, tuple), "Should return tuple when labels_dir is provided"
        assert len(result) == 2, "Should return (image, label) tuple"
        image, label = result
        
        print(f"  File {i}: {filename} -> Image shape: {image.shape}, Label shape: {label.shape}")
        assert isinstance(image, torch.Tensor), "Image should be a torch.Tensor"
        assert isinstance(label, torch.Tensor), "Label should be a torch.Tensor"
        assert image.shape == label.shape, \
            f"Image and label shapes don't match for {filename}"
    
    print("Dataloader file loading test passed! ✓\n")


def test_dataloader_with_transforms(images_dir: str):
    """Test dataloader with data augmentation transforms."""
    print("Testing dataloader with transforms...")
    
    from dataloader_ssl import SSLDataAugmentation
    
    transform = SSLDataAugmentation(
        flip_prob=0.5,
        noise_std=0.01,
        brightness_range=(0.9, 1.1),
        contrast_range=(0.9, 1.1),
    )
    
    dataset = CT3DSSLDataset(
        image_dir=images_dir,
        train_val_test_mode='train',
        transform=transform,
        normalize=True,
    )
    
    # Load a sample (no labels_dir, so should return just image)
    sample = dataset[0]
    print(f"Transformed sample shape: {sample.shape}")
    assert isinstance(sample, torch.Tensor), "Sample should be a torch.Tensor"
    
    print("Dataloader with transforms test passed! ✓\n")


def test_dataloader_with_resize(images_dir: str):
    """Test dataloader with target size resizing."""
    print("Testing dataloader with resizing...")
    
    target_size = (32, 32, 32)
    dataset = CT3DSSLDataset(
        image_dir=images_dir,
        train_val_test_mode='train',
        normalize=True,
        target_size=target_size,
    )
    
    sample = dataset[0]
    print(f"Resized sample shape: {sample.shape}")
    assert sample.shape == target_size, \
        f"Sample should be resized to {target_size}, got {sample.shape}"
    
    print("Dataloader with resizing test passed! ✓\n")


def test_dataloader_creation(images_dir: str):
    """Test creating a DataLoader from the dataset."""
    print("Testing DataLoader creation...")
    
    # Test without augmentation to avoid transform issues
    dataloader = create_ssl_dataloader(
        image_dir=images_dir,
        mode='train',
        batch_size=2,
        num_workers=0,  # Use 0 workers for testing
        shuffle=False,
        normalize=True,
        use_augmentation=False,  # Disable augmentation for this test
    )
    
    # Test iterating through dataloader
    batch = next(iter(dataloader))
    # Without labels_dir, should return just images
    if isinstance(batch, tuple):
        batch_images, batch_labels = batch
        print(f"Batch images shape: {batch_images.shape}, Batch labels shape: {batch_labels.shape}")
        assert batch_images.dim() == 4, "Batch images should be 4D [B, H, W, D]"
        assert batch_labels.dim() == 4, "Batch labels should be 4D [B, H, W, D]"
        assert batch_images.shape[0] <= 2, "Batch size should be <= 2"
    else:
        print(f"Batch shape: {batch.shape}")
        assert batch.dim() == 4, "Batch should be 4D [B, H, W, D]"
        assert batch.shape[0] <= 2, "Batch size should be <= 2"
    
    print("DataLoader creation test passed! ✓\n")


def test_missing_label_files(images_dir: str, labels_dir: str):
    """Test behavior when some label files are missing."""
    print("Testing missing label files scenario...")
    
    # Create an image file without a corresponding label
    orphan_img_path = os.path.join(images_dir, 'orphan_case.nii.gz')
    create_dummy_nifti_file(orphan_img_path, shape=(64, 64, 64))
    
    # Test with labels_dir - should still work even if label is missing (creates dummy)
    dataset_with_labels = CT3DSSLDataset(
        image_dir=images_dir,
        labels_dir=labels_dir,
        train_val_test_mode='train',
    )
    
    # Find the orphan file in the dataset
    orphan_idx = None
    for i, filename in enumerate(dataset_with_labels.file_list):
        if 'orphan_case' in filename:
            orphan_idx = i
            break
    
    if orphan_idx is not None:
        # Should still be able to load (creates dummy label if missing)
        result = dataset_with_labels[orphan_idx]
        assert isinstance(result, tuple), "Should return tuple when labels_dir is provided"
        image, label = result
        assert isinstance(image, torch.Tensor), "Should load image"
        assert isinstance(label, torch.Tensor), "Should create dummy label if missing"
        print(f"Orphan image loaded successfully: image shape {image.shape}, label shape {label.shape}")
    
    # Test without labels_dir - should work fine
    dataset_no_labels = CT3DSSLDataset(
        image_dir=images_dir,
        train_val_test_mode='train',
    )
    
    if orphan_idx is not None:
        sample = dataset_no_labels[orphan_idx]
        assert isinstance(sample, torch.Tensor), "Should load image even without label"
        print(f"Orphan image loaded successfully (no labels): shape {sample.shape}")
    
    print("Missing label files test passed! ✓\n")


if __name__ == '__main__':
    print("=" * 60)
    print("Dataloader Test Suite")
    print("=" * 60)
    print()
    
    # Setup test directories
    temp_dir = None
    try:
        temp_dir, images_dir, labels_dir = setup_test_directories()
        print(f"Created test directories:")
        print(f"  Images: {images_dir}")
        print(f"  Labels: {labels_dir}")
        print()
        
        # Run tests
        test_file_matching(images_dir, labels_dir)
        test_dataloader_with_images(images_dir)
        test_dataloader_with_labels(images_dir, labels_dir)
        test_dataloader_file_loading(images_dir, labels_dir)
        test_dataloader_with_transforms(images_dir)
        test_dataloader_with_resize(images_dir)
        test_dataloader_creation(images_dir)
        test_missing_label_files(images_dir, labels_dir)
        
        print("=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    finally:
        # Cleanup
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"\nCleaned up temporary directory: {temp_dir}")

