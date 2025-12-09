import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import numpy as np
from glob import glob
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F


class CT3DSSLDataset(Dataset):
    """
    Dataset for self-supervised learning on 3D CT images.
    Can load nifti files with or without segmentation masks.
    """
    def __init__(
        self,
        image_dir: str,
        labels_dir: Optional[str] = None,
        split_file: Optional[str] = None,
        train_val_test_mode: str = 'train',
        transform: Optional[callable] = None,
        normalize: bool = True,
        clip_intensity: Optional[Tuple[float, float]] = None,
        target_size: Optional[Tuple[int, int, int]] = None,
        test_with_shorter_data_length: bool = False,
    ):
        """
        Args:
            image_dir: Directory containing nifti files with "_0000" suffix
            labels_dir: Directory containing label files without "_0000" suffix (optional)
            split_file: JSON file with train/val/test splits (optional)
            train_val_test_mode: 'train', 'val', or 'test'
            transform: Optional transform function
            normalize: Whether to normalize to [0, 1]
            clip_intensity: Optional (min, max) values to clip intensities
            target_size: Optional target size (H, W, D) for resizing
            test_with_shorter_data_length: Use smaller dataset for testing
        """
        self.image_dir = image_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.normalize = normalize
        self.clip_intensity = clip_intensity
        self.target_size = target_size
        self.train_val_test_mode = train_val_test_mode
        
        # Validate image directory exists
        if not os.path.exists(self.image_dir):
            raise ValueError(
                f"Image directory does not exist: {self.image_dir}\n"
                f"Please check the path and try again."
            )
        
        if not os.path.isdir(self.image_dir):
            raise ValueError(
                f"Image directory is not a directory: {self.image_dir}\n"
                f"Please provide a valid directory path."
            )
        
        # Load file list
        if split_file and os.path.exists(split_file):
            with open(split_file, 'r') as f:
                split_data = json.load(f)
            
            # Handle both dictionary and list formats
            if isinstance(split_data, dict):
                # Dictionary format: {"train": [...], "val": [...], "test": [...]}
                if train_val_test_mode == 'train':
                    self.file_list = split_data.get('train', [])
                elif train_val_test_mode == 'val':
                    self.file_list = split_data.get('val', [])
                elif train_val_test_mode == 'test':
                    self.file_list = split_data.get('test', [])
                else:
                    raise ValueError(f"Invalid mode: {train_val_test_mode}")
            elif isinstance(split_data, list):
                # List format: assume it's a list of splits (each split is a dict with train/val/test)
                # Or it could be a simple list of filenames
                if len(split_data) > 0 and isinstance(split_data[0], dict):
                    # List of split dictionaries (nnUNet format)
                    # Use the first split by default, or you could specify which split to use
                    split_dict = split_data[0]  # Use first split
                    if train_val_test_mode == 'train':
                        self.file_list = split_dict.get('train', [])
                    elif train_val_test_mode == 'val':
                        self.file_list = split_dict.get('val', [])
                    elif train_val_test_mode == 'test':
                        self.file_list = split_dict.get('test', [])
                    else:
                        raise ValueError(f"Invalid mode: {train_val_test_mode}")
                else:
                    # Simple list of filenames - use for all modes
                    self.file_list = split_data
            else:
                raise ValueError(
                    f"Split file must be a dictionary or list, got {type(split_data)}. "
                    f"Expected format: {{\"train\": [...], \"val\": [...], \"test\": [...]}} "
                    f"or a list of split dictionaries."
                )
        else:
            # If no split file, use all files in directory
            self.file_list = self._get_all_files()
        
        if test_with_shorter_data_length:
            self.file_list = self.file_list[:min(10, len(self.file_list))]
        
        # Determine file extension first (needed for validation)
        # Try to find any nifti file to determine extension
        all_files_in_dir = os.listdir(self.image_dir)
        nii_files_in_dir = [f for f in all_files_in_dir if f.endswith('.nii') or f.endswith('.nii.gz')]
        if len(nii_files_in_dir) > 0:
            first_nii = nii_files_in_dir[0]
            if first_nii.endswith('.nii.gz'):
                self.img_extension = '.nii.gz'
            else:
                self.img_extension = '.nii'
        else:
            self.img_extension = '.nii.gz'  # default
        
        # Validate that files were found
        if len(self.file_list) == 0:
            # List what files are actually in the directory for debugging
            all_files = os.listdir(self.image_dir)
            nii_files = [f for f in all_files if f.endswith('.nii') or f.endswith('.nii.gz')]
            
            error_msg = (
                f"\n{'='*60}\n"
                f"ERROR: No nifti files found in image directory: {self.image_dir}\n"
                f"{'='*60}\n"
                f"Directory exists: {os.path.exists(self.image_dir)}\n"
                f"Total files in directory: {len(all_files)}\n"
            )
            if len(all_files) > 0:
                error_msg += f"Sample files in directory: {all_files[:10]}\n"
            if len(nii_files) > 0:
                error_msg += f"Found {len(nii_files)} .nii/.nii.gz files: {nii_files[:10]}\n"
            else:
                error_msg += (
                    f"No .nii or .nii.gz files found.\n"
                    f"Expected files with extensions: .nii or .nii.gz\n"
                )
            if split_file:
                error_msg += (
                    f"\nUsing split file: {split_file}\n"
                    f"Mode: {train_val_test_mode}\n"
                    f"Make sure the filenames in the split file match actual files in the directory.\n"
                    f"Filenames in split file should NOT include extensions (.nii or .nii.gz).\n"
                )
            error_msg += f"{'='*60}\n"
            raise ValueError(error_msg)
        
        # Validate that files from split file exist (if using split file)
        if split_file and len(self.file_list) > 0:
            missing_files = []
            for filename in self.file_list[:10]:  # Check first 10 files
                # Try both extensions
                found = False
                for ext in ['.nii.gz', '.nii']:
                    full_path = os.path.join(self.image_dir, filename + ext)
                    if os.path.exists(full_path):
                        found = True
                        break
                if not found:
                    missing_files.append(filename)
            if missing_files:
                print(f"Warning: {len(missing_files)} files from split file not found in directory.")
                print(f"Sample missing files: {missing_files[:3]}")
                print(f"Make sure filenames in split file match files in {self.image_dir}")
        
        print(f"SSL Dataset initialized: {train_val_test_mode} mode, {len(self.file_list)} files")
        if self.labels_dir:
            print(f"Labels directory: {self.labels_dir}")
            # Initialize tracking for missing labels
            self._warned_missing_labels = set()
            self._missing_label_files = []
    
    def _get_all_files(self) -> List[str]:
        """Get all nifti files in the directory."""
        files = []
        for ext in ['.nii.gz', '.nii']:
            pattern = os.path.join(self.image_dir, f'*{ext}')
            files.extend([os.path.basename(f) for f in glob(pattern)])
        # Remove extension for consistency
        files = [f.replace('.nii.gz', '').replace('.nii', '') for f in files]
        # Remove "_0000" suffix from image filenames (images have "_0000", but we store base name)
        files = [f.replace('_0000', '') if f.endswith('_0000') else f for f in files]
        return sorted(list(set(files)))
    
    def _get_full_path(self, filename: str, is_label: bool = False) -> str:
        """Get full path to file."""
        # For images, add "_0000" suffix before extension
        # Labels do not have "_0000" suffix
        if is_label:
            base_filename = filename
        else:
            base_filename = filename + "_0000"
        
        # Determine which directory to use
        target_dir = self.labels_dir if is_label else self.image_dir
        
        # Try with extension
        for ext in ['.nii.gz', '.nii']:
            path = os.path.join(target_dir, base_filename + ext)
            if os.path.exists(path):
                return path
        # If not found, return with default extension
        return os.path.join(target_dir, base_filename + self.img_extension)
    
    def __len__(self) -> int:
        return len(self.file_list)
    
    def print_missing_labels_summary(self):
        """Print a summary of all missing label files."""
        if hasattr(self, '_missing_label_files') and len(self._missing_label_files) > 0:
            print(f"\n{'='*80}")
            print(f"MISSING LABELS SUMMARY:")
            print(f"  Total files with missing labels: {len(self._missing_label_files)}")
            print(f"  Total files in dataset: {len(self.file_list)}")
            print(f"  Missing label percentage: {100.0 * len(self._missing_label_files) / len(self.file_list):.1f}%")
            print(f"\n  Missing label files:")
            for i, missing_info in enumerate(self._missing_label_files[:20]):  # Show first 20
                print(f"    {i+1}. Image: {missing_info['image_filename']}")
                print(f"       Expected: {os.path.basename(missing_info['expected_label_path'])}")
            if len(self._missing_label_files) > 20:
                print(f"    ... and {len(self._missing_label_files) - 20} more")
            print(f"{'='*80}\n")
    
    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Get a 3D CT volume and optionally its segmentation mask.
        
        Returns:
            If labels_dir is provided: (image, label) tuple
            Otherwise: image tensor
            Shapes: [H, W, D] or [C, H, W, D] if transform adds channel
        """
        filename = self.file_list[idx]
        img_path = self._get_full_path(filename, is_label=False)
        
        # Load image nifti file
        try:
            nii_img = nib.load(img_path)
            img = nii_img.get_fdata().astype(np.float32)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a dummy tensor if loading fails
            if self.target_size:
                img = np.zeros(self.target_size, dtype=np.float32)
            else:
                img = np.zeros((128, 128, 128), dtype=np.float32)
        
        # Clip intensity if specified
        if self.clip_intensity is not None:
            img = np.clip(img, self.clip_intensity[0], self.clip_intensity[1])
        
        # Normalize
        if self.normalize:
            img_min = img.min()
            img_max = img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            else:
                img = np.zeros_like(img)
        
        # Check for NaN or Inf values
        if np.isnan(img).any() or np.isinf(img).any():
            print(f"Warning: NaN or Inf detected in image {filename}, replacing with zeros")
            img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Convert to tensor
        img_tensor = torch.tensor(img, dtype=torch.float32)
        
        # Final check for NaN/Inf in tensor
        if torch.isnan(img_tensor).any() or torch.isinf(img_tensor).any():
            print(f"Warning: NaN or Inf detected in tensor for {filename}, replacing with zeros")
            img_tensor = torch.nan_to_num(img_tensor, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Load label if labels_dir is provided
        # IMPORTANT: If labels_dir is provided, we MUST always return labels (even if file doesn't exist)
        label_tensor = None
        if self.labels_dir:
            label_path = self._get_full_path(filename, is_label=True)
            label_loaded = False
            
            # Debug: Print what we're looking for
            if not hasattr(self, '_debug_printed'):
                print(f"\nDEBUG: Looking for label file")
                print(f"  Image filename (base): {filename}")
                print(f"  Expected label path: {label_path}")
                print(f"  Label path exists: {os.path.exists(label_path)}")
                self._debug_printed = True
            
            # Try to load the label file
            if os.path.exists(label_path):
                try:
                    nii_label = nib.load(label_path)
                    label = nii_label.get_fdata().astype(np.int64)
                    label_loaded = True
                    if not hasattr(self, '_debug_printed_loaded'):
                        print(f"  ✓ Successfully loaded label: {label_path}")
                        print(f"    Label shape: {label.shape}, range: [{label.min()}, {label.max()}]")
                        self._debug_printed_loaded = True
                except Exception as e:
                    print(f"Error loading {label_path}: {e}")
            
            # If label file doesn't exist or failed to load, create dummy label matching image shape
            if not label_loaded:
                # Track missing labels for detailed reporting
                if not hasattr(self, '_warned_missing_labels'):
                    self._warned_missing_labels = set()
                    self._missing_label_files = []  # Track all missing files for summary
                
                if filename not in self._warned_missing_labels:
                    self._missing_label_files.append({
                        'image_filename': filename,
                        'expected_label_path': label_path,
                        'image_path': img_path
                    })
                    print(f"\n{'='*80}")
                    print(f"MISSING LABEL FILE:")
                    print(f"  Image filename (base): {filename}")
                    print(f"  Image path: {img_path}")
                    print(f"  Expected label path: {label_path}")
                    print(f"  Label file exists: {os.path.exists(label_path)}")
                    
                    # Get all label files in directory
                    if os.path.exists(self.labels_dir):
                        label_dir_files = [f for f in os.listdir(self.labels_dir) if f.endswith(('.nii', '.nii.gz'))]
                        print(f"  Total label files in directory: {len(label_dir_files)}")
                        
                        # Try to find similar filenames
                        base_filename_no_ext = filename
                        similar_files = []
                        for label_file in label_dir_files:
                            label_base = label_file.replace('.nii.gz', '').replace('.nii', '')
                            if base_filename_no_ext in label_base or label_base in base_filename_no_ext:
                                similar_files.append(label_file)
                        
                        if similar_files:
                            print(f"  Similar label files found: {similar_files[:5]}")
                        else:
                            print(f"  No similar label files found")
                            if len(label_dir_files) > 0:
                                print(f"  Sample label files in directory: {label_dir_files[:5]}")
                    else:
                        print(f"  ERROR: Labels directory does not exist: {self.labels_dir}")
                    print(f"{'='*80}\n")
                    
                    self._warned_missing_labels.add(filename)
                
                # Create dummy label matching image shape
                if self.target_size:
                    label = np.zeros(self.target_size, dtype=np.int64)
                else:
                    label = np.zeros(img.shape, dtype=np.int64)
            
            # Always create label tensor if labels_dir is provided
            label_tensor = torch.tensor(label, dtype=torch.int64)
        
        # TEMPORARILY downsample all dimensions by a factor to save memory (for debugging)
        # Ensure minimum dimensions to avoid issues with max pooling (model has 5 pooling layers)
        # Each dimension needs to be at least 2^5 = 32 after downsampling
        MIN_DIM_AFTER_DOWNSAMPLE = 32
        DOWNSAMPLE_FACTOR = 2.5  # TEMPORARY: Use 2.2x downsampling for debugging
        
        if img_tensor.dim() == 3:
            H, W, D = img_tensor.shape
            # Downsample by DOWNSAMPLE_FACTOR (convert to int)
            H_new = int(H / DOWNSAMPLE_FACTOR)
            W_new = int(W / DOWNSAMPLE_FACTOR)
            D_new = int(D / DOWNSAMPLE_FACTOR)
            
            # Ensure minimum dimensions (pad if necessary, but this should be rare)
            if H_new < MIN_DIM_AFTER_DOWNSAMPLE:
                H_new = MIN_DIM_AFTER_DOWNSAMPLE
            if W_new < MIN_DIM_AFTER_DOWNSAMPLE:
                W_new = MIN_DIM_AFTER_DOWNSAMPLE
            if D_new < MIN_DIM_AFTER_DOWNSAMPLE:
                D_new = MIN_DIM_AFTER_DOWNSAMPLE
            
            downsampled_size = (H_new, W_new, D_new)
            if downsampled_size != (H, W, D):  # Only downsample if size would change
                img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                img_tensor = F.interpolate(
                    img_tensor,
                    size=downsampled_size,
                    mode='trilinear',
                    align_corners=False
                )
                img_tensor = img_tensor.squeeze(0).squeeze(0)  # [H', W', D']
            
            # Also downsample label if present
            if label_tensor is not None and label_tensor.dim() == 3:
                label_H, label_W, label_D = label_tensor.shape
                label_H_new = int(label_H / DOWNSAMPLE_FACTOR)
                label_W_new = int(label_W / DOWNSAMPLE_FACTOR)
                label_D_new = int(label_D / DOWNSAMPLE_FACTOR)
                
                # Ensure minimum dimensions
                if label_H_new < MIN_DIM_AFTER_DOWNSAMPLE:
                    label_H_new = MIN_DIM_AFTER_DOWNSAMPLE
                if label_W_new < MIN_DIM_AFTER_DOWNSAMPLE:
                    label_W_new = MIN_DIM_AFTER_DOWNSAMPLE
                if label_D_new < MIN_DIM_AFTER_DOWNSAMPLE:
                    label_D_new = MIN_DIM_AFTER_DOWNSAMPLE
                
                label_downsampled_size = (label_H_new, label_W_new, label_D_new)
                if label_downsampled_size != (label_H, label_W, label_D):
                    label_tensor = label_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                    label_tensor = F.interpolate(
                        label_tensor.float(),
                        size=label_downsampled_size,
                        mode='nearest',
                    )
                    label_tensor = label_tensor.squeeze(0).squeeze(0).long()  # [H', W', D']
        
        # Resize if target_size is specified (this will override the downsampling if target_size is set)
        if self.target_size is not None:
            if img_tensor.shape != self.target_size:
                # Add batch and channel dimensions for interpolation
                img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                img_tensor = F.interpolate(
                    img_tensor,
                    size=self.target_size,
                    mode='trilinear',
                    align_corners=False
                )
                img_tensor = img_tensor.squeeze(0).squeeze(0)  # [H, W, D]
            
            if label_tensor is not None and label_tensor.shape != self.target_size:
                # For labels, use nearest neighbor interpolation
                label_tensor = label_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                label_tensor = F.interpolate(
                    label_tensor.float(),
                    size=self.target_size,
                    mode='nearest',
                )
                label_tensor = label_tensor.squeeze(0).squeeze(0).long()  # [H, W, D]
        
        # Apply transform if provided (only to image, not label)
        if self.transform is not None:
            img_tensor = self.transform(img_tensor)
        
        # Return tuple if labels_dir is provided (always return labels in this case)
        # Otherwise return just image
        if self.labels_dir:
            # If labels_dir is provided, we should always have label_tensor
            # (either loaded or dummy zeros)
            if label_tensor is None:
                # Fallback: create zero label matching image shape
                if self.target_size:
                    label_tensor = torch.zeros(self.target_size, dtype=torch.int64)
                else:
                    label_tensor = torch.zeros_like(img_tensor, dtype=torch.int64)
            
            # Debug: Print return type for first few samples
            if not hasattr(self, '_return_debug_printed'):
                print(f"\nDEBUG: Returning tuple from __getitem__")
                print(f"  Image shape: {img_tensor.shape}")
                print(f"  Label shape: {label_tensor.shape}")
                print(f"  Label range: [{label_tensor.min().item()}, {label_tensor.max().item()}]")
                self._return_debug_printed = True
            
            return img_tensor, label_tensor
        else:
            # No labels_dir provided, return just image
            if not hasattr(self, '_return_debug_printed_no_labels'):
                print(f"\nDEBUG: labels_dir is None, returning only image")
                print(f"  Image shape: {img_tensor.shape}")
                self._return_debug_printed_no_labels = True
            return img_tensor


class SSLDataAugmentation:
    """
    Data augmentation for self-supervised learning.
    """
    def __init__(
        self,
        rotation_range: Tuple[float, float, float] = (0, 0, 0),
        flip_prob: float = 0.5,
        noise_std: float = 0.0,
        brightness_range: Tuple[float, float] = (0.9, 1.1),
        contrast_range: Tuple[float, float] = (0.9, 1.1),
    ):
        self.rotation_range = rotation_range
        self.flip_prob = flip_prob
        self.noise_std = noise_std
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply augmentations to 3D volume.
        
        Args:
            x: Input tensor [H, W, D] or [C, H, W, D]
            
        Returns:
            Augmented tensor
        """
        # Ensure we have channel dimension
        if x.dim() == 3:
            x = x.unsqueeze(0)  # [H, W, D] -> [C, H, W, D]
        
        # Random flipping
        # After unsqueeze, x is [C, H, W, D] (4D) if input was 3D, or already [C, H, W, D] if input was 4D
        # For 4D tensor [C, H, W, D]: dims 1, 2, 3 are H, W, D
        # For 5D tensor [B, C, H, W, D]: dims 2, 3, 4 are H, W, D
        if torch.rand(1) < self.flip_prob:
            dims = []
            if x.dim() == 4:
                # 4D tensor [C, H, W, D]
                if torch.rand(1) < 0.5:
                    dims.append(1)  # Flip along H
                if torch.rand(1) < 0.5:
                    dims.append(2)  # Flip along W
                if torch.rand(1) < 0.5:
                    dims.append(3)  # Flip along D
            elif x.dim() == 5:
                # 5D tensor [B, C, H, W, D]
                if torch.rand(1) < 0.5:
                    dims.append(2)  # Flip along H
                if torch.rand(1) < 0.5:
                    dims.append(3)  # Flip along W
                if torch.rand(1) < 0.5:
                    dims.append(4)  # Flip along D
            if dims:
                x = torch.flip(x, dims)
        
        # Add noise
        if self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        
        # Brightness adjustment
        if self.brightness_range[0] != 1.0 or self.brightness_range[1] != 1.0:
            brightness_factor = torch.empty(1).uniform_(
                self.brightness_range[0],
                self.brightness_range[1]
            )
            x = x * brightness_factor
        
        # Contrast adjustment
        if self.contrast_range[0] != 1.0 or self.contrast_range[1] != 1.0:
            contrast_factor = torch.empty(1).uniform_(
                self.contrast_range[0],
                self.contrast_range[1]
            )
            mean = x.mean()
            x = (x - mean) * contrast_factor + mean
        
        # Clamp to [0, 1]
        x = torch.clamp(x, 0, 1)
        
        return x.squeeze(0) if x.shape[0] == 1 else x


def custom_collate_fn(batch):
    """
    Custom collate function optimized for batch_size=1 to save VRAM.
    For batch_size=1, returns the single item directly without stacking.
    For batch_size>1, preserves tuples when shapes differ.
    """
    # Check if batch contains tuples (image, label) or just images
    if len(batch) == 0:
        return batch
    
    # For batch_size=1, return the single item directly (no stacking needed)
    if len(batch) == 1:
        return batch[0]  # Return the single (image, label) tuple directly
    
    # For batch_size > 1, handle normally
    # Handle case where batch might already be a tuple (from previous collation)
    if isinstance(batch, tuple) and len(batch) == 2:
        return batch
    
    # Handle case where batch items might be tuples that were already collated
    if len(batch) > 0 and isinstance(batch[0], tuple) and len(batch[0]) == 2:
        # Check if first element of tuple is a tensor (already batched) or still a single item
        if isinstance(batch[0][0], torch.Tensor) and batch[0][0].dim() >= 4:
            # Already batched - might be from multi-worker collation
            # Try to stack the already-batched items
            try:
                images = torch.cat([item[0] for item in batch], dim=0)
                labels = torch.cat([item[1] for item in batch], dim=0)
                return images, labels
            except:
                # If can't concatenate, return as list of tuples
                return [(item[0], item[1]) for item in batch]
    
    if isinstance(batch[0], tuple):
        # Batch contains tuples (image, label)
        images = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        
        # Try to stack images and labels if they have the same shape
        try:
            # Check if all images have the same shape
            first_img_shape = images[0].shape
            first_label_shape = labels[0].shape
            if all(img.shape == first_img_shape for img in images) and all(label.shape == first_label_shape for label in labels):
                # All same shape - can stack
                images = torch.stack(images)
                labels = torch.stack(labels)
                return images, labels
            else:
                # Different shapes - return list of tuples
                return [(img, label) for img, label in zip(images, labels)]
        except Exception as e:
            # If stacking fails, return list of tuples
            return [(img, label) for img, label in zip(images, labels)]
    else:
        # Batch contains only images (no labels)
        try:
            # Try to stack if shapes match
            first_shape = batch[0].shape
            if all(item.shape == first_shape for item in batch):
                return torch.stack(batch)
            else:
                return batch
        except Exception:
            return batch


def create_ssl_dataloader(
    image_dir: str,
    labels_dir: Optional[str] = None,
    split_file: Optional[str] = None,
    mode: str = 'train',
    batch_size: int = 1,
    num_workers: int = 4,
    shuffle: bool = True,
    normalize: bool = True,
    clip_intensity: Optional[Tuple[float, float]] = None,
    target_size: Optional[Tuple[int, int, int]] = None,
    use_augmentation: bool = True,
) -> DataLoader:
    """
    Create a DataLoader for SSL training.
    
    Args:
        image_dir: Directory containing nifti files with "_0000" suffix
        labels_dir: Directory containing label files without "_0000" suffix (optional)
        split_file: JSON file with train/val/test splits
        mode: 'train', 'val', or 'test'
        batch_size: Batch size
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data
        normalize: Whether to normalize images
        clip_intensity: Optional intensity clipping range
        target_size: Optional target size for resizing
        use_augmentation: Whether to use data augmentation (only for train)
        
    Returns:
        DataLoader instance
    """
    transform = None
    if use_augmentation and mode == 'train':
        transform = SSLDataAugmentation(
            flip_prob=0.5,
            noise_std=0.01,
            brightness_range=(0.9, 1.1),
            contrast_range=(0.9, 1.1),
        )
    
    dataset = CT3DSSLDataset(
        image_dir=image_dir,
        labels_dir=labels_dir,
        split_file=split_file,
        train_val_test_mode=mode,
        transform=transform,
        normalize=normalize,
        clip_intensity=clip_intensity,
        target_size=target_size,
    )
    
    # When using multiple workers with custom collate, we need to be careful
    # For now, always use num_workers=0 to avoid multi-worker collation issues
    # The custom collate function handles batching correctly with num_workers=0
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Always use 0 to avoid multi-worker collation issues
        pin_memory=True,
        collate_fn=custom_collate_fn,  # Use custom collate to preserve tuples
    )
    
    return dataloader

