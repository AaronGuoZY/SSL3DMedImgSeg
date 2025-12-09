#!/usr/bin/env python3
"""
Inference script for fine-tuned UNet model.
Takes input images, generates predictions, and calculates dice scores.
"""

import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
import os
import argparse
import json
from tqdm import tqdm
from glob import glob
from typing import Optional, Tuple, Dict
import sys

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from model import UNet
from dataloader_ssl import CT3DSSLDataset


def load_model(checkpoint_path: str, num_classes: int, device: torch.device) -> torch.nn.Module:
    """Load the fine-tuned UNet model from checkpoint."""
    print(f"Loading model from: {checkpoint_path}")
    
    # Create model
    model = UNet(in_channels=1, out_channels=num_classes)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Load state dict
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


def preprocess_image(
    img: np.ndarray,
    clip_intensity: Optional[Tuple[float, float]] = None,
    normalize: bool = True,
    downsample_factor: float = 2.5,
    min_dim_after_downsample: int = 32
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """
    Preprocess image: clip, normalize, and downsample.
    Returns preprocessed tensor and original shape.
    """
    original_shape = img.shape
    H, W, D = original_shape
    
    # Clip intensity if specified
    if clip_intensity is not None:
        img = np.clip(img, clip_intensity[0], clip_intensity[1])
    
    # Normalize to [0, 1]
    if normalize:
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)
    
    # Check for NaN or Inf
    if np.isnan(img).any() or np.isinf(img).any():
        img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Convert to tensor
    img_tensor = torch.tensor(img, dtype=torch.float32)
    
    # Downsample
    H_new = int(H / downsample_factor)
    W_new = int(W / downsample_factor)
    D_new = int(D / downsample_factor)
    
    # Ensure minimum dimensions
    H_new = max(H_new, min_dim_after_downsample)
    W_new = max(W_new, min_dim_after_downsample)
    D_new = max(D_new, min_dim_after_downsample)
    
    downsampled_size = (H_new, W_new, D_new)
    if downsampled_size != (H, W, D):
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        img_tensor = F.interpolate(
            img_tensor,
            size=downsampled_size,
            mode='trilinear',
            align_corners=False
        )
        img_tensor = img_tensor.squeeze(0).squeeze(0)  # [H', W', D']
    
    return img_tensor, original_shape


def predict_image(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    device: torch.device,
    num_classes: int,
    original_shape: Tuple[int, int, int]
) -> np.ndarray:
    """
    Run inference on a single image.
    Returns prediction mask in original image shape.
    """
    # Add batch and channel dimensions: [H, W, D] -> [1, 1, H, W, D]
    img_batch = img_tensor.unsqueeze(0).unsqueeze(0).to(device)
    
    # Forward pass
    with torch.no_grad():
        outputs, encoded_features = model(img_batch)
        del encoded_features
    
    # Get predictions
    if num_classes == 1:
        # Binary segmentation: sigmoid + threshold
        pred_probs = torch.sigmoid(outputs.squeeze(1))  # [B, H, W, D]
        pred_mask = (pred_probs > 0.5).long()
    else:
        # Multi-class: argmax
        pred_mask = torch.argmax(outputs, dim=1)  # [B, H, W, D]
    
    # Upsample to original size
    pred_mask = pred_mask.squeeze(0)  # [H, W, D]
    if pred_mask.shape != original_shape:
        pred_mask = pred_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        pred_mask = F.interpolate(
            pred_mask.float(),
            size=original_shape,
            mode='nearest'
        )
        pred_mask = pred_mask.squeeze(0).squeeze(0)  # [H, W, D]
    
    # Convert to numpy
    pred_mask_np = pred_mask.cpu().numpy().astype(np.uint8)
    
    # Clean up
    del img_batch, outputs, pred_mask
    torch.cuda.empty_cache()
    
    return pred_mask_np


def calculate_dice_score(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> Dict[int, float]:
    """
    Calculate dice score for each class.
    Returns dictionary mapping class_id -> dice_score.
    """
    dice_scores = {}
    
    if num_classes == 1:
        # Binary segmentation: calculate dice for foreground (class 1)
        pred_binary = (pred > 0).astype(np.float32)
        gt_binary = (gt > 0).astype(np.float32)
        
        intersection = np.sum(pred_binary * gt_binary)
        union = np.sum(pred_binary) + np.sum(gt_binary)
        
        if union > 0:
            dice = 2.0 * intersection / union
        else:
            dice = 1.0 if intersection == 0 else 0.0
        
        dice_scores[1] = dice
    else:
        # Multi-class: calculate dice for each class
        for class_id in range(num_classes):
            pred_binary = (pred == class_id).astype(np.float32)
            gt_binary = (gt == class_id).astype(np.float32)
            
            intersection = np.sum(pred_binary * gt_binary)
            union = np.sum(pred_binary) + np.sum(gt_binary)
            
            if union > 0:
                dice = 2.0 * intersection / union
            else:
                dice = 1.0 if intersection == 0 else 0.0
            
            dice_scores[class_id] = dice
    
    return dice_scores


def save_prediction(
    pred_mask: np.ndarray,
    output_path: str,
    reference_nifti: Optional[nib.Nifti1Image] = None
):
    """Save prediction mask as NIfTI file."""
    if reference_nifti is not None:
        # Use same affine and header as reference image
        pred_nifti = nib.Nifti1Image(pred_mask, reference_nifti.affine, reference_nifti.header)
    else:
        # Create new NIfTI with identity affine
        pred_nifti = nib.Nifti1Image(pred_mask, np.eye(4))
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save
    nib.save(pred_nifti, output_path)


def get_image_files(image_dir: str) -> list:
    """Get all image files from directory."""
    files = []
    for ext in ['.nii.gz', '.nii']:
        pattern = os.path.join(image_dir, f'*{ext}')
        files.extend(glob(pattern))
    return sorted(files)


def get_label_path(image_path: str, labels_dir: Optional[str]) -> Optional[str]:
    """Get corresponding label path for an image."""
    if labels_dir is None:
        return None
    
    # Extract base filename (remove _0000 suffix and extension)
    basename = os.path.basename(image_path)
    if basename.endswith('.nii.gz'):
        basename = basename[:-7]  # Remove .nii.gz
    elif basename.endswith('.nii'):
        basename = basename[:-4]  # Remove .nii
    
    # Remove _0000 suffix if present
    if basename.endswith('_0000'):
        basename = basename[:-5]
    
    # Try to find label file
    for ext in ['.nii.gz', '.nii']:
        label_path = os.path.join(labels_dir, basename + ext)
        if os.path.exists(label_path):
            return label_path
    
    return None


def main():
    parser = argparse.ArgumentParser(description='Inference script for fine-tuned UNet')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to fine-tuned model checkpoint')
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Directory containing input images (with _0000 suffix)')
    parser.add_argument('--output_dir', type=str, default='predictions',
                        help='Directory to save predictions (default: predictions)')
    parser.add_argument('--labels_dir', type=str, default=None,
                        help='Directory containing ground truth labels (optional, for dice calculation)')
    parser.add_argument('--num_classes', type=int, required=True,
                        help='Number of classes (1 for binary, >1 for multi-class)')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID to use (default: 0)')
    parser.add_argument('--downsample_factor', type=float, default=2.5,
                        help='Downsampling factor (should match training, default: 2.5)')
    parser.add_argument('--clip_intensity', type=float, nargs=2, default=None,
                        help='Intensity clipping range [min, max] (optional)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for inference (default: 1)')
    
    args = parser.parse_args()
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu_id}')
        print(f"Using device: {device}")
        print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        device = torch.device('cpu')
        print(f"Using device: {device} (CUDA not available)")
    
    # Load model
    model = load_model(args.checkpoint_path, args.num_classes, device)
    
    # Get image files
    image_files = get_image_files(args.image_dir)
    print(f"\nFound {len(image_files)} images in {args.image_dir}")
    
    if len(image_files) == 0:
        print("ERROR: No image files found!")
        return
    
    # Create output directory
    pred_dir = os.path.join(args.output_dir, 'predlabels')
    os.makedirs(pred_dir, exist_ok=True)
    
    # Statistics
    all_dice_scores = []
    files_with_labels = 0
    files_without_labels = 0
    
    # Process each image
    print(f"\nRunning inference on {len(image_files)} images...")
    for img_path in tqdm(image_files, desc="Processing images"):
        # Load image
        try:
            nii_img = nib.load(img_path)
            img = nii_img.get_fdata().astype(np.float32)
        except Exception as e:
            print(f"\nError loading {img_path}: {e}")
            continue
        
        # Preprocess
        img_tensor, original_shape = preprocess_image(
            img,
            clip_intensity=tuple(args.clip_intensity) if args.clip_intensity else None,
            normalize=True,
            downsample_factor=args.downsample_factor
        )
        
        # Predict
        pred_mask = predict_image(
            model,
            img_tensor,
            device,
            args.num_classes,
            original_shape
        )
        
        # Get output filename (remove _0000 suffix and extension, add .nii.gz)
        basename = os.path.basename(img_path)
        if basename.endswith('.nii.gz'):
            basename = basename[:-7]
        elif basename.endswith('.nii'):
            basename = basename[:-4]
        
        # Remove _0000 suffix if present
        if basename.endswith('_0000'):
            basename = basename[:-5]
        
        # Save prediction
        output_path = os.path.join(pred_dir, basename + '.nii.gz')
        save_prediction(pred_mask, output_path, nii_img)
        
        # Calculate dice score if labels are available
        if args.labels_dir:
            label_path = get_label_path(img_path, args.labels_dir)
            if label_path and os.path.exists(label_path):
                try:
                    nii_label = nib.load(label_path)
                    gt_mask = nii_label.get_fdata().astype(np.int64)
                    
                    # Ensure same shape
                    if gt_mask.shape != pred_mask.shape:
                        # Resize prediction to match ground truth
                        pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float()  # [1, 1, H, W, D]
                        pred_resized = F.interpolate(
                            pred_tensor,
                            size=gt_mask.shape,
                            mode='nearest'
                        ).squeeze(0).squeeze(0).long().numpy().astype(np.uint8)
                        del pred_tensor
                    else:
                        pred_resized = pred_mask.astype(np.uint8)
                    
                    # Calculate dice scores
                    dice_scores = calculate_dice_score(pred_resized, gt_mask, args.num_classes)
                    all_dice_scores.append({
                        'filename': basename,
                        'dice_scores': dice_scores
                    })
                    files_with_labels += 1
                except Exception as e:
                    print(f"\nError loading/processing label for {basename}: {e}")
                    files_without_labels += 1
            else:
                files_without_labels += 1
    
    # Print summary
    print(f"\n{'='*60}")
    print("INFERENCE SUMMARY")
    print(f"{'='*60}")
    print(f"Total images processed: {len(image_files)}")
    print(f"Predictions saved to: {pred_dir}")
    print(f"Files with labels: {files_with_labels}")
    print(f"Files without labels: {files_without_labels}")
    
    # Print dice scores
    if len(all_dice_scores) > 0:
        print(f"\n{'='*60}")
        print("DICE SCORES")
        print(f"{'='*60}")
        
        # Calculate average dice per class
        if args.num_classes == 1:
            # Binary segmentation
            dice_values = [s['dice_scores'][1] for s in all_dice_scores]
            avg_dice = np.mean(dice_values)
            std_dice = np.std(dice_values)
            print(f"\nAverage Dice Score (Foreground): {avg_dice:.4f} ± {std_dice:.4f}")
            print(f"Standard Deviation: {std_dice:.4f}")
            print(f"\nPer-image Dice Scores:")
            for score_info in all_dice_scores:
                dice = score_info['dice_scores'][1]
                print(f"  {score_info['filename']}: {dice:.4f}")
        else:
            # Multi-class
            class_avg_dice = {}
            class_std_dice = {}
            for class_id in range(args.num_classes):
                class_scores = [s['dice_scores'].get(class_id, 0.0) for s in all_dice_scores]
                class_avg_dice[class_id] = np.mean(class_scores)
                class_std_dice[class_id] = np.std(class_scores)
                print(f"Average Dice Score (Class {class_id}): {class_avg_dice[class_id]:.4f} ± {class_std_dice[class_id]:.4f}")
            
            # Overall average (mean of all class averages)
            overall_avg = np.mean(list(class_avg_dice.values()))
            overall_std = np.std(list(class_avg_dice.values()))
            print(f"\nOverall Average Dice Score: {overall_avg:.4f} ± {overall_std:.4f}")
            
            # Also calculate mean Dice across all images (foreground classes only, excluding background)
            if args.num_classes > 1:
                foreground_dice_values = []
                for score_info in all_dice_scores:
                    # Get dice for all foreground classes (exclude class 0)
                    foreground_scores = [score_info['dice_scores'].get(cid, 0.0) 
                                       for cid in range(1, args.num_classes)]
                    if len(foreground_scores) > 0:
                        foreground_dice_values.append(np.mean(foreground_scores))
                
                if len(foreground_dice_values) > 0:
                    fg_avg = np.mean(foreground_dice_values)
                    fg_std = np.std(foreground_dice_values)
                    print(f"Foreground Mean Dice (across all images): {fg_avg:.4f} ± {fg_std:.4f}")
            
            print(f"\nPer-image Dice Scores:")
            for score_info in all_dice_scores:
                print(f"  {score_info['filename']}:")
                for class_id, dice in score_info['dice_scores'].items():
                    print(f"    Class {class_id}: {dice:.4f}")
        
        # Save dice scores to JSON (include statistics)
        dice_json_path = os.path.join(args.output_dir, 'dice_scores.json')
        output_data = {
            'per_image_scores': all_dice_scores,
            'statistics': {}
        }
        
        if args.num_classes == 1:
            dice_values = [s['dice_scores'][1] for s in all_dice_scores]
            output_data['statistics'] = {
                'foreground': {
                    'mean': float(np.mean(dice_values)),
                    'std': float(np.std(dice_values))
                }
            }
        else:
            # Multi-class statistics
            class_stats = {}
            for class_id in range(args.num_classes):
                class_scores = [s['dice_scores'].get(class_id, 0.0) for s in all_dice_scores]
                class_stats[f'class_{class_id}'] = {
                    'mean': float(np.mean(class_scores)),
                    'std': float(np.std(class_scores))
                }
            
            # Overall statistics
            class_means = [class_stats[f'class_{cid}']['mean'] for cid in range(args.num_classes)]
            output_data['statistics']['overall'] = {
                'mean': float(np.mean(class_means)),
                'std': float(np.std(class_means))
            }
            
            # Foreground statistics (exclude background class 0)
            if args.num_classes > 1:
                fg_means = [class_stats[f'class_{cid}']['mean'] for cid in range(1, args.num_classes)]
                output_data['statistics']['foreground'] = {
                    'mean': float(np.mean(fg_means)),
                    'std': float(np.std(fg_means))
                }
            
            output_data['statistics']['per_class'] = class_stats
        
        with open(dice_json_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nDice scores saved to: {dice_json_path}")
    
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

