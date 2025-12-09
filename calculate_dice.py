#!/usr/bin/env python3
"""
Simple Dice score calculator.
Takes two folders (predictions and ground truth) and calculates Dice scores.
"""

import numpy as np
import nibabel as nib
import os
import argparse
from glob import glob
from typing import Dict, List, Tuple
import json


def load_nifti(filepath: str) -> np.ndarray:
    """Load a NIfTI file and return the data array."""
    nii = nib.load(filepath)
    return nii.get_fdata().astype(np.int64)


def calculate_dice_score(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> Dict[int, float]:
    """
    Calculate Dice score for each class.
    
    Args:
        pred: Prediction mask
        gt: Ground truth mask
        num_classes: Number of classes
        
    Returns:
        Dictionary mapping class_id -> dice_score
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


def get_matching_files(pred_dir: str, gt_dir: str) -> List[Tuple[str, str]]:
    """
    Find matching prediction and ground truth files.
    
    Returns:
        List of (pred_path, gt_path) tuples
    """
    # Get all files from both directories
    pred_files = []
    for ext in ['.nii.gz', '.nii']:
        pattern = os.path.join(pred_dir, f'*{ext}')
        pred_files.extend(glob(pattern))
    pred_files = sorted(pred_files)
    
    gt_files = []
    for ext in ['.nii.gz', '.nii']:
        pattern = os.path.join(gt_dir, f'*{ext}')
        gt_files.extend(glob(pattern))
    gt_files = sorted(gt_files)
    
    # Create a mapping of basenames to full paths
    gt_dict = {}
    for gt_path in gt_files:
        basename = os.path.basename(gt_path)
        # Remove extension
        if basename.endswith('.nii.gz'):
            basename = basename[:-7]
        elif basename.endswith('.nii'):
            basename = basename[:-4]
        gt_dict[basename] = gt_path
    
    # Match prediction files to ground truth files
    matches = []
    for pred_path in pred_files:
        basename = os.path.basename(pred_path)
        # Remove extension
        if basename.endswith('.nii.gz'):
            basename = basename[:-7]
        elif basename.endswith('.nii'):
            basename = basename[:-4]
        
        # Remove _0000 suffix if present
        if basename.endswith('_0000'):
            basename = basename[:-5]
        
        if basename in gt_dict:
            matches.append((pred_path, gt_dict[basename]))
        else:
            print(f"Warning: No matching ground truth found for {os.path.basename(pred_path)}")
    
    return matches


def main():
    parser = argparse.ArgumentParser(
        description='Calculate Dice scores between predictions and ground truth',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Binary segmentation
  python calculate_dice.py --pred_dir predictions/predlabels --gt_dir labels --num_classes 1
  
  # Multi-class segmentation
  python calculate_dice.py --pred_dir predictions/predlabels --gt_dir labels --num_classes 2
  
  # Save results to JSON
  python calculate_dice.py --pred_dir predictions/predlabels --gt_dir labels --num_classes 2 --output results.json
        """
    )
    
    parser.add_argument('--pred_dir', type=str, required=True,
                        help='Directory containing prediction files')
    parser.add_argument('--gt_dir', type=str, required=True,
                        help='Directory containing ground truth label files')
    parser.add_argument('--num_classes', type=int, required=True,
                        help='Number of classes (1 for binary, >1 for multi-class)')
    parser.add_argument('--output', type=str, default=None,
                        help='Optional: JSON file to save detailed results')
    
    args = parser.parse_args()
    
    # Validate directories
    if not os.path.exists(args.pred_dir):
        print(f"Error: Prediction directory does not exist: {args.pred_dir}")
        return
    
    if not os.path.exists(args.gt_dir):
        print(f"Error: Ground truth directory does not exist: {args.gt_dir}")
        return
    
    # Find matching files
    print(f"Finding matching files...")
    matches = get_matching_files(args.pred_dir, args.gt_dir)
    
    if len(matches) == 0:
        print("Error: No matching files found!")
        return
    
    print(f"Found {len(matches)} matching file pairs\n")
    
    # Calculate Dice scores
    all_dice_scores = []
    failed_files = []
    
    print("Calculating Dice scores...")
    for pred_path, gt_path in matches:
        try:
            # Load files
            pred = load_nifti(pred_path)
            gt = load_nifti(gt_path)
            
            # Ensure same shape
            if pred.shape != gt.shape:
                print(f"Warning: Shape mismatch for {os.path.basename(pred_path)}: "
                      f"pred {pred.shape} vs gt {gt.shape}. Skipping.")
                failed_files.append(os.path.basename(pred_path))
                continue
            
            # Calculate Dice scores
            dice_scores = calculate_dice_score(pred, gt, args.num_classes)
            
            all_dice_scores.append({
                'filename': os.path.basename(pred_path),
                'dice_scores': dice_scores
            })
            
        except Exception as e:
            print(f"Error processing {os.path.basename(pred_path)}: {e}")
            failed_files.append(os.path.basename(pred_path))
    
    if len(all_dice_scores) == 0:
        print("Error: No valid Dice scores calculated!")
        return
    
    # Calculate statistics
    print(f"\n{'='*60}")
    print("DICE SCORE STATISTICS")
    print(f"{'='*60}")
    
    if args.num_classes == 1:
        # Binary segmentation
        dice_values = [s['dice_scores'][1] for s in all_dice_scores]
        mean_dice = np.mean(dice_values)
        std_dice = np.std(dice_values)
        
        print(f"\nForeground Dice Score:")
        print(f"  Mean: {mean_dice:.4f}")
        print(f"  Std:  {std_dice:.4f}")
        print(f"  Mean ± Std: {mean_dice:.4f} ± {std_dice:.4f}")
        
        statistics = {
            'foreground': {
                'mean': float(mean_dice),
                'std': float(std_dice)
            }
        }
    else:
        # Multi-class segmentation
        print(f"\nPer-Class Dice Scores:")
        class_stats = {}
        for class_id in range(args.num_classes):
            class_scores = [s['dice_scores'].get(class_id, 0.0) for s in all_dice_scores]
            mean_dice = np.mean(class_scores)
            std_dice = np.std(class_scores)
            class_stats[f'class_{class_id}'] = {
                'mean': float(mean_dice),
                'std': float(std_dice)
            }
            print(f"  Class {class_id}: {mean_dice:.4f} ± {std_dice:.4f}")
        
        # Overall average (mean of all class averages)
        class_means = [class_stats[f'class_{cid}']['mean'] for cid in range(args.num_classes)]
        overall_mean = np.mean(class_means)
        overall_std = np.std(class_means)
        print(f"\nOverall Average (mean of class averages):")
        print(f"  Mean: {overall_mean:.4f}")
        print(f"  Std:  {overall_std:.4f}")
        print(f"  Mean ± Std: {overall_mean:.4f} ± {overall_std:.4f}")
        
        # Foreground mean (exclude background class 0)
        if args.num_classes > 1:
            fg_means = [class_stats[f'class_{cid}']['mean'] for cid in range(1, args.num_classes)]
            fg_mean = np.mean(fg_means)
            fg_std = np.std(fg_means)
            print(f"\nForeground Mean (excluding background):")
            print(f"  Mean: {fg_mean:.4f}")
            print(f"  Std:  {fg_std:.4f}")
            print(f"  Mean ± Std: {fg_mean:.4f} ± {fg_std:.4f}")
        
        statistics = {
            'per_class': class_stats,
            'overall': {
                'mean': float(overall_mean),
                'std': float(overall_std)
            },
            'foreground': {
                'mean': float(fg_mean),
                'std': float(fg_std)
            } if args.num_classes > 1 else None
        }
    
    print(f"\n{'='*60}")
    print(f"Total files processed: {len(all_dice_scores)}")
    if len(failed_files) > 0:
        print(f"Failed files: {len(failed_files)}")
        for f in failed_files:
            print(f"  - {f}")
    
    # Save to JSON if requested
    if args.output:
        output_data = {
            'per_image_scores': all_dice_scores,
            'statistics': statistics,
            'num_files': len(all_dice_scores),
            'failed_files': failed_files
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")
    
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

