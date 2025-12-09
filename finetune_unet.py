import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import argparse
import json
from tqdm import tqdm
import numpy as np
from datetime import datetime
import sys
import matplotlib.pyplot as plt

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))
sys.path.append(current_dir)

from model import UNet, UNet_Encoder
from dataloader_ssl import create_ssl_dataloader


def compute_dice_loss(outputs, labels, do_bg=True, smooth=1e-5):
    """
    Compute Dice loss.
    
    Args:
        outputs: Model outputs [B, C, H, W, D] (logits, not softmax)
        labels: Ground truth labels [B, 1, H, W, D] or [B, H, W, D] (class indices)
        do_bg: If False, exclude background class (class 0) from Dice loss
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        Dice loss (scalar)
    """
    # Apply softmax to get probabilities
    probs = F.softmax(outputs, dim=1)  # [B, C, H, W, D]
    
    # Convert labels to one-hot encoding
    if labels.dim() == 5 and labels.shape[1] == 1:
        labels = labels.squeeze(1)  # [B, H, W, D]
    
    B, C, H, W, D = probs.shape
    labels_onehot = torch.zeros_like(probs)
    labels_long = labels.long()  # [B, H, W, D]
    labels_onehot.scatter_(1, labels_long.unsqueeze(1), 1)  # [B, C, H, W, D]
    
    # Exclude background if do_bg=False
    if not do_bg:
        probs = probs[:, 1:]  # [B, C-1, H, W, D]
        labels_onehot = labels_onehot[:, 1:]  # [B, C-1, H, W, D]
    
    # Compute Dice per class
    # Flatten spatial dimensions
    probs_flat = probs.contiguous().view(B, probs.shape[1], -1)  # [B, C, H*W*D]
    labels_flat = labels_onehot.contiguous().view(B, labels_onehot.shape[1], -1)  # [B, C, H*W*D]
    
    # Compute intersection and union
    intersection = (probs_flat * labels_flat).sum(dim=2)  # [B, C]
    union = probs_flat.sum(dim=2) + labels_flat.sum(dim=2)  # [B, C]
    
    # Dice coefficient per class
    dice = (2 * intersection + smooth) / (union + smooth)  # [B, C]
    
    # Average over batch and classes
    dice_loss = 1 - dice.mean()
    
    return dice_loss


def compute_dice_score(pred_labels, true_labels, num_classes, do_bg=True):
    """
    Compute Dice score for evaluation.
    
    Args:
        pred_labels: Predicted labels [B, H, W, D] (class indices)
        true_labels: Ground truth labels [B, H, W, D] (class indices)
        num_classes: Number of classes
        do_bg: If False, exclude background class (class 0) from Dice calculation
    
    Returns:
        Dictionary with Dice scores per class and mean Dice
    """
    dice_scores = {}
    
    # Compute Dice for each class
    for class_id in range(num_classes):
        if not do_bg and class_id == 0:
            continue  # Skip background
        
        pred_mask = (pred_labels == class_id).float()
        true_mask = (true_labels == class_id).float()
        
        intersection = (pred_mask * true_mask).sum()
        union = pred_mask.sum() + true_mask.sum()
        
        if union > 0:
            dice = 2 * intersection / union
        else:
            dice = 1.0 if intersection == 0 else 0.0
        
        dice_scores[class_id] = dice.item()
    
    # Compute mean Dice (foreground mean if do_bg=False)
    if do_bg:
        mean_dice = sum(dice_scores.values()) / len(dice_scores)
    else:
        # Foreground mean (exclude background)
        fg_scores = [v for k, v in dice_scores.items() if k != 0]
        mean_dice = sum(fg_scores) / len(fg_scores) if len(fg_scores) > 0 else 0.0
    
    dice_scores['mean'] = mean_dice
    if not do_bg:
        dice_scores['foreground_mean'] = mean_dice
    
    return dice_scores


def train_epoch(model, dataloader, optimizer, device, epoch, writer=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch_data in enumerate(pbar):
        # Debug: Print what we receive
        if batch_idx == 0 and epoch == 0:
            print(f"\nDEBUG train_epoch - batch {batch_idx}:")
            print(f"  batch_data type: {type(batch_data)}")
            print(f"  batch_data length: {len(batch_data) if hasattr(batch_data, '__len__') else 'N/A'}")
            if isinstance(batch_data, tuple):
                print(f"  batch_data is tuple with {len(batch_data)} elements")
                print(f"    images shape: {batch_data[0].shape if hasattr(batch_data[0], 'shape') else type(batch_data[0])}")
                print(f"    labels shape: {batch_data[1].shape if hasattr(batch_data[1], 'shape') else type(batch_data[1])}")
            elif isinstance(batch_data, list):
                print(f"  batch_data is list with {len(batch_data)} items")
                if len(batch_data) > 0:
                    print(f"    First item type: {type(batch_data[0])}")
                    if isinstance(batch_data[0], tuple):
                        print(f"    First item is tuple with {len(batch_data[0])} elements")
        
        # Handle different batch formats (optimized for batch_size=1):
        # For batch_size=1, batch_data is a tuple (image, label) with shapes [H, W, D]
        # For batch_size>1, batch_data is a tuple (images, labels) or list of tuples
        
        # For batch_size=1, handle single image-label pair directly (no batch dimension)
        if isinstance(batch_data, tuple) and len(batch_data) == 2:
            img, label = batch_data
            # Check if these are single tensors (batch_size=1) or batched tensors
            if img.dim() == 3:  # [H, W, D] - single image, batch_size=1
                # Add channel and batch dimensions: [H, W, D] -> [1, 1, H, W, D]
                img = img.unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)
                label = label.unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)
                
                # Clear cache after moving to device
                torch.cuda.empty_cache()
                
                # Forward pass
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                outputs, encoded_features = model(img)
                
                # Delete encoded_features immediately to save memory
                del encoded_features
                torch.cuda.empty_cache()
                
                # Resize output to match label size if they don't match
                label_spatial_shape = label.squeeze(1).shape[1:]  # [H, W, D]
                output_spatial_shape = outputs.shape[2:]  # [H, W, D]
                if output_spatial_shape != label_spatial_shape:
                    outputs = F.interpolate(
                        outputs, 
                        size=label_spatial_shape, 
                        mode='trilinear', 
                        align_corners=False
                    )
                
                # Compute loss (nnUNet style: Dice + CE)
                B, C, H, W, D = outputs.shape
                labels_flat = label.squeeze(1).contiguous().view(-1).long()
                
                # Handle binary segmentation (num_classes=1) vs multi-class
                if C == 1:
                    # Binary segmentation: BCE + Dice (with background)
                    outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1)
                    labels_flat_float = labels_flat.float()
                    ce_loss = nn.functional.binary_cross_entropy_with_logits(outputs_flat, labels_flat_float)
                    
                    # For binary, Dice includes background (do_bg=True)
                    dice_loss = compute_dice_loss(outputs, label, do_bg=True)
                    
                    # Combined loss (equal weights like nnUNet)
                    loss = ce_loss + dice_loss
                    del outputs_flat, labels_flat_float
                else:
                    # Multi-class: CE (all classes) + Dice (exclude background, do_bg=False)
                    outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1, C)
                    ce_loss = nn.functional.cross_entropy(outputs_flat, labels_flat)
                    
                    # Dice loss excluding background (nnUNet default for multi-class)
                    dice_loss = compute_dice_loss(outputs, label, do_bg=False)
                    
                    # Combined loss (equal weights like nnUNet)
                    loss = ce_loss + dice_loss
                    del outputs_flat
                
                # Delete outputs tensor to save memory
                del outputs
                
                # Check for NaN loss
                if torch.isnan(loss) or torch.isinf(loss):
                    del loss, labels_flat
                    torch.cuda.empty_cache()
                    continue
                
                # Backward pass
                loss.backward()
                del labels_flat
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                # Clear cache after optimizer step
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                
                # Update statistics
                loss_value = loss.item()
                del loss
                total_loss += loss_value
                num_batches += 1
                
                # Update progress bar
                pbar.set_postfix({'loss': loss_value})
                
                # Log to tensorboard
                if writer is not None and batch_idx % 10 == 0:
                    global_step = epoch * len(dataloader) + batch_idx
                    writer.add_scalar('Train/Loss', loss_value, global_step)
                
                # Skip the rest of the loop since we processed this batch
                continue
            else:
                # Batched tensors - fall through to original handling
                images, labels = batch_data
        elif isinstance(batch_data, tuple) and len(batch_data) == 2:
            # Tuple but not 3D - might be batched already
            images, labels = batch_data
        
        # Original handling for batch_size > 1 or other formats
        if isinstance(batch_data, list) and len(batch_data) > 0 and isinstance(batch_data[0], torch.Tensor):
            # List of tensors - might be broken collation. Try to pair them up.
            if len(batch_data) == 2 and batch_data[0].shape == batch_data[1].shape:
                # Could be (images, labels) that got broken into a list
                images, labels = batch_data[0], batch_data[1]
                # Check if second tensor looks like labels (integer type, small range)
                if labels.dtype in [torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8]:
                    # Likely labels
                    if batch_idx == 0 and epoch == 0:
                        print(f"  ⚠ Recovered labels from broken batch format")
                else:
                    # Might both be images, check if we can infer which is which
                    # For now, assume first is images, second is labels
                    pass
            else:
                # Can't recover, treat as no labels
                images = batch_data[0]
                labels = None
        elif isinstance(batch_data, tuple):
            images, labels = batch_data
        elif isinstance(batch_data, list) and len(batch_data) > 0:
            if isinstance(batch_data[0], tuple):
                # List of tuples - images have different shapes, process each separately
                for item_idx, (img, label) in enumerate(batch_data):
                    # Process single image-label pair
                    if img.dim() == 3:  # [H, W, D]
                        img = img.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                    img = img.to(device)
                    
                    if label.dim() == 3:  # [H, W, D]
                        label = label.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                    label = label.to(device)
                    
                    # Forward pass
                    optimizer.zero_grad()
                    outputs, encoded_features = model(img)
                    
                    # Compute loss
                    B, C, H, W, D = outputs.shape
                    labels_flat = label.squeeze(1).contiguous().view(-1).long()
                    
                    # Handle binary segmentation (num_classes=1) vs multi-class
                    if C == 1:
                        outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1)
                        labels_flat_float = labels_flat.float()
                        loss = nn.functional.binary_cross_entropy_with_logits(outputs_flat, labels_flat_float)
                    else:
                        outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1, C)
                        loss = nn.functional.cross_entropy(outputs_flat, labels_flat)
                    
                    # Check for NaN loss
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                    
                    # Backward pass
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    # Update statistics
                    total_loss += loss.item()
                    num_batches += 1
                    
                    # Update progress bar
                    pbar.set_postfix({'loss': loss.item()})
                    
                    # Log to tensorboard
                    if writer is not None and (batch_idx * len(batch_data) + item_idx) % 10 == 0:
                        global_step = epoch * len(dataloader) * len(batch_data) + batch_idx * len(batch_data) + item_idx
                        writer.add_scalar('Train/Loss', loss.item(), global_step)
                
                # Skip the rest of the loop for this batch since we processed it
                continue
            elif isinstance(batch_data[0], torch.Tensor):
                # List of tensors - might be broken collation from DataLoader
                # Try to recover: if we have 2 tensors with same shape, they might be (images, labels)
                if len(batch_data) == 2:
                    # Check if second tensor looks like labels (integer type, small value range)
                    if batch_data[1].dtype in [torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8]:
                        # Second tensor is likely labels
                        images, labels = batch_data[0], batch_data[1]
                        if batch_idx == 0 and epoch == 0:
                            print(f"  ⚠ Recovered labels from broken batch format (list of 2 tensors)")
                    elif batch_data[0].shape == batch_data[1].shape:
                        # Same shape, might be (images, labels) where labels are float
                        # Check value ranges to guess which is which
                        img1_range = batch_data[0].max() - batch_data[0].min()
                        img2_range = batch_data[1].max() - batch_data[1].min()
                        if img2_range < 10 and batch_data[1].max() <= 10:
                            # Second tensor has small range, likely labels
                            images, labels = batch_data[0], batch_data[1].long()
                            if batch_idx == 0 and epoch == 0:
                                print(f"  ⚠ Recovered labels from broken batch format (guessed from value range)")
                        else:
                            # Can't determine, treat as no labels
                            images = batch_data[0]
                            labels = None
                    else:
                        # Different shapes, can't recover
                        images = batch_data[0]
                        labels = None
                else:
                    # List of tensors with != 2 items, can't recover
                    images = batch_data[0]
                    labels = None
            else:
                # List of something else - no labels
                images = batch_data[0]
                labels = None
        else:
            images = batch_data
            labels = None
        
        if labels is None:
            if batch_idx == 0:
                print(f"Error: No labels found in batch {batch_idx}. Please check:")
                print("1. Labels directory is correctly specified")
                print("2. Label files exist and match image filenames")
                print("3. Label files are in the correct format (.nii or .nii.gz)")
            continue
        
        # Move to device
        # Ensure proper dimensions: need [B, C, H, W, D] for model
        if images.dim() == 3:  # [H, W, D] - single image, add batch and channel dims
            images = images.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        elif images.dim() == 4:  # [B, H, W, D] - add channel dim
            images = images.unsqueeze(1)  # [B, 1, H, W, D]
        # If already 5D [B, C, H, W, D], use as is
        images = images.to(device, non_blocking=True)
        
        if labels.dim() == 3:  # [H, W, D] - single label, add batch and channel dims
            labels = labels.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        elif labels.dim() == 4:  # [B, H, W, D] - add channel dim
            labels = labels.unsqueeze(1)  # [B, 1, H, W, D]
        # If already 5D [B, C, H, W, D], use as is
        labels = labels.to(device, non_blocking=True)
        
        # Clear cache after moving to device to free up CPU memory
        # Clear every batch to prevent OOM
        torch.cuda.empty_cache()
        
        # Debug: Print label statistics for first batch
        if batch_idx == 0 and epoch == 0:
            print(f"\nDEBUG - First batch:")
            print(f"  Images shape: {images.shape}, range: [{images.min().item():.4f}, {images.max().item():.4f}]")
            print(f"  Labels shape: {labels.shape}, range: [{labels.min().item()}, {labels.max().item()}]")
            print(f"  Labels unique values: {torch.unique(labels).tolist()}")
            print(f"  Labels dtype: {labels.dtype}")
        
        # Clear cache before forward pass to free up fragmented memory
        # Clear every batch for large images to prevent OOM
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # Ensure all operations complete before clearing
        
        # Forward pass
        optimizer.zero_grad()
        # Clear cache again right before forward pass
        torch.cuda.empty_cache()
        outputs, encoded_features = model(images)
        
        # Delete encoded_features immediately to save memory (not needed after decoder)
        del encoded_features
        torch.cuda.empty_cache()  # Clear cache after deleting large tensor
        
        # Resize output to match label size if they don't match
        # This can happen due to cropping/padding in the decoder
        label_spatial_shape = labels.squeeze(1).shape[1:]  # [H, W, D] (spatial dims only, no batch)
        output_spatial_shape = outputs.shape[2:]  # [H, W, D]
        if output_spatial_shape != label_spatial_shape:
            # Interpolate output to match label size (only spatial dimensions)
            outputs = F.interpolate(
                outputs, 
                size=label_spatial_shape, 
                mode='trilinear', 
                align_corners=False
            )
        
        # Debug: Print output statistics for first batch
        if batch_idx == 0 and epoch == 0:
            print(f"  Outputs shape: {outputs.shape}, range: [{outputs.min().item():.4f}, {outputs.max().item():.4f}]")
            print(f"  Outputs dtype: {outputs.dtype}")
            print(f"  Labels shape: {labels.squeeze(1).shape}")
        
        # Compute loss (nnUNet style: Dice + CE)
        # Reshape for loss computation: [B, C, H, W, D] -> [B*H*W*D, C] and [B, C, H, W, D] -> [B*H*W*D]
        B, C, H, W, D = outputs.shape
        labels_flat = labels.squeeze(1).contiguous().view(-1).long()
        
        # Handle binary segmentation (num_classes=1) vs multi-class
        if C == 1:
            # Binary segmentation: BCE + Dice (with background)
            outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1)
            labels_flat_float = labels_flat.float()
            ce_loss = nn.functional.binary_cross_entropy_with_logits(outputs_flat, labels_flat_float)
            dice_loss = compute_dice_loss(outputs, labels, do_bg=True)
            loss = ce_loss + dice_loss
            del outputs_flat, labels_flat_float
        else:
            # Multi-class: CE (all classes) + Dice (exclude background, do_bg=False)
            outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1, C)
            # Debug: Check label range for cross entropy
            if batch_idx == 0 and epoch == 0:
                print(f"  Labels flat range: [{labels_flat.min().item()}, {labels_flat.max().item()}]")
                print(f"  Num classes (C): {C}")
                print(f"  Outputs flat shape: {outputs_flat.shape}")
                if labels_flat.max().item() >= C:
                    print(f"  ERROR: Label value {labels_flat.max().item()} >= num_classes {C}!")
            ce_loss = nn.functional.cross_entropy(outputs_flat, labels_flat)
            dice_loss = compute_dice_loss(outputs, labels, do_bg=False)
            loss = ce_loss + dice_loss
            del outputs_flat
        
        # Delete outputs tensor to save memory
        del outputs
        
        # Debug: Print loss for first batch
        if batch_idx == 0 and epoch == 0:
            print(f"  Loss: {loss.item():.6f}")
            if loss.item() == 0.0:
                print(f"  WARNING: Loss is exactly 0.0!")
        
        # Check for NaN loss
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN/Inf loss detected at batch {batch_idx}, skipping")
            del loss, labels_flat
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
            continue
        
        # Check if loss is zero (might indicate a problem)
        if loss.item() == 0.0 and batch_idx < 3:
            print(f"Warning: Loss is 0.0 at batch {batch_idx}")
            print(f"  Labels unique: {torch.unique(labels_flat).tolist()}")
        
        # Backward pass
        loss.backward()
        
        # Delete labels_flat to save memory
        del labels_flat
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Clear cache after optimizer step to free up gradient memory
        torch.cuda.synchronize()  # Ensure optimizer step completes
        torch.cuda.empty_cache()
        
        # Update statistics
        loss_value = loss.item()
        del loss
        total_loss += loss_value
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': loss_value})
        
        # Log to tensorboard
        if writer is not None and batch_idx % 10 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('Train/Loss', loss_value, global_step)
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, dataloader, device, epoch, writer=None, num_classes=None):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    # Metrics for segmentation
    correct_pixels = 0
    total_pixels = 0
    
    # Track Dice scores per class
    dice_scores_per_class = {}  # {class_id: [list of dice scores]}
    for class_id in range(num_classes):
        dice_scores_per_class[class_id] = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Validation {epoch}")
        for batch_idx, batch_data in enumerate(pbar):
            # Debug: Print batch format for first batch
            if batch_idx == 0 and epoch == 0:
                print(f"\nDEBUG validate - batch {batch_idx}:")
                print(f"  batch_data type: {type(batch_data)}")
                if isinstance(batch_data, (list, tuple)):
                    print(f"  batch_data length: {len(batch_data)}")
                    if len(batch_data) > 0:
                        print(f"  First item type: {type(batch_data[0])}")
                        if len(batch_data) > 1:
                            print(f"  Second item type: {type(batch_data[1])}")
                            if isinstance(batch_data[1], torch.Tensor):
                                print(f"  Second item dtype: {batch_data[1].dtype}, shape: {batch_data[1].shape}")
            # Handle different batch formats (same as train_epoch)
            if isinstance(batch_data, tuple):
                images, labels = batch_data
            elif isinstance(batch_data, list) and len(batch_data) > 0:
                if isinstance(batch_data[0], tuple):
                    # List of tuples - images have different shapes, process each
                    for item_idx, (img, label) in enumerate(batch_data):
                        # Process single image-label pair
                        if img.dim() == 3:  # [H, W, D]
                            img = img.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                        img = img.to(device)
                        
                        if label.dim() == 3:  # [H, W, D]
                            label = label.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                        label = label.to(device)
                        
                        # Forward pass
                        outputs, encoded_features = model(img)
                        del encoded_features  # Delete to save memory
                        
                        # Resize output to match label size if they don't match
                        label_spatial_shape = label.squeeze(1).shape[1:]  # [H, W, D] (spatial dims only, no batch)
                        output_spatial_shape = outputs.shape[2:]  # [H, W, D]
                        if output_spatial_shape != label_spatial_shape:
                            outputs = F.interpolate(
                                outputs, 
                                size=label_spatial_shape, 
                                mode='trilinear', 
                                align_corners=False
                            )
                        
                        # Compute loss (nnUNet style: Dice + CE)
                        B, C, H, W, D = outputs.shape
                        labels_flat = label.squeeze(1).contiguous().view(-1).long()
                        
                        # Handle binary segmentation (num_classes=1) vs multi-class
                        if C == 1:
                            # Binary segmentation: BCE + Dice (with background)
                            outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1)
                            labels_flat_float = labels_flat.float()
                            ce_loss = nn.functional.binary_cross_entropy_with_logits(outputs_flat, labels_flat_float)
                            dice_loss = compute_dice_loss(outputs, label, do_bg=True)
                            loss = ce_loss + dice_loss
                            pred_labels = (torch.sigmoid(outputs.squeeze(1)) > 0.5).long()  # [B, H, W, D]
                            del outputs_flat, labels_flat_float
                        else:
                            # Multi-class: CE (all classes) + Dice (exclude background, do_bg=False)
                            outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1, C)
                            ce_loss = nn.functional.cross_entropy(outputs_flat, labels_flat)
                            dice_loss = compute_dice_loss(outputs, label, do_bg=False)
                            loss = ce_loss + dice_loss
                            pred_labels = torch.argmax(outputs, dim=1)  # [B, H, W, D]
                            del outputs_flat
                        
                        # Compute accuracy and Dice scores
                        label_squeezed = label.squeeze(1)
                        
                        # Accuracy: only count foreground pixels (exclude background class 0)
                        if C > 1:  # Multi-class: exclude background
                            foreground_mask = (label_squeezed != 0)
                            correct_pixels += ((pred_labels == label_squeezed) & foreground_mask).sum().item()
                            total_pixels += foreground_mask.sum().item()
                        else:  # Binary: count all pixels
                            correct_pixels += (pred_labels == label_squeezed).sum().item()
                            total_pixels += label.numel()
                        
                        # Compute Dice scores (foreground-only for multi-class, all for binary)
                        do_bg_dice = (C == 1)  # Include background for binary, exclude for multi-class
                        dice_scores = compute_dice_score(pred_labels, label_squeezed, C, do_bg=do_bg_dice)
                        
                        # Update statistics
                        loss_value = loss.item()
                        del loss, outputs, pred_labels, labels_flat, label_squeezed
                        total_loss += loss_value
                        num_batches += 1
                        
                        # Clear cache periodically
                        if item_idx % 5 == 0:
                            torch.cuda.empty_cache()
                    
                    # Skip the rest of the loop for this batch since we processed it
                    continue
                elif len(batch_data) == 2 and isinstance(batch_data[0], torch.Tensor) and isinstance(batch_data[1], torch.Tensor):
                    # List of 2 tensors: [images, labels] - this happens when custom_collate_fn stacks tensors
                    images, labels = batch_data[0], batch_data[1]
                else:
                    # List of tensors - try to recover labels
                    if len(batch_data) == 2:
                        # Check if second tensor looks like labels (integer type, small value range)
                        if isinstance(batch_data[1], torch.Tensor) and batch_data[1].dtype in [torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8]:
                            images, labels = batch_data[0], batch_data[1]
                        elif isinstance(batch_data[1], torch.Tensor) and batch_data[0].shape == batch_data[1].shape:
                            # Same shape, might be (images, labels) where labels are float
                            # Check value ranges to guess which is which
                            img1_range = batch_data[0].max() - batch_data[0].min()
                            img2_range = batch_data[1].max() - batch_data[1].min()
                            if img2_range < 10 and batch_data[1].max() <= 10:
                                # Second tensor has small range, likely labels
                                images, labels = batch_data[0], batch_data[1].long()
                            else:
                                images = batch_data[0]
                                labels = None
                        else:
                            images = batch_data[0]
                            labels = None
                    else:
                        # List of tensors - no labels
                        images = batch_data[0]
                        labels = None
            else:
                images = batch_data
                labels = None
            
            if labels is None:
                if batch_idx == 0:
                    print(f"\nWARNING: No labels found in validation batch {batch_idx}")
                    print(f"  batch_data type: {type(batch_data)}")
                    if isinstance(batch_data, list):
                        print(f"  batch_data length: {len(batch_data)}")
                        if len(batch_data) > 0:
                            print(f"  First item type: {type(batch_data[0])}")
                continue
            
            # Move to device and ensure correct dimensions
            # Model expects [B, C, H, W, D] format
            if images.dim() == 3:  # [H, W, D] - single image, batch_size=1
                images = images.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
            elif images.dim() == 4:  # [B, H, W, D]
                images = images.unsqueeze(1)  # [B, 1, H, W, D]
            # If already 5D [B, C, H, W, D], use as is
            images = images.to(device)
            
            if labels.dim() == 3:  # [H, W, D] - single label, batch_size=1
                labels = labels.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
            elif labels.dim() == 4:  # [B, H, W, D]
                labels = labels.unsqueeze(1)  # [B, 1, H, W, D]
            # If already 5D [B, C, H, W, D], use as is
            labels = labels.to(device)
            
            # Debug: Print shapes for first batch
            if batch_idx == 0 and epoch == 0:
                print(f"\nDEBUG - Validation batch processing:")
                print(f"  Images shape after dimension handling: {images.shape}")
                print(f"  Labels shape after dimension handling: {labels.shape}")
            
            # Forward pass
            outputs, encoded_features = model(images)
            del encoded_features  # Delete to save memory
            
            # Resize output to match label size if they don't match
            label_spatial_shape = labels.squeeze(1).shape[1:]  # [H, W, D] (spatial dims only, no batch)
            output_spatial_shape = outputs.shape[2:]  # [H, W, D]
            if output_spatial_shape != label_spatial_shape:
                outputs = F.interpolate(
                    outputs, 
                    size=label_spatial_shape, 
                    mode='trilinear', 
                    align_corners=False
                )
            
            # Compute loss (nnUNet style: Dice + CE)
            B, C, H, W, D = outputs.shape
            labels_flat = labels.squeeze(1).contiguous().view(-1).long()
            
            # Handle binary segmentation (num_classes=1) vs multi-class
            if C == 1:
                # Binary segmentation: BCE + Dice (with background)
                outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1)
                labels_flat_float = labels_flat.float()
                ce_loss = nn.functional.binary_cross_entropy_with_logits(outputs_flat, labels_flat_float)
                
                # For binary, Dice includes background (do_bg=True)
                dice_loss = compute_dice_loss(outputs, labels, do_bg=True)
                
                # Combined loss (equal weights like nnUNet)
                loss = ce_loss + dice_loss
                
                # For binary, predictions are sigmoid > 0.5
                pred_labels = (torch.sigmoid(outputs.squeeze(1)) > 0.5).long()  # [B, H, W, D]
                del outputs_flat, labels_flat_float
            else:
                # Multi-class: CE (all classes) + Dice (exclude background, do_bg=False)
                outputs_flat = outputs.permute(0, 2, 3, 4, 1).contiguous().view(-1, C)
                ce_loss = nn.functional.cross_entropy(outputs_flat, labels_flat)
                
                # Dice loss excluding background (nnUNet default for multi-class)
                dice_loss = compute_dice_loss(outputs, labels, do_bg=False)
                
                # Combined loss (equal weights like nnUNet)
                loss = ce_loss + dice_loss
                
                # For multi-class, predictions are argmax
                pred_labels = torch.argmax(outputs, dim=1)  # [B, H, W, D]
                del outputs_flat
            
            # Compute accuracy and Dice scores
            labels_squeezed = labels.squeeze(1)
            
            # Accuracy: only count foreground pixels (exclude background class 0)
            if C > 1:  # Multi-class: exclude background
                foreground_mask = (labels_squeezed != 0)
                correct_pixels += ((pred_labels == labels_squeezed) & foreground_mask).sum().item()
                total_pixels += foreground_mask.sum().item()
            else:  # Binary: count all pixels
                correct_pixels += (pred_labels == labels_squeezed).sum().item()
                total_pixels += labels.numel()
            
            # Compute Dice scores (foreground-only for multi-class, all for binary)
            do_bg_dice = (C == 1)  # Include background for binary, exclude for multi-class
            dice_scores = compute_dice_score(pred_labels, labels_squeezed, C, do_bg=do_bg_dice)
            
            # Accumulate Dice scores per class
            for class_id, dice_val in dice_scores.items():
                if class_id != 'mean' and class_id != 'foreground_mean':
                    dice_scores_per_class[class_id].append(dice_val)
            
            # Debug: Print accuracy for first batch (before deleting tensors)
            if batch_idx == 0 and epoch == 0:
                batch_acc = (pred_labels == labels_squeezed).sum().item() / labels.numel()
                print(f"\nDEBUG - Validation first batch:")
                print(f"  Pred labels range: [{pred_labels.min().item()}, {pred_labels.max().item()}]")
                print(f"  True labels range: [{labels_squeezed.min().item()}, {labels_squeezed.max().item()}]")
                print(f"  Correct pixels: {(pred_labels == labels_squeezed).sum().item()}")
                print(f"  Total pixels: {labels.numel()}")
                print(f"  Batch accuracy: {batch_acc:.4f}")
            
            # Log sample images to tensorboard (first batch only, before deleting tensors)
            if writer is not None and batch_idx == 0:
                # Log original, prediction, and ground truth
                B, C, H, W, D = images.shape
                mid_slice = D // 2
                
                orig_slice = images[0, 0, :, :, mid_slice].cpu().numpy()
                pred_slice = pred_labels[0, :, :, mid_slice].cpu().numpy()
                gt_slice = labels[0, 0, :, :, mid_slice].cpu().numpy()
                
                # Normalize for visualization
                orig_slice = (orig_slice - orig_slice.min()) / (orig_slice.max() - orig_slice.min() + 1e-8)
                pred_slice = pred_slice / (num_classes - 1) if num_classes > 1 else pred_slice
                gt_slice = gt_slice / (num_classes - 1) if num_classes > 1 else gt_slice
                
                writer.add_image('Val/Original', orig_slice, epoch, dataformats='HW')
                writer.add_image('Val/Prediction', pred_slice, epoch, dataformats='HW')
                writer.add_image('Val/GroundTruth', gt_slice, epoch, dataformats='HW')
            
            # Delete tensors to save memory (after TensorBoard logging)
            del outputs, pred_labels, labels_flat, labels_squeezed
            
            # Update statistics
            loss_value = loss.item()
            del loss
            total_loss += loss_value
            num_batches += 1
            
            # Clear cache periodically
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
            
            # Update progress bar
            pbar.set_postfix({'loss': loss_value})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    accuracy = correct_pixels / total_pixels if total_pixels > 0 else 0.0
    
    # Compute mean Dice scores per class
    mean_dice_per_class = {}
    for class_id, dice_list in dice_scores_per_class.items():
        if len(dice_list) > 0:
            mean_dice_per_class[class_id] = np.mean(dice_list)
        else:
            mean_dice_per_class[class_id] = 0.0
    
    # Compute foreground mean Dice (exclude background class 0)
    foreground_dice_scores = [v for k, v in mean_dice_per_class.items() if k != 0]
    foreground_mean_dice = np.mean(foreground_dice_scores) if len(foreground_dice_scores) > 0 else 0.0
    
    if writer is not None:
        writer.add_scalar('Val/Loss', avg_loss, epoch)
        writer.add_scalar('Val/Accuracy', accuracy, epoch)
        writer.add_scalar('Val/Dice_Foreground_Mean', foreground_mean_dice, epoch)
        for class_id, dice_val in mean_dice_per_class.items():
            writer.add_scalar(f'Val/Dice_Class_{class_id}', dice_val, epoch)
    
    return avg_loss, accuracy, foreground_mean_dice, mean_dice_per_class


def load_pretrained_encoder(model, pretrained_path, freeze_encoder=False):
    """Load pretrained encoder weights."""
    if not os.path.exists(pretrained_path):
        raise FileNotFoundError(f"Pretrained encoder weights not found: {pretrained_path}")
    
    print(f"Loading pretrained encoder weights from: {pretrained_path}")
    pretrained_state = torch.load(pretrained_path, map_location='cpu')
    
    # Load encoder weights
    model.encoder.load_state_dict(pretrained_state, strict=False)
    print("Pretrained encoder weights loaded successfully!")
    
    # Optionally freeze encoder
    if freeze_encoder:
        print("Freezing encoder weights...")
        for param in model.encoder.parameters():
            param.requires_grad = False
        model.encoder.eval()
    
    return model


def save_checkpoint(model, optimizer, epoch, metric_value, save_dir, is_best=False, metric_name='loss'):
    """Save model checkpoint.
    
    Args:
        metric_value: The metric value to save (loss or accuracy)
        metric_name: Name of the metric ('loss' or 'accuracy')
    """
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        metric_name: metric_value,
    }
    
    checkpoint_path = os.path.join(save_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    if is_best:
        best_path = os.path.join(save_dir, 'checkpoint_best.pth')
        torch.save(checkpoint, best_path)
        print(f"Saved best model checkpoint to {best_path} (best {metric_name}: {metric_value:.6f})")


def load_checkpoint(model, optimizer, checkpoint_path, device, metric_name='loss'):
    """Load model checkpoint.
    
    Args:
        metric_name: Name of the metric to load ('loss' or 'accuracy')
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    # Try to load the specified metric, fallback appropriately for backward compatibility
    if metric_name == 'accuracy':
        # For accuracy, default to 0.0 if not found (old checkpoints won't have this)
        best_metric = checkpoint.get('accuracy', 0.0)
    else:
        # For loss, default to inf if not found
        best_metric = checkpoint.get('loss', float('inf'))
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    if metric_name == 'accuracy' and 'accuracy' not in checkpoint:
        print(f"Note: Old checkpoint format detected (no accuracy metric). Starting with best_val_acc=0.0")
    return start_epoch, best_metric


def main(args):
    # Set CUDA memory allocation settings to reduce fragmentation
    if torch.cuda.is_available():
        # Set max_split_size_mb to reduce memory fragmentation
        # This helps when there's a lot of reserved but unallocated memory
        import os
        if 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
            # Use smaller chunk size to reduce fragmentation
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:256'
            print(f"Set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 to reduce fragmentation")
        
        # Clear cache at start to free up any residual memory
        torch.cuda.empty_cache()
        print(f"Initial GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, {torch.cuda.memory_reserved() / 1e9:.2f} GB reserved")
    
    # Set device - prioritize explicit GPU ID argument, then CUDA_VISIBLE_DEVICES
    if torch.cuda.is_available():
        if args.gpu_id is not None:
            # Use explicitly specified GPU ID
            if args.gpu_id >= torch.cuda.device_count():
                raise ValueError(f"GPU {args.gpu_id} not available. Only {torch.cuda.device_count()} GPU(s) available.")
            device = torch.device(f'cuda:{args.gpu_id}')
            torch.cuda.set_device(args.gpu_id)
            print(f"Using GPU {args.gpu_id} (explicitly specified via --gpu_id)")
        else:
            # Use CUDA_VISIBLE_DEVICES if set, otherwise use GPU 0
            if 'CUDA_VISIBLE_DEVICES' in os.environ:
                visible_gpus = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
                physical_gpu_id = visible_gpus[0] if len(visible_gpus) > 0 else '0'
                print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
                print(f"Using physical GPU {physical_gpu_id} (visible as cuda:0)")
                device = torch.device('cuda:0')
                torch.cuda.set_device(0)
            else:
                print(f"Using GPU 0 (no --gpu_id or CUDA_VISIBLE_DEVICES specified)")
                device = torch.device('cuda:0')
                torch.cuda.set_device(0)
        
        # Explicit verification that we're using the correct GPU
        current_gpu = torch.cuda.current_device()
        print(f"\n{'='*60}")
        print(f"GPU VERIFICATION:")
        print(f"{'='*60}")
        print(f"Device: {device}")
        print(f"Current GPU (PyTorch index): {current_gpu}")
        print(f"GPU Name: {torch.cuda.get_device_name(current_gpu)}")
        print(f"Number of available GPUs: {torch.cuda.device_count()}")
        
        # Get GPU properties
        gpu_props = torch.cuda.get_device_properties(current_gpu)
        print(f"GPU Memory: {gpu_props.total_memory / 1e9:.2f} GB")
        print(f"GPU UUID: {gpu_props.uuid if hasattr(gpu_props, 'uuid') else 'N/A'}")
        
        # Verify we're NOT using GPU 0 if GPU 1 was requested
        if args.gpu_id == 1:
            if current_gpu != 1:
                raise RuntimeError(f"ERROR: Requested GPU 1 but PyTorch is using GPU {current_gpu}!")
            print(f"✓ Verified: Using GPU 1 as requested")
        elif args.gpu_id == 0:
            if current_gpu != 0:
                raise RuntimeError(f"ERROR: Requested GPU 0 but PyTorch is using GPU {current_gpu}!")
            print(f"✓ Verified: Using GPU 0 as requested")
        
        # Check if GPU 0 is accessible (should fail if CUDA_VISIBLE_DEVICES=1 is set)
        if args.gpu_id == 1:
            try:
                # Try to access GPU 0 - this should fail if CUDA_VISIBLE_DEVICES=1
                test_tensor_gpu0 = torch.zeros(1).cuda(0)
                print(f"⚠ WARNING: GPU 0 is still accessible! CUDA_VISIBLE_DEVICES may not be working correctly.")
                del test_tensor_gpu0
                torch.cuda.empty_cache()
            except RuntimeError as e:
                print(f"✓ Verified: GPU 0 is not accessible (CUDA_VISIBLE_DEVICES working correctly)")
        
        # Set default device explicitly
        torch.cuda.set_device(current_gpu)
        print(f"✓ Default CUDA device set to: {torch.cuda.current_device()}")
        print(f"{'='*60}\n")
    else:
        device = torch.device('cpu')
        print(f"Using device: {device} (CUDA not available)")
    
    # Extract dataset name from image_dir (directory before imagesTr)
    dataset_name = None
    if 'imagesTr' in args.image_dir:
        # Get the parent directory of imagesTr
        parts = args.image_dir.split(os.sep)
        if 'imagesTr' in parts:
            idx = parts.index('imagesTr')
            if idx > 0:
                dataset_name = parts[idx - 1]
    elif 'imagesTs' in args.image_dir:
        parts = args.image_dir.split(os.sep)
        if 'imagesTs' in parts:
            idx = parts.index('imagesTs')
            if idx > 0:
                dataset_name = parts[idx - 1]
    
    if dataset_name:
        print(f"Detected dataset name: {dataset_name}")
    else:
        print("Warning: Could not extract dataset name from image_dir")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if dataset_name:
        exp_name = f"finetune_unet_{dataset_name}_{timestamp}"
    else:
        exp_name = f"finetune_unet_{timestamp}"
    save_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Save config
    config_path = os.path.join(save_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Create tensorboard writer
    log_dir = os.path.join(save_dir, 'logs')
    writer = SummaryWriter(log_dir)
    
    # Validate image directory
    if not os.path.exists(args.image_dir):
        raise ValueError(f"Image directory does not exist: {args.image_dir}")
    
    if not os.path.exists(args.labels_dir):
        raise ValueError(f"Labels directory does not exist: {args.labels_dir}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    print(f"Image directory: {args.image_dir}")
    print(f"Labels directory: {args.labels_dir}")
    
    # Verify labels directory exists and has files
    if args.labels_dir and os.path.exists(args.labels_dir):
        label_files = [f for f in os.listdir(args.labels_dir) if f.endswith(('.nii', '.nii.gz'))]
        print(f"Found {len(label_files)} label files in labels directory")
        if len(label_files) > 0:
            print(f"Sample label files: {label_files[:3]}")
    else:
        print(f"Warning: Labels directory does not exist or is empty: {args.labels_dir}")
    
    train_loader = create_ssl_dataloader(
        image_dir=args.image_dir,
        labels_dir=args.labels_dir,
        split_file=args.split_file,
        mode='train',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        normalize=True,
        clip_intensity=args.clip_intensity,
        target_size=args.target_size,
        use_augmentation=args.use_augmentation,
    )
    
    # Test if labels are being loaded
    print("\nTesting dataloader...")
    print(f"Dataset type: {type(train_loader.dataset)}")
    print(f"Dataset has labels_dir: {hasattr(train_loader.dataset, 'labels_dir') and train_loader.dataset.labels_dir is not None}")
    if hasattr(train_loader.dataset, 'labels_dir'):
        print(f"Labels directory: {train_loader.dataset.labels_dir}")
    
    try:
        # First, check the dataset directly for missing labels
        print("\nChecking first few samples directly from dataset...")
        for i in range(min(5, len(train_loader.dataset))):
            result = train_loader.dataset[i]
            print(f"  Sample {i}: type={type(result)}, is_tuple={isinstance(result, tuple)}")
            if isinstance(result, tuple):
                img, label = result
                print(f"    Image shape: {img.shape}, Label shape: {label.shape}")
                print(f"    Label range: [{label.min().item()}, {label.max().item()}]")
            else:
                print(f"    Only image returned, shape: {result.shape}")
                print(f"    ⚠ PROBLEM: Dataset returned only image, not tuple!")
        
        # Print summary of missing labels
        if hasattr(train_loader.dataset, 'print_missing_labels_summary'):
            train_loader.dataset.print_missing_labels_summary()
        
        # Now test the dataloader batch
        print("\nTesting dataloader batch...")
        test_batch = next(iter(train_loader))
        print(f"Batch type: {type(test_batch)}")
        print(f"Batch length: {len(test_batch) if hasattr(test_batch, '__len__') else 'N/A'}")
        
        if isinstance(test_batch, tuple):
            # Standard case: DataLoader collated into tuple of batched tensors
            test_images, test_labels = test_batch
            print(f"\n✓ Labels found in batch (tuple format)!")
            print(f"  Image shape: {test_images.shape}, Label shape: {test_labels.shape}")
            print(f"  Label value range: [{test_labels.min().item()}, {test_labels.max().item()}]")
            print(f"  Label unique values: {torch.unique(test_labels).tolist()}")
            
            # Check if labels are all zeros (which might indicate missing labels)
            if test_labels.max().item() == 0:
                print(f"  ⚠ WARNING: All labels are zero! This might indicate missing label files.")
        elif isinstance(test_batch, list):
            # DataLoader returned a list (might be list of tuples or list of tensors)
            print(f"  Batch is a list with {len(test_batch)} items")
            if len(test_batch) > 0:
                print(f"  First item type: {type(test_batch[0])}")
                if isinstance(test_batch[0], tuple):
                    # List of tuples - DataLoader couldn't batch due to different shapes
                    print(f"  ⚠ WARNING: DataLoader returned list of tuples (likely due to different image shapes)")
                    print(f"  This means images have different sizes and couldn't be batched.")
                    test_images, test_labels = test_batch[0]
                    print(f"  First sample - Image shape: {test_images.shape}, Label shape: {test_labels.shape}")
                    print(f"  Label value range: [{test_labels.min().item()}, {test_labels.max().item()}]")
                    print(f"  ⚠ You may need to use a custom collate function or set target_size to fix image sizes")
                elif isinstance(test_batch[0], torch.Tensor):
                    # List of tensors - only images, no labels
                    print(f"\n✗ No labels found! Only images returned.")
                    print(f"  Image shape: {test_batch[0].shape}")
                    print("Please check:")
                    print("1. Labels directory path is correct")
                    print("2. Label files exist and match image filenames (without '_0000' suffix)")
                    print("3. Label files are in .nii or .nii.gz format")
                else:
                    print(f"  Unexpected item type: {type(test_batch[0])}")
        elif isinstance(test_batch, torch.Tensor):
            # Only a single tensor - no labels
            shape_info = test_batch.shape
            print(f"\n✗ No labels found! Only images returned. {shape_info}")
            print("Please check:")
            print("1. Labels directory path is correct")
            print("2. Label files exist and match image filenames (without '_0000' suffix)")
            print("3. Label files are in .nii or .nii.gz format")
        else:
            shape_info = test_batch.shape if hasattr(test_batch, 'shape') else f"Type: {type(test_batch)}"
            print(f"\n✗ Unexpected batch type: {shape_info}")
    except Exception as e:
        print(f"Error testing dataloader: {e}")
        import traceback
        traceback.print_exc()
    
    val_loader = create_ssl_dataloader(
        image_dir=args.image_dir,
        labels_dir=args.labels_dir,
        split_file=args.split_file,
        mode='val',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        normalize=True,
        clip_intensity=args.clip_intensity,
        target_size=args.target_size,
        use_augmentation=False,
    )
    
    # Create model
    if args.num_classes == 1:
        print(f"Creating UNet model for binary segmentation (single channel output)...")
        print("Note: For standard binary segmentation, consider using --num_classes 2 instead")
    else:
        print(f"Creating UNet model with {args.num_classes} output classes...")
    model = UNet(in_channels=1, out_channels=args.num_classes)
    model = model.to(device)
    
    # Load pretrained encoder weights
    if args.pretrained_encoder_path:
        model = load_pretrained_encoder(
            model, 
            args.pretrained_encoder_path, 
            freeze_encoder=args.freeze_encoder
        )
        model = model.to(device)
    
    # Create optimizer
    # Use different learning rates for encoder and decoder if encoder is not frozen
    if args.freeze_encoder:
        optimizer = optim.AdamW(
            model.decoder.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    else:
        # Use lower learning rate for encoder, higher for decoder
        optimizer = optim.AdamW([
            {'params': model.encoder.parameters(), 'lr': args.learning_rate * args.encoder_lr_ratio},
            {'params': model.decoder.parameters(), 'lr': args.learning_rate}
        ], weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.01,
    )
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_val_acc = 0.0  # Track best validation accuracy (running average)
    if args.resume:
        checkpoint_path = os.path.join(args.resume, 'checkpoint_latest.pth')
        start_epoch, best_val_acc = load_checkpoint(model, optimizer, checkpoint_path, device, metric_name='accuracy')
    
    # Initialize loss tracking for plotting
    train_loss_history = []
    val_loss_history = []
    val_acc_history = []
    val_dice_fg_history = []  # Foreground mean Dice history
    val_acc_avg_window = 5  # Window size for running average of validation accuracy
    running_avg_acc_history = []
    highest_acc = False
    highest_acc_history = []
    highest_running_avg_acc = 0.0
    
    # Create loss_history directory
    loss_history_dir = os.path.join(save_dir, 'loss_history')
    os.makedirs(loss_history_dir, exist_ok=True)
    loss_plot_path = os.path.join(loss_history_dir, 'loss_history.png')
    
    # Training loop
    print("Starting fine-tuning...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch, writer)
        print(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        val_loss, val_acc, val_dice_fg, val_dice_per_class = validate(model, val_loader, device, epoch, writer, args.num_classes)
        print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}, Val Dice (FG): {val_dice_fg:.4f}")
        if args.num_classes > 1:
            for class_id, dice_val in val_dice_per_class.items():
                if class_id != 0:  # Skip background
                    print(f"  Class {class_id} Dice: {dice_val:.4f}")
        
        # Track loss history
        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)
        val_dice_fg_history.append(val_dice_fg)
        
        # Calculate running average of validation accuracy
        running_avg_acc = float(np.mean(val_acc_history[-val_acc_avg_window:]))
        running_avg_acc_history.append(running_avg_acc)
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        if isinstance(current_lr, list):
            current_lr = current_lr[0]
        writer.add_scalar('Train/LearningRate', current_lr, epoch)
        
        # Save checkpoint based on highest validation accuracy (running average)
        is_best = running_avg_acc > best_val_acc and len(val_acc_history) >= val_acc_avg_window
        if is_best:
            best_val_acc = running_avg_acc
            print(f"Best model (running avg accuracy) at epoch {epoch+1}: {running_avg_acc:.6f}")
        
        # Check if running average is best (for plotting)
        if running_avg_acc > highest_running_avg_acc and len(val_acc_history) >= val_acc_avg_window:
            highest_running_avg_acc = running_avg_acc
            highest_acc = True
        else:
            highest_acc = False
        
        save_checkpoint(model, optimizer, epoch, running_avg_acc, save_dir, is_best, metric_name='accuracy')
        
        # Plot and save loss curves
        plt.figure(figsize=(12, 5))
        
        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(train_loss_history, label='Train Loss', color="blue")
        plt.plot(val_loss_history, linestyle='--', label='Validation Loss', color="orange")
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.legend()
        plt.title('Loss Curves')
        
        # Accuracy plot
        plt.subplot(1, 2, 2)
        plt.plot(val_acc_history, label='Validation Accuracy', color="green")
        plt.plot(running_avg_acc_history, label='Val Acc [Running Avg]', color="purple", linestyle='--')
        plt.xlabel('epoch')
        plt.ylabel('accuracy')
        plt.legend()
        plt.title('Validation Accuracy')
        
        # Mark best model with red star (based on running average accuracy)
        if highest_acc:
            highest_acc_history.append(True)
        else:
            highest_acc_history.append(False)
        
        for i in range(len(highest_acc_history)):
            if highest_acc_history[i] and i < len(running_avg_acc_history):
                plt.plot(i, running_avg_acc_history[i], 'r*', markersize=15)
        
        plt.tight_layout()
        plt.savefig(loss_plot_path)
        plt.close()
    
    print(f"\nFine-tuning completed! Best validation accuracy (running avg): {best_val_acc:.6f}")
    print(f"Results saved to: {save_dir}")
    
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tune UNet with pretrained encoder')
    
    # Data arguments
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Directory containing nifti image files')
    parser.add_argument('--labels_dir', type=str, required=True,
                        help='Directory containing nifti label files')
    parser.add_argument('--split_file', type=str, default=None,
                        help='JSON file with train/val/test splits')
    parser.add_argument('--output_dir', type=str, default='./finetune_checkpoints',
                        help='Directory to save checkpoints')
    
    # Model arguments
    parser.add_argument('--num_classes', type=int, required=True,
                        help='Number of output classes for segmentation. For binary segmentation, use 2 (background=0, foreground=1). For single-channel binary, use 1.')
    parser.add_argument('--pretrained_encoder_path', type=str, required=True,
                        help='Path to pretrained encoder weights (.pth file)')
    parser.add_argument('--freeze_encoder', action='store_true',
                        help='Freeze encoder weights during fine-tuning')
    parser.add_argument('--encoder_lr_ratio', type=float, default=0.1,
                        help='Learning rate ratio for encoder relative to decoder (if not frozen)')
    
    # Device arguments
    parser.add_argument('--gpu_id', type=int, default=None,
                        help='GPU ID to use (0, 1, etc.). If not specified, uses CUDA_VISIBLE_DEVICES or GPU 0')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate (for decoder, or overall if encoder frozen)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # Data preprocessing
    parser.add_argument('--target_size', type=int, nargs=3, default=None,
                        help='Target size for resizing (H, W, D)')
    parser.add_argument('--clip_intensity', type=float, nargs=2, default=None,
                        help='Intensity clipping range (min, max)')
    parser.add_argument('--use_augmentation', action='store_true',
                        help='Use data augmentation during training')
    
    # Checkpointing
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint directory to resume from')
    
    args = parser.parse_args()
    main(args)

