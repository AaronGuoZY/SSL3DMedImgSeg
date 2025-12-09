import torch
import torch.nn as nn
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

from model_ssl import MaskedAutoencoder3D, SimMIM3D
from rubiks_cube_ssl import RubiksCubeSSL
from dataloader_ssl import create_ssl_dataloader


def train_epoch(model, dataloader, optimizer, device, epoch, writer=None, model_type='simmim'):
    """Train for one epoch."""
    model.train()  # Ensure model is in training mode
    # Double-check all modules are in train mode
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm3d, nn.Dropout)):
            module.train()
    
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch_data in enumerate(pbar):
        # Handle both cases: (image, label) tuple or just image
        if isinstance(batch_data, tuple):
            images, labels = batch_data
        else:
            images = batch_data
            labels = None
        
        # Move to device
        # Handle different input dimensions (optimized for batch_size=1)
        if images.dim() == 3:  # [H, W, D] - single image, add batch and channel dims
            images = images.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        elif images.dim() == 4:  # [B, H, W, D] - add channel dim
            images = images.unsqueeze(1)  # [B, 1, H, W, D]
        # If already 5D [B, C, H, W, D], use as is
        images = images.to(device)
        if labels is not None:
            if labels.dim() == 3:  # [H, W, D] - single label, add batch and channel dims
                labels = labels.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
            elif labels.dim() == 4:  # [B, H, W, D] - add channel dim
                labels = labels.unsqueeze(1)  # [B, 1, H, W, D]
            # If already 5D [B, C, H, W, D], use as is
            labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        
        if model_type == 'rubiks_cube':
            # Rubik's cube model returns predictions, rotated volume, rotations, and permutation
            predictions, rotated_images, rotations, permutation = model(images, return_rotations=True)
            
            # Debug: Check prediction statistics
            if batch_idx == 0 and epoch % 5 == 0:
                print(f"Predictions stats - min: {predictions.min().item():.4f}, max: {predictions.max().item():.4f}, mean: {predictions.mean().item():.4f}")
                print(f"Predictions shape: {predictions.shape}")
                # Check prediction distribution
                pred_probs = torch.softmax(predictions.view(-1, predictions.shape[-1]), dim=-1)
                print(f"Prediction entropy (higher=more uncertain): {(-pred_probs * torch.log(pred_probs + 1e-8)).sum(dim=-1).mean().item():.4f}")
            
            loss = model.compute_loss(predictions, rotations)
        else:
            # MAE or SimMIM models
            loss, pred, mask = model(images)
        
        # Check for NaN loss before backward pass
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN/Inf loss detected at batch {batch_idx}, skipping")
            continue
        
        # Debug: Check loss value
        if batch_idx == 0 and epoch % 5 == 0:
            print(f"Loss value: {loss.item():.6f}")
        
        # Backward pass
        loss.backward()
        
        # Check gradient norms for debugging (with NaN handling)
        total_grad_norm = 0.0
        param_count = 0
        nan_grad_count = 0
        for param in model.parameters():
            if param.grad is not None:
                # Check for NaN/Inf in gradients
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    nan_grad_count += 1
                    # Zero out NaN/Inf gradients
                    param.grad.data = torch.where(
                        torch.isnan(param.grad.data) | torch.isinf(param.grad.data),
                        torch.zeros_like(param.grad.data),
                        param.grad.data
                    )
                else:
                    param_grad_norm = param.grad.data.norm(2)
                    if not torch.isnan(param_grad_norm) and not torch.isinf(param_grad_norm):
                        total_grad_norm += param_grad_norm.item() ** 2
                param_count += 1
        
        if total_grad_norm > 0:
            total_grad_norm = total_grad_norm ** (1. / 2)
        else:
            total_grad_norm = 0.0
        
        # Gradient clipping to prevent exploding gradients
        try:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        except RuntimeError as e:
            print(f"Warning: Gradient clipping failed: {e}")
            # Zero out all gradients if clipping fails
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.data.zero_()
            continue
        
        optimizer.step()
        
        # Debug: Print gradient info occasionally
        if batch_idx == 0 and epoch % 5 == 0:
            grad_norm_str = f"{total_grad_norm:.6f}" if not np.isnan(total_grad_norm) else "NaN"
            print(f"Epoch {epoch}, Batch {batch_idx}: Loss={loss.item():.4f}, Grad Norm={grad_norm_str}, Params with grad={param_count}, NaN grads={nan_grad_count}")
            # Check if any parameters are actually updating
            if epoch > 0:
                # Get a sample parameter to check if it's changing
                sample_param = next(model.parameters())
                print(f"Sample param norm: {sample_param.data.norm(2).item():.6f}")
                print(f"Learning rate: {optimizer.param_groups[0]['lr']:.8f}")
        
        # Update statistics
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
        
        # Log to tensorboard
        if writer is not None and batch_idx % 10 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('Train/Loss', loss.item(), global_step)
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, dataloader, device, epoch, writer=None, model_type='simmim'):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Validation {epoch}")
        for batch_idx, batch_data in enumerate(pbar):
            # Handle both cases: (image, label) tuple or just image
            if isinstance(batch_data, tuple):
                images, labels = batch_data
            else:
                images = batch_data
                labels = None
            
            # Move to device
            # Handle different input dimensions (optimized for batch_size=1)
            if images.dim() == 3:  # [H, W, D] - single image, add batch and channel dims
                images = images.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
            elif images.dim() == 4:  # [B, H, W, D] - add channel dim
                images = images.unsqueeze(1)  # [B, 1, H, W, D]
            # If already 5D [B, C, H, W, D], use as is
            images = images.to(device)
            if labels is not None:
                if labels.dim() == 3:  # [H, W, D] - single label, add batch and channel dims
                    labels = labels.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                elif labels.dim() == 4:  # [B, H, W, D] - add channel dim
                    labels = labels.unsqueeze(1)  # [B, 1, H, W, D]
                # If already 5D [B, C, H, W, D], use as is
                labels = labels.to(device)
            
            # Forward pass
            if model_type == 'rubiks_cube':
                predictions, rotated_images, rotations, permutation = model(images, return_rotations=True)
                loss = model.compute_loss(predictions, rotations)
                pred = rotated_images
            else:
                loss, pred, mask = model(images)
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
            
            # Log sample images to tensorboard (first batch only)
            if writer is not None and batch_idx == 0:
                # Log original, rotated/reconstructed images
                # Take middle slice for visualization
                B, C, H, W, D = images.shape
                mid_slice = D // 2
                
                orig_slice = images[0, 0, :, :, mid_slice].cpu().numpy()
                pred_slice = pred[0, 0, :, :, mid_slice].cpu().numpy()
                
                # Normalize for visualization
                orig_slice = (orig_slice - orig_slice.min()) / (orig_slice.max() - orig_slice.min() + 1e-8)
                pred_slice = (pred_slice - pred_slice.min()) / (pred_slice.max() - pred_slice.min() + 1e-8)
                
                writer.add_image('Val/Original', orig_slice, epoch, dataformats='HW')
                if model_type == 'rubiks_cube':
                    writer.add_image('Val/Rotated', pred_slice, epoch, dataformats='HW')
                else:
                    writer.add_image('Val/Reconstructed', pred_slice, epoch, dataformats='HW')
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    if writer is not None:
        writer.add_scalar('Val/Loss', avg_loss, epoch)
    
    return avg_loss


def save_checkpoint(model, optimizer, epoch, loss, save_dir, is_best=False, model_type='simmim', weights_dir=None, dataset_name=None):
    """Save model checkpoint."""
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    # Save latest checkpoint
    checkpoint_path = os.path.join(save_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Save best checkpoint
    if is_best:
        best_path = os.path.join(save_dir, 'checkpoint_best.pth')
        torch.save(checkpoint, best_path)
        print(f"Saved best checkpoint at epoch {epoch} with loss {loss:.4f}")
        
        # Save best encoder weights to weights folder
        if weights_dir is not None and hasattr(model, 'encoder'):
            os.makedirs(weights_dir, exist_ok=True)
            if dataset_name:
                encoder_path = os.path.join(weights_dir, f'unet_encoder_{model_type}_{dataset_name}_best.pth')
            else:
            encoder_path = os.path.join(weights_dir, f'unet_encoder_{model_type}_best.pth')
            torch.save(model.encoder.state_dict(), encoder_path)
            print(f"Saved best encoder weights to {encoder_path}")


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """Load model checkpoint."""
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint.get('loss', float('inf'))
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        return start_epoch, best_loss
    return 0, float('inf')


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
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
        exp_name = f"ssl_{args.model_type}_{dataset_name}_{timestamp}"
    else:
    exp_name = f"ssl_{args.model_type}_{timestamp}"
    save_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Create weights directory (relative to current script directory)
    if dataset_name:
        weights_dir = os.path.join(current_dir, 'weights', dataset_name)
    else:
    weights_dir = os.path.join(current_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    # Save config
    config_path = os.path.join(save_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Create tensorboard writer
    log_dir = os.path.join(save_dir, 'logs')
    writer = SummaryWriter(log_dir)
    
    # Validate image directory before creating dataloaders
    if not os.path.exists(args.image_dir):
        raise ValueError(
            f"Image directory does not exist: {args.image_dir}\n"
            f"Please provide a valid path to your nifti image files."
        )
    
    # Create dataloaders
    print("Creating dataloaders...")
    print(f"Image directory: {args.image_dir}")
    if args.split_file:
        print(f"Split file: {args.split_file}")
    train_loader = create_ssl_dataloader(
        image_dir=args.image_dir,
        split_file=args.split_file,
        mode='train',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        normalize=True,
        clip_intensity=args.clip_intensity,
        target_size=args.target_size,
        use_augmentation=True,
    )
    
    val_loader = create_ssl_dataloader(
        image_dir=args.image_dir,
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
    print(f"Creating {args.model_type} model...")
    if args.model_type == 'mae':
        model = MaskedAutoencoder3D(
            in_channels=1,
            mask_ratio=args.mask_ratio,
            patch_size=args.patch_size,
            norm_pix_loss=args.norm_pix_loss,
        )
    elif args.model_type == 'simmim':
        model = SimMIM3D(
            in_channels=1,
            mask_ratio=args.mask_ratio,
            mask_patch_size=args.mask_patch_size,
        )
    elif args.model_type == 'rubiks_cube':
        model = RubiksCubeSSL(
            in_channels=1,
            cube_size=args.cube_size,
            num_rotations_per_sample=args.num_rotations_per_sample,
            enable_reordering=args.enable_reordering,
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    model = model.to(device)
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.01,
    )
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_val_loss = float('inf')
    if args.resume:
        checkpoint_path = os.path.join(args.resume, 'checkpoint_latest.pth')
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, checkpoint_path, device)
    
    # Initialize loss tracking for plotting
    train_loss_history = []
    val_loss_history = []
    val_loss_avg_window = 5
    running_avg_loss_history = []
    lowest_loss = False
    lowest_loss_history = []
    lowest_running_avg_loss = float('inf')
    num_epoch_with_best_model = 0
    
    # Create loss_history directory in weights folder
    loss_history_dir = os.path.join(weights_dir, 'loss_history')
    os.makedirs(loss_history_dir, exist_ok=True)
    loss_plot_path = os.path.join(loss_history_dir, 'loss_history.png')
    
    # Create subfolder for epoch weights
    epoch_weights_dir = os.path.join(weights_dir, 'epoch_weights')
    os.makedirs(epoch_weights_dir, exist_ok=True)
    
    # Training loop
    print("Starting training...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch, writer, args.model_type)
        print(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        val_loss = validate(model, val_loader, device, epoch, writer, args.model_type)
        print(f"Val Loss: {val_loss:.4f}")
        
        # Track loss history
        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        
        # Calculate running average of validation loss
        running_avg = float(np.mean(val_loss_history[-val_loss_avg_window:]))
        running_avg_loss_history.append(running_avg)
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        writer.add_scalar('Train/LearningRate', current_lr, epoch)
        
        # Save checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        
        # Check if running average is best (for plotting)
        if running_avg < lowest_running_avg_loss and len(val_loss_history) >= val_loss_avg_window - 1:
            lowest_running_avg_loss = running_avg
            num_epoch_with_best_model = epoch
            lowest_loss = True
            print(f"Best model (running avg) at epoch {epoch+1}: {running_avg:.6f}")
        else:
            lowest_loss = False
        
        save_checkpoint(model, optimizer, epoch, val_loss, save_dir, is_best, args.model_type, weights_dir, dataset_name)
        
        # Plot and save loss curves
        plt.figure(figsize=(10, 5))
        plt.plot(train_loss_history, label='Train Loss', color="blue")
        plt.plot(val_loss_history, linestyle='--', label='Validation Loss', color="orange")
        plt.plot(running_avg_loss_history, label='Val Loss [Running Avg]', color="green")
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.legend()
        plt.title(f'Loss Curves - {args.model_type}')
        
        # Mark best model with red star
        if lowest_loss:
            lowest_loss_history.append(True)
        else:
            lowest_loss_history.append(False)
        
        # Plot red stars at all places where best model was saved
        for i in range(len(lowest_loss_history)):
            if lowest_loss_history[i] and i < len(running_avg_loss_history):
                plt.plot(i, running_avg_loss_history[i], 'r*', markersize=15)
        
        plt.savefig(loss_plot_path)
        plt.close()
        
        # Save encoder weights separately for downstream tasks to weights subfolder
        if (epoch + 1) % args.save_encoder_every == 0:
            if dataset_name:
                encoder_path = os.path.join(epoch_weights_dir, f'unet_encoder_{args.model_type}_{dataset_name}_epoch_{epoch+1}.pth')
            else:
                encoder_path = os.path.join(epoch_weights_dir, f'unet_encoder_{args.model_type}_epoch_{epoch+1}.pth')
            torch.save(model.encoder.state_dict(), encoder_path)
            print(f"Saved encoder weights to {encoder_path}")
    
    print(f"\nTraining completed! Best validation loss: {best_val_loss:.4f}")
    print(f"Results saved to: {save_dir}")
    
    # Save final encoder weights to weights folder
    if hasattr(model, 'encoder'):
        if dataset_name:
            final_encoder_path = os.path.join(weights_dir, f'unet_encoder_{args.model_type}_{dataset_name}_final.pth')
        else:
        final_encoder_path = os.path.join(weights_dir, f'unet_encoder_{args.model_type}_final.pth')
        torch.save(model.encoder.state_dict(), final_encoder_path)
        print(f"Saved final encoder weights to {final_encoder_path}")
    
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SSL model on 3D CT images')
    
    # Data arguments
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Directory containing nifti files')
    parser.add_argument('--split_file', type=str, default=None,
                        help='JSON file with train/val/test splits')
    parser.add_argument('--output_dir', type=str, default='./ssl_checkpoints',
                        help='Directory to save checkpoints')
    
    # Model arguments
    parser.add_argument('--model_type', type=str, default='simmim',
                        choices=['mae', 'simmim', 'rubiks_cube'],
                        help='Type of SSL model')
    parser.add_argument('--mask_ratio', type=float, default=0.6,
                        help='Mask ratio for masking')
    parser.add_argument('--patch_size', type=int, nargs=3, default=[16, 16, 16],
                        help='Patch size for MAE (H, W, D)')
    parser.add_argument('--mask_patch_size', type=int, nargs=3, default=[32, 32, 32],
                        help='Mask patch size for SimMIM (H, W, D)')
    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Normalize pixel loss (for MAE)')
    parser.add_argument('--cube_size', type=int, default=3,
                        help='Cube size for Rubik\'s cube SSL (3 for 3x3x3 [default], 2 for 2x2x2)')
    parser.add_argument('--num_rotations_per_sample', type=int, default=None,
                        help='Number of pieces to rotate per sample (None = rotate all)')
    parser.add_argument('--enable_reordering', action='store_true',
                        help='Enable random reordering of cube pieces in addition to rotation')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # Data preprocessing
    parser.add_argument('--target_size', type=int, nargs=3, default=None,
                        help='Target size for resizing (H, W, D)')
    parser.add_argument('--clip_intensity', type=float, nargs=2, default=None,
                        help='Intensity clipping range (min, max)')
    
    # Checkpointing
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint directory to resume from')
    parser.add_argument('--save_encoder_every', type=int, default=100,
                        help='Save encoder weights every N epochs')
    
    args = parser.parse_args()
    
    main(args)

