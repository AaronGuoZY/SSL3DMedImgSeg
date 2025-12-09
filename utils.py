"""
Utility functions for SSL pretraining and model loading.
"""
import torch
import os
from typing import Optional
import sys

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from model import UNet_Encoder, UNet_Decoder


def load_pretrained_encoder(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> UNet_Encoder:
    """
    Load a pretrained encoder from SSL checkpoint.
    
    Args:
        checkpoint_path: Path to encoder checkpoint (.pth file)
        device: Device to load the model on
        
    Returns:
        Pretrained UNet encoder
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    encoder = UNet_Encoder(in_channels=1)
    
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(state_dict)
        print(f"Loaded pretrained encoder from {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}, using random initialization")
    
    encoder = encoder.to(device)
    return encoder


def load_pretrained_ssl_model(
    checkpoint_path: str,
    model_type: str = 'simmim',
    device: Optional[torch.device] = None,
):
    """
    Load a full pretrained SSL model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint (.pth file)
        model_type: Type of model ('mae' or 'simmim')
        device: Device to load the model on
        
    Returns:
        Pretrained SSL model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from model_ssl import MaskedAutoencoder3D, SimMIM3D
    
    if model_type == 'mae':
        model = MaskedAutoencoder3D(in_channels=1)
    elif model_type == 'simmim':
        model = SimMIM3D(in_channels=1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded pretrained {model_type} model from {checkpoint_path}")
            print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
        else:
            model.load_state_dict(checkpoint)
            print(f"Loaded pretrained {model_type} model from {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}, using random initialization")
    
    model = model.to(device)
    return model


def create_segmentation_model_with_pretrained_encoder(
    encoder_checkpoint_path: str,
    num_classes: int,
    freeze_encoder: bool = False,
    device: Optional[torch.device] = None,
):
    """
    Create a segmentation model using a pretrained encoder.
    
    Args:
        encoder_checkpoint_path: Path to pretrained encoder checkpoint
        num_classes: Number of segmentation classes
        freeze_encoder: Whether to freeze encoder weights
        device: Device to load the model on
        
    Returns:
        UNet model with pretrained encoder
    """
    from model import UNet
    
    # Load pretrained encoder
    encoder = load_pretrained_encoder(encoder_checkpoint_path, device)
    
    # Create full UNet model
    model = UNet(in_channels=1, out_channels=num_classes)
    
    # Replace encoder with pretrained one
    model.encoder = encoder
    
    # Freeze encoder if requested
    if freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad = False
        print("Encoder weights frozen")
    
    return model

