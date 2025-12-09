"""
Example script showing how to use the SSL pretraining pipeline.
"""
import torch
import sys
import os

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))
sys.path.append(current_dir)

from utils import load_pretrained_encoder, create_segmentation_model_with_pretrained_encoder
from model import UNet


def example_pretrain():
    """Example of how to run pretraining."""
    print("To run pretraining, use:")
    print("""
    cd SSL_3D
    python train_ssl.py \\
        --image_dir /path/to/nifti/images \\
        --split_file /path/to/split.json \\
        --output_dir ./ssl_checkpoints \\
        --model_type simmim \\
        --batch_size 1 \\
        --epochs 100 \\
        --learning_rate 1e-4
    """)


def example_load_pretrained_encoder():
    """Example of loading a pretrained encoder."""
    # Load pretrained encoder
    encoder_path = "./ssl_checkpoints/ssl_simmim_20240101_120000/encoder_epoch_100.pth"
    encoder = load_pretrained_encoder(encoder_path)
    
    # Use encoder in a new model
    model = UNet(in_channels=1, out_channels=5)  # 5 classes for segmentation
    model.encoder = encoder
    
    # Optionally freeze encoder
    for param in model.encoder.parameters():
        param.requires_grad = False
    
    print("Loaded pretrained encoder into segmentation model")


def example_create_model_with_pretrained_encoder():
    """Example of creating a segmentation model with pretrained encoder."""
    encoder_path = "./ssl_checkpoints/ssl_simmim_20240101_120000/encoder_epoch_100.pth"
    
    # Create model with pretrained encoder (frozen)
    model = create_segmentation_model_with_pretrained_encoder(
        encoder_checkpoint_path=encoder_path,
        num_classes=5,
        freeze_encoder=True,  # Freeze encoder weights
    )
    
    print("Created segmentation model with pretrained encoder")
    return model


def example_inference():
    """Example of running inference with pretrained model."""
    from utils import load_pretrained_ssl_model
    
    # Load full SSL model
    checkpoint_path = "./ssl_checkpoints/ssl_simmim_20240101_120000/checkpoint_best.pth"
    model = load_pretrained_ssl_model(checkpoint_path, model_type='simmim')
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 1, 128, 128, 128)
    
    # Forward pass
    with torch.no_grad():
        loss, pred, mask = model(dummy_input)
    
    print(f"Reconstruction loss: {loss.item():.4f}")
    print(f"Prediction shape: {pred.shape}")
    print(f"Mask shape: {mask.shape}")


if __name__ == '__main__':
    print("SSL Pretraining Pipeline - Example Usage")
    print("=" * 50)
    
    example_pretrain()
    print("\n" + "-" * 50 + "\n")
    
    # Uncomment to run examples (requires trained checkpoints)
    # example_load_pretrained_encoder()
    # example_create_model_with_pretrained_encoder()
    # example_inference()

