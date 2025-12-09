#!/usr/bin/env python3
"""Extract encoder weights from a checkpoint file."""

import torch
import sys
import os

def extract_encoder(checkpoint_path, output_path):
    """Extract encoder weights from checkpoint and save separately."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Get model state dict
    model_state = checkpoint['model_state_dict']
    
    # Extract encoder weights (keys starting with 'encoder.')
    encoder_state = {}
    for key, value in model_state.items():
        if key.startswith('encoder.'):
            # Remove 'encoder.' prefix
            new_key = key[8:]  # len('encoder.') = 8
            encoder_state[new_key] = value
    
    if not encoder_state:
        print("ERROR: No encoder weights found in checkpoint!")
        print("Available keys in checkpoint:")
        for key in list(model_state.keys())[:10]:
            print(f"  - {key}")
        return False
    
    # Save encoder weights
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(encoder_state, output_path)
    print(f"✓ Saved encoder weights to: {output_path}")
    print(f"  Extracted {len(encoder_state)} encoder parameters")
    return True

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python extract_encoder_from_checkpoint.py <checkpoint_path> <output_path>")
        sys.exit(1)
    
    checkpoint_path = sys.argv[1]
    output_path = sys.argv[2]
    
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint file not found: {checkpoint_path}")
        sys.exit(1)
    
    extract_encoder(checkpoint_path, output_path)

