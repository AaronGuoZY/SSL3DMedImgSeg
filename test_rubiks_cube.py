"""
Test script for Rubik's cube SSL operations.
"""
import torch
import numpy as np
import sys
import os

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))
sys.path.append(current_dir)

from rubiks_cube_ssl import RubiksCube3D, RubiksCubeSSL, create_rubiks_cube_transformation


def test_basic_operations():
    """Test basic Rubik's cube operations."""
    print("Testing basic Rubik's cube operations...")
    
    # Create a test volume
    volume = torch.randn(1, 1, 64, 64, 64)
    
    # Initialize Rubik's cube
    rubiks_cube = RubiksCube3D(cube_size=2)
    
    # Divide into cubes
    pieces = rubiks_cube.divide_into_cubes(volume)
    print(f"Divided into {len(pieces)} pieces")
    print(f"Each piece shape: {pieces[0].shape}")
    
    # Apply random rotations
    rotated_volume, rotations, permutation = rubiks_cube.apply_random_rotations(volume, num_rotations=4)
    print(f"Applied rotations to {len([r for r in rotations if r != (0,0,0)])} pieces")
    print(f"Rotated volume shape: {rotated_volume.shape}")
    print(f"Sample rotations: {rotations[:4]}")
    print(f"Permutation (identity): {permutation[:4]}")
    
    # Test rotation to label conversion
    for i, rotation in enumerate(rotations[:4]):
        label = rubiks_cube.rotation_to_label(rotation)
        restored_rotation = rubiks_cube.label_to_rotation(label)
        assert rotation == restored_rotation, f"Rotation conversion failed for {rotation}"
        print(f"Rotation {rotation} -> Label {label} -> Rotation {restored_rotation} ✓")
    
    print("Basic operations test passed!\n")


def test_model_forward():
    """Test RubiksCubeSSL model forward pass."""
    print("Testing RubiksCubeSSL model...")
    
    # Create model
    model = RubiksCubeSSL(in_channels=1, cube_size=2, num_rotations_per_sample=4)
    
    # Create test input
    x = torch.randn(1, 1, 128, 128, 128)
    
    # Forward pass
    model.train()
    predictions, rotated_x, rotations, permutation = model(x, return_rotations=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Rotated volume shape: {rotated_x.shape}")
    print(f"Predictions shape: {predictions.shape}")
    print(f"Number of rotations: {len(rotations)}")
    print(f"Sample rotations: {rotations[:4]}")
    
    # Compute loss
    loss = model.compute_loss(predictions, rotations)
    print(f"Loss: {loss.item():.4f}")
    
    print("Model forward test passed!\n")


def test_transformation_function():
    """Test standalone transformation function."""
    print("Testing transformation function...")
    
    # Create test volume
    volume = torch.randn(64, 64, 64)
    
    # Apply transformation
    rotated_volume, rotations, permutation = create_rubiks_cube_transformation(
        volume,
        cube_size=2,
        num_rotations=4
    )
    
    print(f"Input shape: {volume.shape}")
    print(f"Rotated volume shape: {rotated_volume.shape}")
    print(f"Number of rotations: {len(rotations)}")
    print(f"Rotations: {rotations}")
    
    print("Transformation function test passed!\n")


if __name__ == '__main__':
    print("=" * 60)
    print("Rubik's Cube SSL Test Suite")
    print("=" * 60)
    print()
    
    try:
        test_basic_operations()
        test_model_forward()
        test_transformation_function()
        
        print("=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()

