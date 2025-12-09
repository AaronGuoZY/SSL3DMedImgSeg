#!/usr/bin/env python3
"""
Script to apply Rubik's cube rotations to a 3D NIfTI image and save results.

Usage:
    python apply_rubiks_rotation.py --input <input_nii_file> [options]
    
Example:
    python apply_rubiks_rotation.py --input /path/to/image.nii.gz --cube_size 3 --num_rotations 4
"""

import argparse
import os
import sys
import random
import numpy as np
import torch
import nibabel as nib
from datetime import datetime
from typing import Tuple, List

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from rubiks_cube_ssl import RubiksCube3D


def load_nifti(filepath: str) -> Tuple[np.ndarray, nib.Nifti1Image]:
    """
    Load a NIfTI file.
    
    Args:
        filepath: Path to the NIfTI file
        
    Returns:
        data: Numpy array of the image data
        nifti_img: Nibabel NIfTI image object (for header/affine)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    nifti_img = nib.load(filepath)
    data = nifti_img.get_fdata()
    
    print(f"Loaded NIfTI file: {filepath}")
    print(f"  Shape: {data.shape}")
    print(f"  Data type: {data.dtype}")
    print(f"  Value range: [{data.min():.4f}, {data.max():.4f}]")
    
    return data, nifti_img


def save_nifti(data: np.ndarray, nifti_img: nib.Nifti1Image, output_path: str):
    """
    Save a numpy array as a NIfTI file.
    
    Args:
        data: Numpy array to save
        nifti_img: Original NIfTI image object (for header/affine)
        output_path: Path to save the output file
    """
    # Create new NIfTI image with same header and affine as original
    new_img = nib.Nifti1Image(data, affine=nifti_img.affine, header=nifti_img.header)
    nib.save(new_img, output_path)
    print(f"Saved NIfTI file: {output_path}")
    print(f"  Shape: {data.shape}")


def rotation_to_description(rotation: Tuple[int, int, int]) -> str:
    """
    Convert rotation tuple to human-readable description.
    
    Args:
        rotation: Tuple of (rot_x, rot_y, rot_z) where each is 0-3
        
    Returns:
        Description string
    """
    rot_x, rot_y, rot_z = rotation
    
    descriptions = []
    
    if rot_x > 0:
        angle_x = rot_x * 90
        descriptions.append(f"X-axis: {angle_x}°")
    if rot_y > 0:
        angle_y = rot_y * 90
        descriptions.append(f"Y-axis: {angle_y}°")
    if rot_z > 0:
        angle_z = rot_z * 90
        descriptions.append(f"Z-axis: {angle_z}°")
    
    if not descriptions:
        return "No rotation (identity)"
    
    return ", ".join(descriptions)


def apply_rubiks_rotation(
    input_file: str,
    output_dir: str,
    cube_size: int = 3,
    num_rotations: int = None,
    enable_reordering: bool = False,
    seed: int = None
):
    """
    Apply Rubik's cube rotation to a 3D NIfTI image and save results.
    
    Args:
        input_file: Path to input NIfTI file
        output_dir: Directory to save output files
        cube_size: Size of the cube (3 for 3x3x3, 2 for 2x2x2, etc.)
        num_rotations: Number of pieces to rotate (None = rotate all)
        enable_reordering: If True, randomly shuffle piece positions
        seed: Random seed for reproducibility
    """
    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        print(f"Using random seed: {seed}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load input image
    print("\n" + "="*60)
    print("Loading input image...")
    print("="*60)
    data, nifti_img = load_nifti(input_file)
    
    # Get base filename without extension
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    if base_name.endswith('.nii'):
        base_name = os.path.splitext(base_name)[0]
    
    # Convert to torch tensor
    # NIfTI data is typically [H, W, D] or [H, W, D, T] for 4D
    if data.ndim == 4:
        # 4D image - use first time point
        print(f"Warning: 4D image detected. Using first time point only.")
        data = data[:, :, :, 0]
    
    original_data = data.copy()
    data_tensor = torch.from_numpy(data).float()
    
    print(f"\nInput tensor shape: {data_tensor.shape}")
    
    # Initialize Rubik's cube
    print("\n" + "="*60)
    print("Initializing Rubik's cube operations...")
    print("="*60)
    rubiks_cube = RubiksCube3D(cube_size=cube_size)
    print(f"Cube size: {cube_size}x{cube_size}x{cube_size} = {cube_size**3} pieces")
    
    if num_rotations is None:
        num_rotations = cube_size ** 3
        print(f"Number of rotations: {num_rotations} (all pieces)")
    else:
        print(f"Number of rotations: {num_rotations} (out of {cube_size**3} pieces)")
    
    print(f"Enable reordering: {enable_reordering}")
    
    # Apply rotations
    print("\n" + "="*60)
    print("Applying Rubik's cube rotations...")
    print("="*60)
    rotated_tensor, rotations, permutation = rubiks_cube.apply_random_rotations(
        data_tensor,
        num_rotations=num_rotations,
        enable_reordering=enable_reordering
    )
    
    # Convert back to numpy
    rotated_data = rotated_tensor.numpy()
    
    print(f"Original shape: {original_data.shape}")
    print(f"Rotated shape: {rotated_data.shape}")
    
    # Generate output filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    original_output = os.path.join(output_dir, f"{base_name}_original.nii.gz")
    rotated_output = os.path.join(output_dir, f"{base_name}_rotated_{timestamp}.nii.gz")
    rotation_info_file = os.path.join(output_dir, f"{base_name}_rotation_info_{timestamp}.txt")
    
    # Save original image
    print("\n" + "="*60)
    print("Saving output files...")
    print("="*60)
    save_nifti(original_data, nifti_img, original_output)
    
    # Save rotated image
    save_nifti(rotated_data, nifti_img, rotated_output)
    
    # Save rotation information
    print(f"\nSaving rotation information: {rotation_info_file}")
    with open(rotation_info_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("RUBIK'S CUBE ROTATION INFORMATION\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Input file: {input_file}\n")
        f.write(f"Output directory: {output_dir}\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        
        f.write(f"Cube configuration:\n")
        f.write(f"  Cube size: {cube_size}x{cube_size}x{cube_size}\n")
        f.write(f"  Total pieces: {cube_size**3}\n")
        f.write(f"  Number of pieces rotated: {num_rotations}\n")
        f.write(f"  Enable reordering: {enable_reordering}\n")
        if seed is not None:
            f.write(f"  Random seed: {seed}\n")
        f.write("\n")
        
        f.write("="*60 + "\n")
        f.write("ROTATIONS APPLIED TO EACH PIECE\n")
        f.write("="*60 + "\n\n")
        f.write("Piece positions are indexed in row-major order:\n")
        f.write("  For 3x3x3: piece 0 = (0,0,0), piece 1 = (0,0,1), ..., piece 26 = (2,2,2)\n")
        f.write("  Format: (i, j, k) where i=height, j=width, k=depth\n\n")
        
        # Calculate piece indices for 3D grid
        pieces_per_dim = cube_size
        rotated_count = 0
        
        for piece_idx in range(len(rotations)):
            rotation = rotations[piece_idx]
            
            # Calculate 3D position
            i = piece_idx // (pieces_per_dim * pieces_per_dim)
            j = (piece_idx // pieces_per_dim) % pieces_per_dim
            k = piece_idx % pieces_per_dim
            
            # Check if this piece was rotated (not identity)
            is_rotated = rotation != (0, 0, 0)
            if is_rotated:
                rotated_count += 1
            
            # Get rotation description
            rot_desc = rotation_to_description(rotation)
            
            # Get rotation label
            rotation_label = rubiks_cube.rotation_to_label(rotation)
            
            f.write(f"Piece {piece_idx:2d} at position ({i},{j},{k}):\n")
            f.write(f"  Rotation tuple: {rotation}\n")
            f.write(f"  Rotation label: {rotation_label} (out of 24 possible)\n")
            f.write(f"  Description: {rot_desc}\n")
            if is_rotated:
                f.write(f"  Status: ROTATED\n")
            else:
                f.write(f"  Status: No rotation (identity)\n")
            f.write("\n")
        
        f.write("="*60 + "\n")
        f.write("SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write(f"Total pieces: {len(rotations)}\n")
        f.write(f"Pieces rotated: {rotated_count}\n")
        f.write(f"Pieces unchanged: {len(rotations) - rotated_count}\n")
        f.write(f"Rotation rate: {rotated_count/len(rotations)*100:.1f}%\n\n")
        
        if enable_reordering:
            f.write("="*60 + "\n")
            f.write("PERMUTATION (PIECE REORDERING)\n")
            f.write("="*60 + "\n\n")
            f.write("Permutation[i] = original index of piece now at position i\n")
            f.write("(If no reordering, permutation is identity: [0, 1, 2, ..., n-1])\n\n")
            for i, orig_idx in enumerate(permutation):
                if orig_idx != i:
                    # Calculate 3D positions
                    i_new = i // (pieces_per_dim * pieces_per_dim)
                    j_new = (i // pieces_per_dim) % pieces_per_dim
                    k_new = i % pieces_per_dim
                    
                    i_orig = orig_idx // (pieces_per_dim * pieces_per_dim)
                    j_orig = (orig_idx // pieces_per_dim) % pieces_per_dim
                    k_orig = orig_idx % pieces_per_dim
                    
                    f.write(f"Position {i:2d} ({i_new},{j_new},{k_new}) <- "
                           f"Original piece {orig_idx:2d} ({i_orig},{j_orig},{k_orig})\n")
            f.write("\n")
        else:
            f.write("No spatial reordering was applied.\n\n")
        
        f.write("="*60 + "\n")
        f.write("OUTPUT FILES\n")
        f.write("="*60 + "\n\n")
        f.write(f"Original image: {os.path.basename(original_output)}\n")
        f.write(f"Rotated image: {os.path.basename(rotated_output)}\n")
        f.write(f"Rotation info: {os.path.basename(rotation_info_file)}\n")
    
    print("\n" + "="*60)
    print("COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"\nOutput files saved to: {output_dir}")
    print(f"  - Original: {os.path.basename(original_output)}")
    print(f"  - Rotated: {os.path.basename(rotated_output)}")
    print(f"  - Rotation info: {os.path.basename(rotation_info_file)}")
    print(f"\nTotal pieces: {len(rotations)}")
    print(f"Pieces rotated: {sum(1 for r in rotations if r != (0,0,0))}")


def main():
    parser = argparse.ArgumentParser(
        description='Apply Rubik\'s cube rotations to a 3D NIfTI image',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Rotate 4 random pieces in a 3x3x3 cube:
  python apply_rubiks_rotation.py --input image.nii.gz --num_rotations 4
  
  # Rotate all pieces with reordering:
  python apply_rubiks_rotation.py --input image.nii.gz --enable_reordering
  
  # Use 2x2x2 cube and rotate 2 pieces:
  python apply_rubiks_rotation.py --input image.nii.gz --cube_size 2 --num_rotations 2
  
  # Use specific random seed for reproducibility:
  python apply_rubiks_rotation.py --input image.nii.gz --seed 42
        """
    )
    
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input NIfTI file (.nii or .nii.gz)')
    parser.add_argument('--output_dir', type=str, 
                        default='./output_figs',
                        help='Directory to save output files (default: ./output_figs)')
    parser.add_argument('--cube_size', type=int, default=3,
                        help='Size of the cube (3 for 3x3x3 [default], 2 for 2x2x2, etc.)')
    parser.add_argument('--num_rotations', type=int, default=None,
                        help='Number of pieces to rotate (None = rotate all pieces)')
    parser.add_argument('--enable_reordering', action='store_true',
                        help='Enable spatial reordering of pieces')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Validate cube_size
    if args.cube_size < 2:
        print(f"Error: cube_size must be at least 2, got {args.cube_size}")
        sys.exit(1)
    
    # Validate num_rotations
    if args.num_rotations is not None:
        max_rotations = args.cube_size ** 3
        if args.num_rotations < 0 or args.num_rotations > max_rotations:
            print(f"Error: num_rotations must be between 0 and {max_rotations} "
                  f"(cube_size^3), got {args.num_rotations}")
            sys.exit(1)
    
    try:
        apply_rubiks_rotation(
            input_file=args.input,
            output_dir=args.output_dir,
            cube_size=args.cube_size,
            num_rotations=args.num_rotations,
            enable_reordering=args.enable_reordering,
            seed=args.seed
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

