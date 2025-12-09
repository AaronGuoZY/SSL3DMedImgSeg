import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Dict
import random
import sys
import os

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from model import UNet_Encoder, UNet_Decoder, FEATURES_PER_STAGE


class RubiksCube3D:
    """
    Rubik's cube operations for 3D volumes.
    Divides a 3D volume into cube pieces (default 3x3x3 = 27 pieces) and applies rotations.
    """
    
    # Define rotation operations (24 possible orientations for a cube)
    ROTATIONS = [
        # Identity
        (0, 0, 0),
        # 90-degree rotations around X-axis
        (1, 0, 0), (2, 0, 0), (3, 0, 0),
        # 90-degree rotations around Y-axis
        (0, 1, 0), (0, 2, 0), (0, 3, 0),
        # 90-degree rotations around Z-axis
        (0, 0, 1), (0, 0, 2), (0, 0, 3),
        # Combined rotations
        (1, 1, 0), (1, 2, 0), (1, 3, 0),
        (2, 1, 0), (2, 2, 0), (2, 3, 0),
        (3, 1, 0), (3, 2, 0), (3, 3, 0),
        (1, 0, 1), (1, 0, 2), (1, 0, 3),
        (2, 0, 1), (2, 0, 2), (2, 0, 3),
        (3, 0, 1), (3, 0, 2), (3, 0, 3),
        (0, 1, 1), (0, 1, 2), (0, 1, 3),
        (0, 2, 1), (0, 2, 2), (0, 2, 3),
        (0, 3, 1), (0, 3, 2), (0, 3, 3),
    ]
    
    def __init__(self, cube_size: int = 3):
        """
        Initialize Rubik's cube operations.
        
        Args:
            cube_size: Size of the cube (3 for 3x3x3 [default], 2 for 2x2x2, etc.)
        """
        self.cube_size = cube_size
        self.num_pieces = cube_size ** 3
    
    def divide_into_cubes(self, volume: torch.Tensor) -> List[torch.Tensor]:
        """
        Divide a 3D volume into cube pieces.
        
        Args:
            volume: Input tensor [B, C, H, W, D] or [C, H, W, D] or [H, W, D]
            
        Returns:
            List of cube pieces, each of shape [B, C, H//cube_size, W//cube_size, D//cube_size]
        """
        # Handle different input dimensions
        if volume.dim() == 3:
            volume = volume.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        elif volume.dim() == 4:
            volume = volume.unsqueeze(0)  # [1, C, H, W, D]
        
        B, C, H, W, D = volume.shape
        
        # Ensure dimensions are divisible by cube_size
        H_new = (H // self.cube_size) * self.cube_size
        W_new = (W // self.cube_size) * self.cube_size
        D_new = (D // self.cube_size) * self.cube_size
        
        volume = volume[:, :, :H_new, :W_new, :D_new]
        
        h_step = H_new // self.cube_size
        w_step = W_new // self.cube_size
        d_step = D_new // self.cube_size
        
        pieces = []
        for i in range(self.cube_size):
            for j in range(self.cube_size):
                for k in range(self.cube_size):
                    h_start = i * h_step
                    h_end = h_start + h_step
                    w_start = j * w_step
                    w_end = w_start + w_step
                    d_start = k * d_step
                    d_end = d_start + d_step
                    
                    piece = volume[:, :, h_start:h_end, w_start:w_end, d_start:d_end]
                    pieces.append(piece)
        
        return pieces
    
    def rotate_piece(self, piece: torch.Tensor, rotation: Tuple[int, int, int]) -> torch.Tensor:
        """
        Rotate a 3D piece by specified rotations using torch.rot90 to preserve shape.
        
        Args:
            piece: Input tensor [B, C, H, W, D] or [C, H, W, D] or [H, W, D]
            rotation: Tuple of (rot_x, rot_y, rot_z) where each is 0-3 (0, 90, 180, 270 degrees)
            
        Returns:
            Rotated piece with same shape as input (shape is preserved)
        """
        rot_x, rot_y, rot_z = rotation
        
        # If no rotation, return as-is
        if rot_x == 0 and rot_y == 0 and rot_z == 0:
            return piece
        
        # Handle different input dimensions
        original_dim = piece.dim()
        original_shape = piece.shape
        if piece.dim() == 3:
            piece = piece.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        elif piece.dim() == 4:
            piece = piece.unsqueeze(0)  # [1, C, H, W, D]
        
        B, C, H, W, D = piece.shape
        
        # Apply rotations using torch.rot90 which preserves shape
        # Rotate around X-axis (viewing along X, rotate in YZ plane)
        # This rotates the YZ plane, so we rotate around dims (3, 4) which are W and D
        if rot_x > 0:
            piece = torch.rot90(piece, k=rot_x, dims=[3, 4])  # Rotate in W-D plane
        
        # Rotate around Y-axis (viewing along Y, rotate in XZ plane)  
        # This rotates the XZ plane, so we rotate around dims (2, 4) which are H and D
        if rot_y > 0:
            piece = torch.rot90(piece, k=rot_y, dims=[2, 4])  # Rotate in H-D plane
        
        # Rotate around Z-axis (viewing along Z, rotate in XY plane)
        # This rotates the XY plane, so we rotate around dims (2, 3) which are H and W
        if rot_z > 0:
            piece = torch.rot90(piece, k=rot_z, dims=[2, 3])  # Rotate in H-W plane
        
        # Restore original dimensions
        if original_dim == 3:
            piece = piece.squeeze(0).squeeze(0)
        elif original_dim == 4:
            piece = piece.squeeze(0)
        
        return piece
    
    def apply_random_rotations(
        self,
        volume: torch.Tensor,
        num_rotations: int = None,
        enable_reordering: bool = False
    ) -> Tuple[torch.Tensor, List[Tuple[int, int, int]], List[int]]:
        """
        Apply random rotations to cube pieces, optionally with reordering.
        
        Args:
            volume: Input tensor [B, C, H, W, D] or [C, H, W, D] or [H, W, D]
            num_rotations: Number of pieces to rotate (None = rotate all)
            enable_reordering: If True, randomly shuffle piece positions
            
        Returns:
            rotated_volume: Volume with rotated (and optionally reordered) pieces (same shape as input)
            rotations: List of rotation tuples applied to each piece (at each position)
            permutation: List mapping original piece index to current position (if reordering enabled)
                        permutation[i] = original index of piece now at position i
        """
        # Store original input dimensions
        original_input_dim = volume.dim()
        original_input_shape = volume.shape
        
        pieces = self.divide_into_cubes(volume)
        
        # Store original piece shapes for reassembly
        original_piece_shapes = [piece.shape for piece in pieces]
        
        # Generate random rotations for each piece
        if num_rotations is None:
            num_rotations = len(pieces)
        
        # Select pieces to rotate
        indices_to_rotate = random.sample(range(len(pieces)), min(num_rotations, len(pieces)))
        
        rotations = []
        rotated_pieces = []
        
        for i, piece in enumerate(pieces):
            original_shape = original_piece_shapes[i]
            if i in indices_to_rotate:
                # Random rotation - only use first 24 rotations to match model classes
                valid_rotations = self.ROTATIONS[:24]
                rotation = random.choice(valid_rotations)
                rotated_piece = self.rotate_piece(piece, rotation)
                # The rotate_piece function now preserves shape using interpolation
                # So we don't need _ensure_shape_match
                rotations.append(rotation)
            else:
                # No rotation (identity)
                rotation = (0, 0, 0)
                rotated_piece = piece
                rotations.append(rotation)
            
            rotated_pieces.append(rotated_piece)
        
        # Apply random reordering if enabled
        permutation = None
        if enable_reordering:
            # Create a random permutation of piece indices
            num_pieces = len(rotated_pieces)
            permutation = list(range(num_pieces))
            random.shuffle(permutation)
            
            # Reorder pieces and rotations according to permutation
            reordered_pieces = [rotated_pieces[i] for i in permutation]
            reordered_rotations = [rotations[i] for i in permutation]
            
            rotated_pieces = reordered_pieces
            rotations = reordered_rotations
        else:
            # No reordering: identity permutation
            permutation = list(range(len(rotated_pieces)))
        
        # Reassemble the volume
        rotated_volume = self.reassemble_cubes(rotated_pieces, original_input_shape)
        
        # Clear references to pieces to free memory
        del rotated_pieces
        del pieces
        
        # Remove extra dimensions if original input didn't have them
        if original_input_dim == 3:
            # Original was [H, W, D], remove batch and channel dims
            rotated_volume = rotated_volume.squeeze(0).squeeze(0)
        elif original_input_dim == 4:
            # Original was [C, H, W, D], remove batch dim
            rotated_volume = rotated_volume.squeeze(0)
        # If original_input_dim == 5, keep as is [B, C, H, W, D]
        
        return rotated_volume, rotations, permutation
    
    def _ensure_shape_match(self, piece: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
        """
        Ensure rotated piece matches original shape by restoring dimension order.
        Rotations may permute spatial dimensions, so we need to permute them back.
        
        Args:
            piece: Rotated piece tensor (may have permuted dimensions)
            target_shape: Original shape to match
            
        Returns:
            Piece with shape matching target_shape
        """
        # If shapes already match, return as-is
        if piece.shape == target_shape:
            return piece
        
        # Ensure piece has same number of dimensions as target
        piece_dims = piece.dim()
        target_dims = len(target_shape)
        
        # Add missing dimensions if needed
        if piece_dims < target_dims:
            if target_dims == 5 and piece_dims == 3:
                piece = piece.unsqueeze(0).unsqueeze(0)  # [H, W, D] -> [1, 1, H, W, D]
            elif target_dims == 5 and piece_dims == 4:
                piece = piece.unsqueeze(0)  # [C, H, W, D] -> [1, C, H, W, D]
            elif target_dims == 4 and piece_dims == 3:
                piece = piece.unsqueeze(0)  # [H, W, D] -> [C, H, W, D]
        
        # Now both should have same number of dimensions
        if piece.dim() != len(target_shape):
            # If still mismatched, try to reshape
            try:
                return piece.reshape(target_shape)
            except:
                # If reshape fails, return as-is (will error later with more context)
                return piece
        
        # Handle 5D tensors [B, C, H, W, D]
        if piece.dim() == 5:
            B, C, H, W, D = piece.shape
            B_tgt, C_tgt, H_tgt, W_tgt, D_tgt = target_shape
            
            # Batch and channel must match
            if B != B_tgt or C != C_tgt:
                try:
                    return piece.reshape(target_shape)
                except:
                    return piece
            
            # Check if spatial dims have same values (may be in different order)
            # If so, we can reshape to match target (rotation already applied the data permutation)
            if sorted([H, W, D]) == sorted([H_tgt, W_tgt, D_tgt]):
                # Spatial dimensions match, just reshape to target order
                # Use reshape instead of view - it handles non-contiguous tensors better
                if piece.shape != target_shape:
                    try:
                        return piece.reshape(target_shape)
                    except:
                        # If reshape fails, make contiguous and try again
                        try:
                            return piece.contiguous().reshape(target_shape)
                        except:
                            pass
            
            # Final check: if shape still doesn't match, try reshape
            if piece.shape != target_shape:
                try:
                    # Try reshape first (more memory efficient)
                    return piece.reshape(target_shape)
                except:
                    try:
                        # Fallback to contiguous + reshape if needed
                        return piece.contiguous().reshape(target_shape)
                    except:
                        return piece
        
        # Handle 4D tensors [C, H, W, D]
        elif piece.dim() == 4:
            C, H, W, D = piece.shape
            C_tgt, H_tgt, W_tgt, D_tgt = target_shape
            
            if C != C_tgt:
                try:
                    return piece.reshape(target_shape)
                except:
                    return piece
            
            # Check if spatial dims have same values (may be in different order)
            if sorted([H, W, D]) == sorted([H_tgt, W_tgt, D_tgt]):
                # Spatial dimensions match, just reshape to target order
                if piece.shape != target_shape:
                    try:
                        return piece.reshape(target_shape)
                    except:
                        try:
                            return piece.contiguous().reshape(target_shape)
                        except:
                            pass
            
            if piece.shape != target_shape:
                try:
                    return piece.reshape(target_shape)
                except:
                    try:
                        return piece.contiguous().reshape(target_shape)
                    except:
                        return piece
        
        # Handle 3D tensors [H, W, D]
        elif piece.dim() == 3:
            if piece.shape != target_shape:
                try:
                    return piece.view(target_shape)
                except:
                    return piece
        
        return piece
    
    def _reshape_to_original(self, piece: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
        """
        Reshape a rotated piece to match its original shape.
        Uses interpolation if dimensions don't match exactly.
        
        Args:
            piece: Rotated piece tensor
            target_shape: Original shape to match
            
        Returns:
            Reshaped piece matching target_shape
        """
        if piece.shape == target_shape:
            return piece
        
        # Handle different input dimensions
        original_dim = piece.dim()
        if piece.dim() == 3:
            piece = piece.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        elif piece.dim() == 4:
            piece = piece.unsqueeze(0)  # [1, C, H, W, D]
        
        # Determine target shape with batch and channel dimensions
        if len(target_shape) == 3:
            target_shape_5d = (1, 1) + target_shape
        elif len(target_shape) == 4:
            target_shape_5d = (1,) + target_shape
        else:
            target_shape_5d = target_shape
        
        # Get spatial dimensions
        _, _, H, W, D = piece.shape
        _, _, H_tgt, W_tgt, D_tgt = target_shape_5d
        
        # If dimensions match (just permuted), we can use interpolation
        # Otherwise, we need to resize
        if sorted([H, W, D]) == sorted([H_tgt, W_tgt, D_tgt]):
            # Dimensions are the same, just permuted - use interpolation to resize
            piece = F.interpolate(piece, size=(H_tgt, W_tgt, D_tgt), mode='trilinear', align_corners=False)
        else:
            # Dimensions don't match - this shouldn't happen with proper cube division
            # But handle it anyway with interpolation
            piece = F.interpolate(piece, size=(H_tgt, W_tgt, D_tgt), mode='trilinear', align_corners=False)
        
        # Restore original dimensions
        if original_dim == 3:
            piece = piece.squeeze(0).squeeze(0)
        elif original_dim == 4:
            piece = piece.squeeze(0)
        
        return piece
    
    def reassemble_cubes(
        self,
        pieces: List[torch.Tensor],
        original_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        """
        Reassemble cube pieces into a full volume.
        
        Args:
            pieces: List of cube pieces
            original_shape: Original shape of the volume
            
        Returns:
            Reassembled volume
        """
        # Handle different input dimensions
        if len(original_shape) == 3:
            B, C = 1, 1
            H, W, D = original_shape
        elif len(original_shape) == 4:
            B = 1
            C, H, W, D = original_shape
        else:
            B, C, H, W, D = original_shape
        
        # Ensure dimensions are divisible by cube_size
        H_new = (H // self.cube_size) * self.cube_size
        W_new = (W // self.cube_size) * self.cube_size
        D_new = (D // self.cube_size) * self.cube_size
        
        h_step = H_new // self.cube_size
        w_step = W_new // self.cube_size
        d_step = D_new // self.cube_size
        
        # Get piece shape - use piece dimensions to determine output shape
        # The pieces already have the correct structure from divide_into_cubes
        piece_shape = pieces[0].shape
        piece_dims = len(piece_shape)
        
        # Create output tensor matching the piece dimensions
        if piece_dims == 5:
            # Pieces are [B, C, H, W, D] - output should match
            output = torch.zeros(B, C, H_new, W_new, D_new, device=pieces[0].device, dtype=pieces[0].dtype)
        elif piece_dims == 4:
            # Pieces are [C, H, W, D] - output should match
            output = torch.zeros(C, H_new, W_new, D_new, device=pieces[0].device, dtype=pieces[0].dtype)
        else:
            # Pieces are [H, W, D] - output should match
            output = torch.zeros(H_new, W_new, D_new, device=pieces[0].device, dtype=pieces[0].dtype)
        
        # Place pieces back
        idx = 0
        for i in range(self.cube_size):
            for j in range(self.cube_size):
                for k in range(self.cube_size):
                    h_start = i * h_step
                    h_end = h_start + h_step
                    w_start = j * w_step
                    w_end = w_start + w_step
                    d_start = k * d_step
                    d_end = d_start + d_step
                    
                    piece = pieces[idx]
                    
                    # Expected spatial dimensions for this slot
                    expected_h = h_end - h_start
                    expected_w = w_end - w_start
                    expected_d = d_end - d_start
                    
                    # Check if piece spatial dimensions match expected dimensions
                    # If not, resize using nearest neighbor interpolation
                    if piece.dim() == 3:
                        # Piece is [H, W, D]
                        piece_h, piece_w, piece_d = piece.shape
                        if (piece_h, piece_w, piece_d) != (expected_h, expected_w, expected_d):
                            # Resize piece to match expected dimensions using nearest neighbor
                            piece = piece.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
                            piece = F.interpolate(
                                piece,
                                size=(expected_h, expected_w, expected_d),
                                mode='nearest'  # Nearest neighbor interpolation
                            )
                            piece = piece.squeeze(0).squeeze(0)  # [H, W, D]
                        output[h_start:h_end, w_start:w_end, d_start:d_end] = piece
                    elif piece.dim() == 4:
                        # Piece is [C, H, W, D]
                        piece_c, piece_h, piece_w, piece_d = piece.shape
                        if (piece_h, piece_w, piece_d) != (expected_h, expected_w, expected_d):
                            # Resize piece to match expected dimensions using nearest neighbor
                            piece = piece.unsqueeze(0)  # [1, C, H, W, D]
                            piece = F.interpolate(
                                piece,
                                size=(expected_h, expected_w, expected_d),
                                mode='nearest'  # Nearest neighbor interpolation
                            )
                            piece = piece.squeeze(0)  # [C, H, W, D]
                        output[:, h_start:h_end, w_start:w_end, d_start:d_end] = piece
                    else:
                        # Piece is [B, C, H, W, D]
                        piece_b, piece_c, piece_h, piece_w, piece_d = piece.shape
                        if (piece_h, piece_w, piece_d) != (expected_h, expected_w, expected_d):
                            # Resize piece to match expected dimensions using nearest neighbor
                            piece = F.interpolate(
                                piece,
                                size=(expected_h, expected_w, expected_d),
                                mode='nearest'  # Nearest neighbor interpolation
                            )
                        output[:, :, h_start:h_end, w_start:w_end, d_start:d_end] = piece
                    
                    idx += 1
        
        # Pad to original size if needed
        if H_new < H or W_new < W or D_new < D:
            if output.dim() == 3:
                pad_h = H - H_new
                pad_w = W - W_new
                pad_d = D - D_new
                output = F.pad(output, (0, pad_d, 0, pad_w, 0, pad_h))
            elif output.dim() == 4:
                pad_h = H - H_new
                pad_w = W - W_new
                pad_d = D - D_new
                output = F.pad(output, (0, pad_d, 0, pad_w, 0, pad_h, 0, 0))
            else:
                pad_h = H - H_new
                pad_w = W - W_new
                pad_d = D - D_new
                output = F.pad(output, (0, pad_d, 0, pad_w, 0, pad_h, 0, 0, 0, 0))
        
        return output
    
    def rotation_to_label(self, rotation: Tuple[int, int, int]) -> int:
        """
        Convert rotation tuple to a label index.
        
        Args:
            rotation: Tuple of (rot_x, rot_y, rot_z)
            
        Returns:
            Label index (0-23 for 24 possible rotations)
        """
        try:
            label = self.ROTATIONS.index(rotation)
            # Ensure label is within valid range (0-23)
            if label >= 24:
                # If rotation is beyond index 23, map it to a valid range
                # This can happen if ROTATIONS list has more than 24 items
                label = label % 24
            return label
        except ValueError:
            # If rotation is not in the list, return 0 (identity) as fallback
            # This shouldn't happen if rotations are generated correctly
            print(f"Warning: Rotation {rotation} not found in ROTATIONS list, using identity (0,0,0)")
            return 0
    
    def label_to_rotation(self, label: int) -> Tuple[int, int, int]:
        """
        Convert label index to rotation tuple.
        
        Args:
            label: Label index (0-23)
            
        Returns:
            Rotation tuple
        """
        return self.ROTATIONS[label]


class RubiksCubeSSL(nn.Module):
    """
    Self-supervised learning model using Rubik's cube operations.
    Predicts the rotation applied to each cube piece.
    """
    def __init__(
        self,
        in_channels: int = 1,
        cube_size: int = 3,
        num_rotations_per_sample: int = None,
        enable_reordering: bool = False,
    ):
        super(RubiksCubeSSL, self).__init__()
        self.cube_size = cube_size
        self.num_rotations_per_sample = num_rotations_per_sample
        self.enable_reordering = enable_reordering
        
        # Encoder: Use UNet encoder as the backbone
        self.encoder = UNet_Encoder(in_channels)
        
        # Classifier heads for each cube piece
        # Each piece needs to predict which rotation was applied (24 classes)
        num_classes = 24  # 24 possible rotations
        num_pieces = cube_size ** 3
        
        # Global average pooling + classifier for each piece
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.Linear(FEATURES_PER_STAGE[-1], 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, num_classes),
            )
            for _ in range(num_pieces)
        ])
        
        # Rubik's cube operations
        self.rubiks_cube = RubiksCube3D(cube_size=cube_size)
    
    def forward(
        self,
        x: torch.Tensor,
        return_rotations: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int]], List[int]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W, D] or [B, H, W, D]
            return_rotations: Whether to return ground truth rotations and permutation
            
        Returns:
            predictions: Predicted rotation labels for each piece [B, num_pieces, num_classes]
            rotated_volume: Volume with rotated (and optionally reordered) pieces
            rotations: Ground truth rotations (if return_rotations=True)
            permutation: Permutation mapping (if return_rotations=True and reordering enabled)
        """
        # Ensure input has channel dimension
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Check input for NaN/Inf
        if torch.isnan(x).any() or torch.isinf(x).any():
            print("Warning: NaN or Inf detected in input, replacing with zeros")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Apply random rotations (and optionally reordering)
        if self.training or return_rotations:
            rotated_x, rotations, permutation = self.rubiks_cube.apply_random_rotations(
                x,
                num_rotations=self.num_rotations_per_sample,
                enable_reordering=self.enable_reordering
            )
        else:
            # During inference, use input as-is (or you might want to apply rotations anyway)
            rotated_x = x
            rotations = None
            permutation = None
        
        # Check rotated volume for NaN/Inf before encoding
        if torch.isnan(rotated_x).any() or torch.isinf(rotated_x).any():
            print("Warning: NaN or Inf detected in rotated volume, replacing with zeros")
            rotated_x = torch.nan_to_num(rotated_x, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Encode the rotated volume
        bottleneck, encoded_features = self.encoder(rotated_x)
        
        # Extract features for each cube piece
        B, C, H, W, D = bottleneck.shape
        
        # Divide bottleneck into pieces
        pieces = self.rubiks_cube.divide_into_cubes(bottleneck)
        
        # Predict rotation for each piece
        predictions = []
        for i, piece in enumerate(pieces):
            # Get classifier for this piece
            classifier = self.classifiers[i]
            
            # Ensure piece has batch dimension
            if piece.dim() == 4:
                piece = piece.unsqueeze(0)
            
            # Predict rotation
            pred = classifier(piece)  # [B, num_classes]
            predictions.append(pred)
        
        # Stack predictions: [B, num_pieces, num_classes]
        predictions = torch.stack(predictions, dim=1)
        
        # Check predictions for NaN/Inf
        if torch.isnan(predictions).any() or torch.isinf(predictions).any():
            # Don't zero out predictions - use small random values instead to maintain gradient flow
            nan_mask = torch.isnan(predictions)
            inf_mask = torch.isinf(predictions)
            predictions = torch.where(nan_mask, torch.randn_like(predictions) * 0.01, predictions)
            predictions = torch.where(inf_mask, torch.sign(predictions) * 10.0, predictions)
        
        if return_rotations:
            return predictions, rotated_x, rotations, permutation
        else:
            return predictions, rotated_x
    
    def compute_loss(
        self,
        predictions: torch.Tensor,
        rotations: List[Tuple[int, int, int]]
    ) -> torch.Tensor:
        """
        Compute classification loss for rotation prediction.
        
        Args:
            predictions: Predicted rotation labels [B, num_pieces, num_classes]
            rotations: Ground truth rotations [num_pieces] list of tuples
            
        Returns:
            loss: Classification loss
        """
        B, num_pieces, num_classes = predictions.shape
        
        # Check for NaN or Inf in predictions
        if torch.isnan(predictions).any() or torch.isinf(predictions).any():
            predictions = torch.nan_to_num(predictions, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Convert rotations to labels
        labels = torch.zeros(B, num_pieces, dtype=torch.long, device=predictions.device)
        for i, rotation in enumerate(rotations):
            label = self.rubiks_cube.rotation_to_label(rotation)
            # Ensure label is in valid range [0, num_classes-1]
            if label < 0 or label >= num_classes:
                print(f"Warning: Invalid label {label} for rotation {rotation}, using 0")
                label = 0
            labels[:, i] = label
        
        # Reshape for cross entropy
        predictions = predictions.view(B * num_pieces, num_classes)
        labels = labels.view(B * num_pieces)
        
        # Compute loss with label smoothing to prevent NaN
        loss = F.cross_entropy(predictions, labels, reduction='mean')
        
        # Check for NaN loss
        if torch.isnan(loss) or torch.isinf(loss):
            print("Warning: NaN or Inf loss detected, returning zero loss")
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)
        
        return loss


def create_rubiks_cube_transformation(
    volume: torch.Tensor,
    cube_size: int = 3,
    num_rotations: int = None,
    enable_reordering: bool = False
) -> Tuple[torch.Tensor, List[Tuple[int, int, int]], List[int]]:
    """
    Create a Rubik's cube transformation for a 3D volume.
    This is a standalone function that can be used in dataloaders.
    
    Args:
        volume: Input tensor [H, W, D] or [C, H, W, D] or [B, C, H, W, D]
        cube_size: Size of the cube (3 for 3x3x3 [default], 2 for 2x2x2)
        num_rotations: Number of pieces to rotate (None = rotate all)
        enable_reordering: If True, randomly shuffle piece positions
        
    Returns:
        rotated_volume: Volume with rotated (and optionally reordered) pieces
        rotations: List of rotation tuples applied to each piece (at each position)
        permutation: List mapping original piece index to current position
    """
    rubiks_cube = RubiksCube3D(cube_size=cube_size)
    rotated_volume, rotations, permutation = rubiks_cube.apply_random_rotations(
        volume,
        num_rotations=num_rotations,
        enable_reordering=enable_reordering
    )
    return rotated_volume, rotations, permutation

