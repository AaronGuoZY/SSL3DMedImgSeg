import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List
import sys
import os

# Add parent directory to path to import model
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from model import UNet_Encoder, UNet_Decoder, FEATURES_PER_STAGE


class MaskedAutoencoder3D(nn.Module):
    """
    Masked Autoencoder for 3D CT images.
    Based on MAE (Masked Autoencoders) but adapted for 3D medical images.
    """
    def __init__(
        self,
        in_channels: int = 1,
        mask_ratio: float = 0.75,
        patch_size: Tuple[int, int, int] = (16, 16, 16),
        norm_pix_loss: bool = True,
    ):
        super(MaskedAutoencoder3D, self).__init__()
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.norm_pix_loss = norm_pix_loss
        
        # Encoder: Use UNet encoder as the backbone
        self.encoder = UNet_Encoder(in_channels)
        
        # Decoder: Use UNet decoder but modify output to reconstruct patches
        # The decoder will output the same number of channels as input
        self.decoder = UNet_Decoder(FEATURES_PER_STAGE[-1], in_channels, None)
        
        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, FEATURES_PER_STAGE[-1]))
        
    def random_masking(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Randomly mask patches in the input volume.
        
        Args:
            x: Input tensor of shape [B, C, H, W, D]
            
        Returns:
            x_masked: Masked input
            mask: Binary mask (1 for visible, 0 for masked)
            ids_restore: Indices to restore original order
        """
        B, C, H, W, D = x.shape
        ph, pw, pd = self.patch_size
        
        # Calculate number of patches
        n_patches_h = H // ph
        n_patches_w = W // pw
        n_patches_d = D // pd
        n_patches = n_patches_h * n_patches_w * n_patches_d
        
        # Generate random mask
        len_keep = int(n_patches * (1 - self.mask_ratio))
        noise = torch.rand(B, n_patches, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        ids_keep = ids_shuffle[:, :len_keep]
        mask = torch.ones(B, n_patches, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return mask, ids_keep, ids_restore
    
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert volume into patches.
        
        Args:
            x: Input tensor of shape [B, C, H, W, D]
            
        Returns:
            patches: Patches of shape [B, n_patches, C * ph * pw * pd]
        """
        B, C, H, W, D = x.shape
        ph, pw, pd = self.patch_size
        
        # Ensure dimensions are divisible by patch size
        H = (H // ph) * ph
        W = (W // pw) * pw
        D = (D // pd) * pd
        x = x[:, :, :H, :W, :D]
        
        n_patches_h = H // ph
        n_patches_w = W // pw
        n_patches_d = D // pd
        n_patches = n_patches_h * n_patches_w * n_patches_d
        
        # Reshape to patches
        x = x.reshape(B, C, n_patches_h, ph, n_patches_w, pw, n_patches_d, pd)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)  # [B, n_h, n_w, n_d, C, ph, pw, pd]
        x = x.reshape(B, n_patches, C * ph * pw * pd)
        
        return x
    
    def unpatchify(self, x: torch.Tensor, target_shape: Tuple[int, int, int]) -> torch.Tensor:
        """
        Convert patches back to volume.
        
        Args:
            x: Patches of shape [B, n_patches, C * ph * pw * pd]
            target_shape: Target shape (H, W, D)
            
        Returns:
            volume: Reconstructed volume of shape [B, C, H, W, D]
        """
        B, n_patches, patch_dim = x.shape
        ph, pw, pd = self.patch_size
        H, W, D = target_shape
        
        # Calculate number of patches
        n_patches_h = H // ph
        n_patches_w = W // pw
        n_patches_d = D // pd
        
        # Assume C = 1 for now (can be extended)
        C = patch_dim // (ph * pw * pd)
        
        # Reshape patches
        x = x.reshape(B, n_patches_h, n_patches_w, n_patches_d, C, ph, pw, pd)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)  # [B, C, n_h, ph, n_w, pw, n_d, pd]
        x = x.reshape(B, C, H, W, D)
        
        return x
    
    def forward_encoder(self, x: torch.Tensor, mask: torch.Tensor, ids_keep: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder with masking.
        
        Args:
            x: Input tensor [B, C, H, W, D]
            mask: Binary mask [B, n_patches]
            ids_keep: Indices of kept patches [B, len_keep]
            
        Returns:
            encoded: Encoded features
            encoded_features: Skip connections for decoder
        """
        # Encode the full volume
        bottleneck, encoded_features = self.encoder(x)
        
        return bottleneck, encoded_features
    
    def forward_decoder(self, x: torch.Tensor, encoded_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through decoder.
        
        Args:
            x: Bottleneck features [B, C, H, W, D]
            encoded_features: Skip connections from encoder
            
        Returns:
            reconstructed: Reconstructed volume [B, C, H, W, D]
        """
        reconstructed = self.decoder(x, encoded_features)
        return reconstructed
    
    def forward_loss(self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute loss between original and reconstructed images.
        
        Args:
            imgs: Original images [B, C, H, W, D]
            pred: Reconstructed images [B, C, H, W, D]
            mask: Binary mask [B, n_patches]
            
        Returns:
            loss: Reconstruction loss
            pred_masked: Predictions for masked patches only
        """
        target = imgs
        
        if self.norm_pix_loss:
            # Normalize target by mean and std
            mean = target.mean(dim=(2, 3, 4), keepdim=True)
            var = target.var(dim=(2, 3, 4), keepdim=True)
            target = (target - mean) / (var.sqrt() + 1e-6)
        
        # Patchify both target and prediction
        target_patches = self.patchify(target)
        pred_patches = self.patchify(pred)
        
        # Compute loss only on masked patches
        loss = (pred_patches - target_patches) ** 2
        loss = loss.mean(dim=-1)  # [B, n_patches]
        
        # Apply mask (1 for masked, 0 for visible)
        mask = mask.unsqueeze(-1)  # [B, n_patches, 1]
        loss = (loss * mask).sum() / mask.sum()  # Mean loss on masked patches
        
        return loss, pred_patches
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W, D]
            
        Returns:
            loss: Reconstruction loss
            pred: Reconstructed volume
            mask: Binary mask
        """
        # Ensure input has channel dimension
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Store original shape
        original_shape = x.shape[2:]  # (H, W, D)
        
        # Generate random mask
        mask, ids_keep, ids_restore = self.random_masking(x)
        
        # Create masked volume by setting masked patches to 0
        # First, patchify to apply mask
        x_patches = self.patchify(x)  # [B, n_patches, C * ph * pw * pd]
        
        # Apply mask (set masked patches to 0)
        mask_expanded = mask.unsqueeze(-1)  # [B, n_patches, 1]
        x_patches_masked = x_patches * (1 - mask_expanded)
        
        # Unpatchify to get masked volume for encoding
        x_masked = self.unpatchify(x_patches_masked, original_shape)
        
        # Forward through encoder
        bottleneck, encoded_features = self.forward_encoder(x_masked, mask, ids_keep)
        
        # Forward through decoder
        pred = self.forward_decoder(bottleneck, encoded_features)
        
        # Compute loss
        loss, pred_patches = self.forward_loss(x, pred, mask)
        
        return loss, pred, mask


class SimMIM3D(nn.Module):
    """
    SimMIM (Simple Masked Image Modeling) for 3D CT images.
    A simpler alternative to MAE that doesn't require patchification.
    """
    def __init__(
        self,
        in_channels: int = 1,
        mask_ratio: float = 0.6,
        mask_patch_size: Tuple[int, int, int] = (32, 32, 32),
    ):
        super(SimMIM3D, self).__init__()
        self.mask_ratio = mask_ratio
        self.mask_patch_size = mask_patch_size
        
        # Encoder: Use UNet encoder
        self.encoder = UNet_Encoder(in_channels)
        
        # Decoder: Simple decoder for reconstruction
        self.decoder = UNet_Decoder(FEATURES_PER_STAGE[-1], in_channels, None)
        
    def random_masking_3d(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Randomly mask 3D regions in the input volume.
        
        Args:
            x: Input tensor [B, C, H, W, D]
            
        Returns:
            x_masked: Masked input
            mask: Binary mask (1 for visible, 0 for masked)
        """
        B, C, H, W, D = x.shape
        mh, mw, md = self.mask_patch_size
        
        # Create mask
        mask = torch.ones(B, 1, H, W, D, device=x.device)
        
        # Calculate number of mask patches
        n_mask_h = H // mh
        n_mask_w = W // mw
        n_mask_d = D // md
        n_masks = n_mask_h * n_mask_w * n_mask_d
        
        # Randomly select masks to apply
        len_keep = int(n_masks * (1 - self.mask_ratio))
        for b in range(B):
            # Create indices for all mask positions
            mask_indices = torch.randperm(n_masks, device=x.device)[:len_keep]
            
            # Apply masks
            for idx in mask_indices:
                h_idx = idx // (n_mask_w * n_mask_d)
                w_idx = (idx % (n_mask_w * n_mask_d)) // n_mask_d
                d_idx = idx % n_mask_d
                
                h_start = h_idx * mh
                h_end = min(h_start + mh, H)
                w_start = w_idx * mw
                w_end = min(w_start + mw, W)
                d_start = d_idx * md
                d_end = min(d_start + md, D)
                
                mask[b, :, h_start:h_end, w_start:w_end, d_start:d_end] = 0
        
        # Apply mask to input (replace masked regions with 0)
        x_masked = x * mask
        
        return x_masked, mask
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W, D]
            
        Returns:
            loss: Reconstruction loss
            pred: Reconstructed volume
            mask: Binary mask
        """
        # Ensure input has channel dimension
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Generate random mask
        x_masked, mask = self.random_masking_3d(x)
        
        # Forward through encoder
        bottleneck, encoded_features = self.encoder(x_masked)
        
        # Forward through decoder
        pred = self.decoder(bottleneck, encoded_features)
        
        # Compute loss only on masked regions
        loss = F.mse_loss(pred * (1 - mask), x * (1 - mask))
        
        return loss, pred, mask

