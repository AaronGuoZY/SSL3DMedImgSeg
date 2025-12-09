import torch
import torch.nn as nn
import torch.nn.functional as F

# ----- global architecture specs -----
FEATURES_PER_STAGE = [32, 64, 128, 256, 320, 320]
KERNEL_SIZES = [[3,3,3]] * 6
STRIDES = [[1,1,1],
           [2,2,2],
           [2,2,2],
           [2,2,2],
           [2,2,2],
           [2,1,2]]
N_CONV_PER_STAGE = [2] * 6
N_CONV_PER_STAGE_DECODER = [2] * 5

class UNet_Encoder(nn.Module):
    def __init__(self, in_channels):
        super(UNet_Encoder, self).__init__()
        # ---------------- Encoder ----------------
        features_per_stage = FEATURES_PER_STAGE
        kernel_sizes = KERNEL_SIZES
        strides = STRIDES
        n_conv_per_stage = N_CONV_PER_STAGE
        n_conv_per_stage_decoder = N_CONV_PER_STAGE_DECODER

        self.encoder = nn.ModuleList()
        self.pools = nn.ModuleList()
        # ---------------- Encoder ----------------
        for i in range(len(features_per_stage)):
            if i == 0:
                in_ch = in_channels
                out_ch = features_per_stage[i]
            else:
                in_ch = features_per_stage[i - 1]
                out_ch = features_per_stage[i]

            cur_layers = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=kernel_sizes[i], stride=[1,1,1], padding="same"),
                nn.InstanceNorm3d(out_ch),
                nn.LeakyReLU(),
                nn.Conv3d(out_ch, out_ch, kernel_size=kernel_sizes[i], stride=[1,1,1], padding="same"),
                nn.InstanceNorm3d(out_ch),
                nn.LeakyReLU()
            )
            self.encoder.append(cur_layers)

            # maxpool layer
            if i < len(features_per_stage) - 1:
                self.pools.append(nn.MaxPool3d(kernel_size=2, stride=2))
    def forward(self, x):
        # print("UNet input shape: ", x.shape)
        # add the channel dimension (the first dim)
        if x.dim() == 4:
            x = x.unsqueeze(1)
        # encoder
        encoded_features = []
        for i, layer in enumerate(self.encoder):
            # print("Current input shape: ", x.shape)
            x = layer(x)
            encoded_features.append(x)
            if i < len(self.encoder) - 1:
                x = self.pools[i](x)
        return x, encoded_features


class UNet_Decoder(nn.Module):
    def __init__(self, in_channels, out_channels, encoded_features):
        super(UNet_Decoder, self).__init__()
        self.encoded_features = encoded_features
        # ---------------- Encoder ----------------
        features_per_stage = FEATURES_PER_STAGE
        kernel_sizes = KERNEL_SIZES
        strides = STRIDES
        n_conv_per_stage = N_CONV_PER_STAGE
        n_conv_per_stage_decoder = N_CONV_PER_STAGE_DECODER
        strides = STRIDES
        n_conv_per_stage = N_CONV_PER_STAGE
        n_conv_per_stage_decoder = N_CONV_PER_STAGE_DECODER
        self.decoder = nn.ModuleList()
        self.upconv = nn.ModuleList()
        # ---------------- Decoder ----------------
        for i in range(len(features_per_stage)-2, -1, -1):
            cur_upconv = nn.ConvTranspose3d(in_channels=features_per_stage[i+1], out_channels=features_per_stage[i], kernel_size=2, stride=2)
            self.upconv.append(cur_upconv)
            cur_layers = nn.Sequential(
                # this is the concatenation step that will be handled in the forward function
                nn.Conv3d(features_per_stage[i]*2, features_per_stage[i], kernel_size=3, padding="same"),
                nn.InstanceNorm3d(features_per_stage[i]),
                nn.LeakyReLU(),
                nn.Conv3d(features_per_stage[i], features_per_stage[i], kernel_size=3, padding="same"),
                nn.InstanceNorm3d(features_per_stage[i]),
                nn.LeakyReLU()
            )
            self.decoder.append(cur_layers)
        # add the last convolution layers with out_channel set to the number of classes, and activation using softmax
        self.final_conv = nn.Sequential(
            nn.Conv3d(features_per_stage[0], features_per_stage[0], kernel_size=1, padding="same"),
            nn.LeakyReLU(),
            nn.Conv3d(features_per_stage[0], features_per_stage[0], kernel_size=1, padding="same"),
            nn.LeakyReLU(),
            nn.Conv3d(features_per_stage[0], out_channels, kernel_size=1, padding="same"),
            # nn.Softmax(dim=1)
        )
    def forward(self, x, prev_encoded_features=None):
        # decoder
        for i, layer in enumerate(self.decoder):
            x = self.upconv[i](x)
            
            # Get the skip connection
            if not prev_encoded_features:
                skip = encoded_features[-i-2]
            else:
                skip = prev_encoded_features[-i-2]
            
            # Handle dimension mismatch: crop or pad skip connection to match upsampled size
            # This can happen due to rounding in pooling operations
            if x.shape[2:] != skip.shape[2:]:
                # Calculate crop/pad needed for each spatial dimension
                target_shape = x.shape[2:]
                skip_shape = skip.shape[2:]
                
                # Crop skip connection to match upsampled size (prefer cropping over padding)
                crop_slices = []
                for dim_idx in range(3):  # H, W, D
                    target_size = target_shape[dim_idx]
                    skip_size = skip_shape[dim_idx]
                    if target_size < skip_size:
                        # Crop skip connection
                        diff = skip_size - target_size
                        start = diff // 2
                        end = skip_size - (diff - start)
                        crop_slices.append(slice(start, end))
                    else:
                        crop_slices.append(slice(None))
                
                # Apply cropping
                skip = skip[:, :, crop_slices[0], crop_slices[1], crop_slices[2]]
                
                # If still doesn't match (upsampled is larger), pad skip connection
                if x.shape[2:] != skip.shape[2:]:
                    pad_dims = []
                    for dim_idx in range(3):
                        target_size = target_shape[dim_idx]
                        skip_size = skip.shape[2 + dim_idx]
                        if target_size > skip_size:
                            diff = target_size - skip_size
                            pad_before = diff // 2
                            pad_after = diff - pad_before
                            pad_dims.extend([pad_before, pad_after])
                        else:
                            pad_dims.extend([0, 0])
                    
                    # Pad: (pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_back)
                    # But F.pad expects: (pad_D_back, pad_D_front, pad_H_bottom, pad_H_top, pad_W_right, pad_W_left)
                    pad_dims_reordered = [pad_dims[4], pad_dims[5], pad_dims[2], pad_dims[3], pad_dims[0], pad_dims[1]]
                    skip = F.pad(skip, pad_dims_reordered, mode='constant', value=0)
            
            x = torch.cat([x, skip], dim=1)
            # print(f"Shape after concatenation: {x.shape}")
            x = self.decoder[i](x)

        x = self.final_conv(x)
        
        return x


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNet, self).__init__()
        self.encoder = UNet_Encoder(in_channels)
        self.decoder = UNet_Decoder(320, out_channels, None)
    def forward(self, x):
        x, encoded_features = self.encoder(x)
        x = self.decoder(x, encoded_features)
        return x, encoded_features