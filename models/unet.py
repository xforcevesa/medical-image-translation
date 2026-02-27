"""
3D U-Net architecture for medical image translation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class ConvBlock(nn.Module):
    """Double convolution block"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DownBlock(nn.Module):
    """Downsampling block"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        conv_out = self.conv(x)
        pool_out = self.pool(conv_out)
        return conv_out, pool_out


class UpBlock(nn.Module):
    """Upsampling block with skip connection"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv = ConvBlock(out_channels * 2, out_channels)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        
        # Handle size mismatch
        diff_z = skip.size(2) - x.size(2)
        diff_y = skip.size(3) - x.size(3)
        diff_x = skip.size(4) - x.size(4)
        
        x = F.pad(x, [
            diff_x // 2, diff_x - diff_x // 2,
            diff_y // 2, diff_y - diff_y // 2,
            diff_z // 2, diff_z - diff_z // 2
        ])
        
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet3D(nn.Module):
    """
    3D U-Net for image-to-image translation
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        features: Base number of features in first layer
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 32
    ):
        super().__init__()
        
        # Encoder
        self.down1 = DownBlock(in_channels, features)
        self.down2 = DownBlock(features, features * 2)
        self.down3 = DownBlock(features * 2, features * 4)
        self.down4 = DownBlock(features * 4, features * 8)
        
        # Bottleneck
        self.bottleneck = ConvBlock(features * 8, features * 16)
        
        # Decoder
        self.up1 = UpBlock(features * 16, features * 8)
        self.up2 = UpBlock(features * 8, features * 4)
        self.up3 = UpBlock(features * 4, features * 2)
        self.up4 = UpBlock(features * 2, features)
        
        # Output
        self.out_conv = nn.Conv3d(features, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        skip1, x = self.down1(x)
        skip2, x = self.down2(x)
        skip3, x = self.down3(x)
        skip4, x = self.down4(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        x = self.up1(x, skip4)
        x = self.up2(x, skip3)
        x = self.up3(x, skip2)
        x = self.up4(x, skip1)
        
        return self.out_conv(x)


class ResidualBlock(nn.Module):
    """Residual block for improved gradient flow"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels)
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.conv(x))


class ResUNet3D(nn.Module):
    """
    3D Residual U-Net for medical image translation
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 32
    ):
        super().__init__()
        
        # Initial convolution
        self.init_conv = nn.Conv3d(in_channels, features, kernel_size=3, padding=1)
        
        # Encoder with residual blocks
        self.down1 = nn.Sequential(
            ResidualBlock(features),
            nn.MaxPool3d(2)
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(features, features * 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(features * 2),
            nn.ReLU(inplace=True),
            ResidualBlock(features * 2),
            nn.MaxPool3d(2)
        )
        self.down3 = nn.Sequential(
            nn.Conv3d(features * 2, features * 4, kernel_size=3, padding=1),
            nn.BatchNorm3d(features * 4),
            nn.ReLU(inplace=True),
            ResidualBlock(features * 4),
            nn.MaxPool3d(2)
        )
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv3d(features * 4, features * 8, kernel_size=3, padding=1),
            nn.BatchNorm3d(features * 8),
            nn.ReLU(inplace=True),
            ResidualBlock(features * 8),
            ResidualBlock(features * 8)
        )
        
        # Decoder
        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(features * 8, features * 4, kernel_size=2, stride=2),
            nn.BatchNorm3d(features * 4),
            nn.ReLU(inplace=True),
            ResidualBlock(features * 4)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(features * 4, features * 2, kernel_size=2, stride=2),
            nn.BatchNorm3d(features * 2),
            nn.ReLU(inplace=True),
            ResidualBlock(features * 2)
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(features * 2, features, kernel_size=2, stride=2),
            nn.BatchNorm3d(features),
            nn.ReLU(inplace=True),
            ResidualBlock(features)
        )
        
        # Output
        self.out_conv = nn.Conv3d(features, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_conv(x)
        
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        
        # Bottleneck
        x = self.bottleneck(d3)
        
        # Decoder with skip connections
        x = self.up3(x)
        x = x + d2  # Skip connection
        x = self.up2(x)
        x = x + d1  # Skip connection
        x = self.up1(x)
        
        return self.out_conv(x)
