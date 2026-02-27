"""
Pix2Pix GAN for medical image translation
Based on: Image-to-Image Translation with Conditional Adversarial Networks
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm and LeakyReLU"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
        use_batchnorm: bool = True
    ):
        super().__init__()
        layers = [
            nn.Conv3d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm3d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpsampleBlock(nn.Module):
    """Upsampling block with skip connection"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: bool = False
    ):
        super().__init__()
        layers = [
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout3d(0.5))
        
        self.up = nn.Sequential(*layers)
    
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
        
        return torch.cat([x, skip], dim=1)


class Generator(nn.Module):
    """
    Pix2Pix Generator (U-Net based)
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        num_filters: Number of filters in first layer
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_filters: int = 64
    ):
        super().__init__()
        
        # Encoder
        self.down1 = ConvBlock(in_channels, num_filters, use_batchnorm=False)
        self.down2 = ConvBlock(num_filters, num_filters * 2)
        self.down3 = ConvBlock(num_filters * 2, num_filters * 4)
        self.down4 = ConvBlock(num_filters * 4, num_filters * 8)
        self.down5 = ConvBlock(num_filters * 8, num_filters * 8)
        self.down6 = ConvBlock(num_filters * 8, num_filters * 8)
        self.down7 = ConvBlock(num_filters * 8, num_filters * 8)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv3d(num_filters * 8, num_filters * 8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(num_filters * 8),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.up0 = UpsampleBlock(num_filters * 8, num_filters * 8, dropout=True)
        self.up1 = UpsampleBlock(num_filters * 16, num_filters * 8, dropout=True)
        self.up2 = UpsampleBlock(num_filters * 16, num_filters * 8, dropout=True)
        self.up3 = UpsampleBlock(num_filters * 16, num_filters * 8)
        self.up4 = UpsampleBlock(num_filters * 16, num_filters * 4)
        self.up5 = UpsampleBlock(num_filters * 8, num_filters * 2)
        self.up6 = UpsampleBlock(num_filters * 4, num_filters)
        
        # Output
        self.out = nn.Sequential(
            nn.ConvTranspose3d(num_filters * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        
        # Bottleneck
        x = self.bottleneck(d7)
        
        # Decoder with skip connections
        x = self.up0(x, d7)
        x = self.up1(x, d6)
        x = self.up2(x, d5)
        x = self.up3(x, d4)
        x = self.up4(x, d3)
        x = self.up5(x, d2)
        x = self.up6(x, d1)
        
        return self.out(x)


class Discriminator(nn.Module):
    """
    Pix2Pix Discriminator (PatchGAN)
    
    Args:
        in_channels: Number of input channels (source + target)
        num_filters: Number of filters in first layer
    """
    
    def __init__(
        self,
        in_channels: int = 2,
        num_filters: int = 64
    ):
        super().__init__()
        
        self.net = nn.Sequential(
            # Layer 1: No BatchNorm
            nn.Conv3d(in_channels, num_filters, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 2
            nn.Conv3d(num_filters, num_filters * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(num_filters * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 3
            nn.Conv3d(num_filters * 2, num_filters * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(num_filters * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 4
            nn.Conv3d(num_filters * 4, num_filters * 8, kernel_size=4, stride=1, padding=1),
            nn.BatchNorm3d(num_filters * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Output
            nn.Conv3d(num_filters * 8, 1, kernel_size=4, stride=1, padding=1)
        )
    
    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = torch.cat([source, target], dim=1)
        return self.net(x)


class Pix2Pix3D(nn.Module):
    """
    Complete Pix2Pix model for 3D medical image translation
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_filters: int = 64,
        lambda_l1: float = 100.0,
        lambda_gan: float = 1.0
    ):
        super().__init__()
        
        self.generator = Generator(in_channels, out_channels, num_filters)
        self.discriminator = Discriminator(in_channels + out_channels, num_filters)
        
        self.lambda_l1 = lambda_l1
        self.lambda_gan = lambda_gan
        
        self.criterion_gan = nn.BCEWithLogitsLoss()
        self.criterion_l1 = nn.L1Loss()
    
    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return self.generator(source)
    
    def train_step(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        optimizer_g: torch.optim.Optimizer,
        optimizer_d: torch.optim.Optimizer,
        device: torch.device
    ) -> dict:
        """Single training step"""
        batch_size = source.size(0)
        real_label = torch.ones((batch_size, 1, 8, 8, 8), device=device)
        fake_label = torch.zeros((batch_size, 1, 8, 8, 8), device=device)
        
        # Train Discriminator
        optimizer_d.zero_grad()
        
        # Real loss
        pred_real = self.discriminator(source, target)
        loss_d_real = self.criterion_gan(pred_real, real_label)
        
        # Fake loss
        fake = self.generator(source)
        pred_fake = self.discriminator(source, fake.detach())
        loss_d_fake = self.criterion_gan(pred_fake, fake_label)
        
        loss_d = (loss_d_real + loss_d_fake) * 0.5
        loss_d.backward()
        optimizer_d.step()
        
        # Train Generator
        optimizer_g.zero_grad()
        
        # GAN loss
        pred_fake = self.discriminator(source, fake)
        loss_g_gan = self.criterion_gan(pred_fake, real_label)
        
        # L1 loss
        loss_g_l1 = self.criterion_l1(fake, target)
        
        loss_g = loss_g_gan * self.lambda_gan + loss_g_l1 * self.lambda_l1
        loss_g.backward()
        optimizer_g.step()
        
        return {
            'loss_d': loss_d.item(),
            'loss_g': loss_g.item(),
            'loss_g_gan': loss_g_gan.item(),
            'loss_g_l1': loss_g_l1.item()
        }
