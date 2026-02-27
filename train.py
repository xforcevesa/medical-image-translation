"""
Training script for Medical Image Translation
Supports: UNet3D, ResUNet3D, Pix2Pix3D
"""
import os
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR
from tqdm import tqdm
from omegaconf import OmegaConf

from data.dataset import create_dataloaders
from models import UNet3D, ResUNet3D, Pix2Pix3D
from utils import Logger, evaluate_metrics


def get_model(name: str, config):
    """Get model by name"""
    if name == 'unet':
        return UNet3D(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            features=config.model.num_filters
        )
    elif name == 'resunet':
        return ResUNet3D(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            features=config.model.num_filters
        )
    elif name == 'pix2pix':
        return Pix2Pix3D(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            num_filters=config.model.num_filters,
            lambda_l1=config.model.lambda_l1,
            lambda_gan=config.model.lambda_gan
        )
    else:
        raise ValueError(f"Unknown model: {name}")


def train_epoch(model, dataloader, optimizer, device, config, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for source, target in pbar:
        source = source.to(device)
        target = target.to(device)
        
        if config.model.name == 'pix2pix':
            optimizer_g, optimizer_d = optimizer
            metrics = model.train_step(
                source, target, optimizer_g, optimizer_d, device
            )
            loss = metrics['loss_g']
        else:
            optimizer.zero_grad()
            output = model(source)
            loss = nn.L1Loss()(output, target)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, device, config):
    """Validate model"""
    model.eval()
    total_metrics = {
        'psnr': 0, 'ssim': 0, 'mae': 0, 'mse': 0, 'ncc': 0
    }
    total_loss = 0
    
    for source, target in tqdm(dataloader, desc='Validation'):
        source = source.to(device)
        target = target.to(device)
        
        if config.model.name == 'pix2pix':
            output = model(source)
        else:
            output = model(source)
        
        loss = nn.L1Loss()(output, target)
        total_loss += loss.item()
        
        metrics = evaluate_metrics(output, target)
        for k, v in metrics.items():
            total_metrics[k] += v
    
    n = len(dataloader)
    avg_loss = total_loss / n
    avg_metrics = {k: v / n for k, v in total_metrics.items()}
    
    return avg_loss, avg_metrics


def main(config):
    """Main training function"""
    # Setup device
    device = torch.device(f'cuda:{config.device.gpu}' 
                         if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders
    print("Loading datasets...")
    train_loader, val_loader = create_dataloaders(
        brats_root=config.data.brats_root,
        upenn_root=config.data.upenn_root,
        source_modality=config.data.source_modality,
        target_modality=config.data.target_modality,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        image_size=tuple(config.data.image_size)
    )
    
    # Create model
    print(f"Creating {config.model.name} model...")
    model = get_model(config.model.name, config).to(device)
    
    # Create optimizers
    if config.model.name == 'pix2pix':
        optimizer_g = Adam(
            model.generator.parameters(),
            lr=config.training.learning_rate,
            betas=(config.training.beta1, config.training.beta2)
        )
        optimizer_d = Adam(
            model.discriminator.parameters(),
            lr=config.training.learning_rate,
            betas=(config.training.beta1, config.training.beta2)
        )
        optimizer = (optimizer_g, optimizer_d)
    else:
        optimizer = Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            betas=(config.training.beta1, config.training.beta2),
            weight_decay=config.training.weight_decay
        )
    
    # Learning rate scheduler
    if config.training.lr_scheduler == 'linear':
        scheduler = LinearLR(
            optimizer if not isinstance(optimizer, tuple) else optimizer[0],
            start_factor=1.0,
            end_factor=0.1,
            total_iters=config.training.lr_decay_epoch
        )
    elif config.training.lr_scheduler == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer if not isinstance(optimizer, tuple) else optimizer[0],
            T_max=config.training.epochs
        )
    else:
        scheduler = None
    
    # Logger
    logger = Logger(
        log_dir=config.logging.log_dir,
        model_name=config.logging.model_name
    )
    logger.save_config(OmegaConf.to_container(config))
    
    # Training loop
    print("Starting training...")
    best_psnr = 0
    
    for epoch in range(1, config.training.epochs + 1):
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, device, config, epoch
        )
        
        # Validate
        if epoch % config.validation.val_interval == 0:
            val_loss, val_metrics = validate(model, val_loader, device, config)
            
            print(f"\nEpoch {epoch}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            for k, v in val_metrics.items():
                print(f"  {k.upper()}: {v:.4f}")
            
            # Log metrics
            logger.log_epoch(epoch, {'loss': train_loss}, 'train')
            logger.log_epoch(epoch, {'loss': val_loss, **val_metrics}, 'val')
            logger.log_scalars(val_metrics, epoch, 'val')
            
            # Save best model
            if val_metrics['psnr'] > best_psnr:
                best_psnr = val_metrics['psnr']
                logger.save_checkpoint(
                    model, 
                    optimizer if not isinstance(optimizer, tuple) else optimizer[0],
                    epoch,
                    val_metrics,
                    'best.pth'
                )
        
        # Learning rate step
        if scheduler:
            scheduler.step()
        
        # Save checkpoint
        if epoch % config.validation.save_interval == 0:
            logger.save_checkpoint(
                model,
                optimizer if not isinstance(optimizer, tuple) else optimizer[0],
                epoch,
                {'loss': train_loss},
                f'checkpoint_epoch_{epoch}.pth'
            )
    
    logger.close()
    print(f"Training complete! Best PSNR: {best_psnr:.2f} dB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Medical Image Translation Training')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--model', type=str, default=None,
                       help='Override model name')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override number of epochs')
    
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Override with command line args
    if args.model:
        config.model.name = args.model
    if args.epochs:
        config.training.epochs = args.epochs
    
    main(config)
