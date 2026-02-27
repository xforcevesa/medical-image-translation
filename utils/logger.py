"""
Training logger with TensorBoard support
"""
import os
from datetime import datetime
from typing import Dict, Optional
import torch
from torch.utils.tensorboard import SummaryWriter
import json


class Logger:
    """Training logger with TensorBoard and file logging"""
    
    def __init__(
        self,
        log_dir: str,
        model_name: str = 'model'
    ):
        self.log_dir = os.path.join(log_dir, model_name, datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.writer = SummaryWriter(self.log_dir)
        self.log_file = os.path.join(self.log_dir, 'training.log')
        
        # Metrics history
        self.history = {
            'train': [],
            'val': []
        }
    
    def log_scalars(
        self,
        metrics: Dict[str, float],
        epoch: int,
        phase: str = 'train'
    ):
        """Log scalar metrics to TensorBoard"""
        for name, value in metrics.items():
            self.writer.add_scalar(f'{phase}/{name}', value, epoch)
    
    def log_images(
        self,
        images: Dict[str, torch.Tensor],
        epoch: int,
        phase: str = 'train',
        max_images: int = 4
    ):
        """Log images to TensorBoard"""
        for name, img in images.items():
            if img.dim() == 5:  # (B, C, D, H, W)
                # Take middle slice from first batch
                mid_slice = img.shape[2] // 2
                img_slice = img[0, :, mid_slice, :, :].unsqueeze(0)
            else:
                img_slice = img[0].unsqueeze(0)
            
            self.writer.add_image(
                f'{phase}/{name}',
                img_slice,
                epoch,
                dataformats='NCHW'
            )
    
    def log_epoch(
        self,
        epoch: int,
        metrics: Dict[str, float],
        phase: str = 'train'
    ):
        """Log epoch metrics"""
        self.history[phase].append({
            'epoch': epoch,
            **metrics
        })
        
        # Write to log file
        with open(self.log_file, 'a') as f:
            f.write(f"Epoch {epoch} ({phase}): {metrics}\n")
    
    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        filename: str = 'checkpoint.pth'
    ):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics
        }
        torch.save(checkpoint, os.path.join(self.log_dir, filename))
    
    def load_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        filename: str = 'checkpoint.pth'
    ) -> Dict:
        """Load model checkpoint"""
        checkpoint = torch.load(os.path.join(self.log_dir, filename))
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
    
    def save_config(self, config: Dict):
        """Save configuration to JSON"""
        with open(os.path.join(self.log_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
    
    def close(self):
        """Close TensorBoard writer"""
        self.writer.close()
