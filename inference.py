"""
Inference script for Medical Image Translation
"""
import os
import argparse
import torch
import numpy as np
import nibabel as nib
from omegaconf import OmegaConf
from tqdm import tqdm

from models import UNet3D, ResUNet3D, Pix2Pix3D
from utils import Logger


def load_model(config, checkpoint_path, device):
    """Load trained model"""
    if config.model.name == 'pix2pix':
        model = Pix2Pix3D(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            num_filters=config.model.num_filters
        )
        checkpoint = torch.load(checkpoint_path)
        model.generator.load_state_dict(checkpoint['model_state_dict'])
    else:
        if config.model.name == 'unet':
            model = UNet3D(
                in_channels=config.model.in_channels,
                out_channels=config.model.out_channels,
                features=config.model.num_filters
            )
        elif config.model.name == 'resunet':
            model = ResUNet3D(
                in_channels=config.model.in_channels,
                out_channels=config.model.out_channels,
                features=config.model.num_filters
            )
        else:
            raise ValueError(f"Unknown model: {config.model.name}")
        
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: str) -> torch.Tensor:
    """Load and preprocess NIfTI image"""
    img = nib.load(image_path).get_fdata()
    
    # Normalize
    mask = img > 0
    if mask.sum() > 0:
        mean = img[mask].mean()
        std = img[mask].std()
        img = (img - mean) / (std + 1e-8)
    
    # Add batch and channel dimensions
    img = np.expand_dims(np.expand_dims(img, 0), 0)
    return torch.from_numpy(img).float()


def save_prediction(pred: torch.Tensor, output_path: str, reference_path: str):
    """Save prediction as NIfTI file"""
    pred_np = pred.squeeze().cpu().numpy()
    
    # Use reference image for affine and header
    ref_img = nib.load(reference_path)
    pred_img = nib.Nifti1Image(pred_np.astype(np.float32), ref_img.affine, ref_img.header)
    
    nib.save(pred_img, output_path)
    print(f"Saved prediction to: {output_path}")


@torch.no_grad()
def inference(config, args):
    """Run inference on input images"""
    device = torch.device(f'cuda:{config.device.gpu}' 
                         if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = load_model(config, args.checkpoint, device)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process input files
    if os.path.isfile(args.input):
        input_files = [args.input]
    else:
        input_files = [
            os.path.join(args.input, f) 
            for f in os.listdir(args.input) 
            if f.endswith('.nii.gz') or f.endswith('.nii')
        ]
    
    print(f"Processing {len(input_files)} files...")
    
    for input_path in tqdm(input_files):
        # Preprocess
        source = preprocess_image(input_path).to(device)
        
        # Predict
        if config.model.name == 'pix2pix':
            pred = model.generator(source)
        else:
            pred = model(source)
        
        # Save
        filename = os.path.basename(input_path).replace('.nii', f'_pred.nii')
        output_path = os.path.join(args.output_dir, filename)
        save_prediction(pred, output_path, input_path)
    
    print("Inference complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Medical Image Translation Inference')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                       help='Input file or directory')
    parser.add_argument('--output-dir', type=str, default='results/predictions',
                       help='Output directory for predictions')
    
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    inference(config, args)
