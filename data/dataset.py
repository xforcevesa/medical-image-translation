"""
Dataset classes for BraTS2023 and UPenn-GBM datasets
"""
import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Optional, Dict
import nibabel as nib
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, NormalizeIntensityd,
    RandFlipd, RandRotated, RandZoomd, Spacingd, Orientationd,
    ResizeWithPadOrCropd, ToTensord
)


class BraTS2023Dataset(Dataset):
    """
    BraTS2023 dataset for image-to-image translation.
    Supports multi-modal MRI: FLAIR, T1, T1ce, T2 -> Segmentation or cross-modal translation
    """
    
    MODALITIES = ['flair', 't1', 't1ce', 't2']
    
    def __init__(
        self,
        root_dir: str,
        source_modality: str = 'flair',
        target_modality: str = 't1',
        split: str = 'train',
        transform: Optional[Compose] = None,
        samples: Optional[int] = None
    ):
        """
        Args:
            root_dir: Path to BraTS2023 dataset root
            source_modality: Source MRI modality
            target_modality: Target MRI modality
            split: 'train', 'val', or 'test'
            transform: MONAI transforms to apply
            samples: Number of samples to use (None for all)
        """
        self.root_dir = root_dir
        self.source_modality = source_modality
        self.target_modality = target_modality
        self.transform = transform
        
        # Find all patient folders
        self.data = self._load_data(split)
        
        if samples:
            self.data = self.data[:samples]
            
        print(f"BraTS2023 {split} dataset loaded: {len(self.data)} samples")
    
    def _load_data(self, split: str) -> List[Dict]:
        """Load BraTS2023 data paths"""
        data = []
        
        # BraTS2023 structure: BraTS2023_XXXXX/BraTS2023_XXXXX_{modality}.nii.gz
        pattern = os.path.join(self.root_dir, '*', '*_flair.nii.gz')
        files = glob.glob(pattern)
        
        for flair_path in files:
            base_path = flair_path.replace('_flair.nii.gz', '')
            sample = {
                'flair': f'{base_path}_flair.nii.gz',
                't1': f'{base_path}_t1.nii.gz',
                't1ce': f'{base_path}_t1ce.nii.gz',
                't2': f'{base_path}_t2.nii.gz',
            }
            
            # Verify all files exist
            if all(os.path.exists(v) for v in sample.values()):
                data.append(sample)
        
        # Split data
        random.shuffle(data)
        split_idx = int(len(data) * 0.8)
        
        if split == 'train':
            return data[:split_idx]
        elif split == 'val':
            return data[split_idx:]
        else:
            return data[split_idx:]
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx]
        
        # Load source and target images
        source_img = nib.load(sample[self.source_modality]).get_fdata()
        target_img = nib.load(sample[self.target_modality]).get_fdata()
        
        # Normalize
        source_img = self._normalize(source_img)
        target_img = self._normalize(target_img)
        
        # Add channel dimension
        source_img = np.expand_dims(source_img, axis=0)
        target_img = np.expand_dims(target_img, axis=0)
        
        # Apply transforms if provided
        if self.transform:
            sample_dict = {'source': source_img, 'target': target_img}
            sample_dict = self.transform(sample_dict)
            source_img = sample_dict['source']
            target_img = sample_dict['target']
        
        # Convert to numpy if MetaTensor
        if hasattr(source_img, 'numpy'):
            source_img = source_img.numpy()
        if hasattr(target_img, 'numpy'):
            target_img = target_img.numpy()
        
        return torch.from_numpy(source_img).float(), torch.from_numpy(target_img).float()
    
    def _normalize(self, img: np.ndarray) -> np.ndarray:
        """Normalize image to zero mean and unit variance"""
        mask = img > 0
        if mask.sum() > 0:
            mean = img[mask].mean()
            std = img[mask].std()
            img = (img - mean) / (std + 1e-8)
        return img.astype(np.float32)


class UPennGBMDataset(Dataset):
    """
    UPenn-GBM dataset for glioblastoma MRI image translation
    """
    
    MODALITIES = ['FLAIR', 'T1', 'T1CE', 'T2']
    
    def __init__(
        self,
        root_dir: str,
        source_modality: str = 'FLAIR',
        target_modality: str = 'T1CE',
        split: str = 'train',
        transform: Optional[Compose] = None,
        samples: Optional[int] = None
    ):
        self.root_dir = root_dir
        self.source_modality = source_modality
        self.target_modality = target_modality
        self.transform = transform
        
        self.data = self._load_data(split)
        
        if samples:
            self.data = self.data[:samples]
            
        print(f"UPenn-GBM {split} dataset loaded: {len(self.data)} samples")
    
    def _load_data(self, split: str) -> List[Dict]:
        """Load UPenn-GBM data paths"""
        data = []
        
        # UPenn-GBM structure varies, adjust based on actual dataset organization
        for modality in self.MODALITIES:
            pattern = os.path.join(self.root_dir, '**', f'*{modality}*.nii.gz')
            files = glob.glob(pattern, recursive=True)
            
            for f in files:
                # Extract patient ID from filename
                patient_id = os.path.basename(f).split('_')[0]
                
                sample = {m: self._find_modality_file(patient_id, m) 
                         for m in self.MODALITIES}
                
                if all(v is not None for v in sample.values()):
                    if sample not in data:
                        data.append(sample)
        
        random.shuffle(data)
        split_idx = int(len(data) * 0.8)
        
        if split == 'train':
            return data[:split_idx]
        elif split == 'val':
            return data[split_idx:]
        else:
            return data[split_idx:]
    
    def _find_modality_file(self, patient_id: str, modality: str) -> Optional[str]:
        """Find file for specific modality and patient"""
        pattern = os.path.join(self.root_dir, '**', f'{patient_id}*{modality}*.nii.gz')
        files = glob.glob(pattern, recursive=True)
        return files[0] if files else None
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx]
        
        source_img = nib.load(sample[self.source_modality]).get_fdata()
        target_img = nib.load(sample[self.target_modality]).get_fdata()
        
        source_img = self._normalize(source_img)
        target_img = self._normalize(target_img)
        
        source_img = np.expand_dims(source_img, axis=0)
        target_img = np.expand_dims(target_img, axis=0)
        
        if self.transform:
            sample_dict = {'source': source_img, 'target': target_img}
            sample_dict = self.transform(sample_dict)
            source_img = sample_dict['source']
            target_img = sample_dict['target']
        
        # Convert to numpy if MetaTensor
        if hasattr(source_img, 'numpy'):
            source_img = source_img.numpy()
        if hasattr(target_img, 'numpy'):
            target_img = target_img.numpy()
        
        return torch.from_numpy(source_img).float(), torch.from_numpy(target_img).float()
    
    def _normalize(self, img: np.ndarray) -> np.ndarray:
        mask = img > 0
        if mask.sum() > 0:
            mean = img[mask].mean()
            std = img[mask].std()
            img = (img - mean) / (std + 1e-8)
        return img.astype(np.float32)


class CombinedDataset(Dataset):
    """
    Combined dataset using both BraTS2023 and UPenn-GBM
    """
    
    def __init__(
        self,
        brats_root: str,
        upenn_root: str,
        source_modality: str = 'flair',
        target_modality: str = 't1',
        split: str = 'train',
        transform: Optional[Compose] = None,
        brats_samples: Optional[int] = None,
        upenn_samples: Optional[int] = None
    ):
        self.brats_dataset = BraTS2023Dataset(
            root_dir=brats_root,
            source_modality=source_modality.lower(),
            target_modality=target_modality.lower(),
            split=split,
            transform=transform,
            samples=brats_samples
        )
        
        self.upenn_dataset = UPennGBMDataset(
            root_dir=upenn_root,
            source_modality=source_modality.upper(),
            target_modality=target_modality.upper(),
            split=split,
            transform=transform,
            samples=upenn_samples
        )
    
    def __len__(self) -> int:
        return len(self.brats_dataset) + len(self.upenn_dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < len(self.brats_dataset):
            return self.brats_dataset[idx]
        else:
            return self.upenn_dataset[idx - len(self.brats_dataset)]


def get_train_transforms(image_size: Tuple[int, int, int] = (128, 128, 128)):
    """Get training data augmentation transforms"""
    return Compose([
        RandFlipd(keys=['source', 'target'], prob=0.5, spatial_axis=0),
        RandFlipd(keys=['source', 'target'], prob=0.5, spatial_axis=1),
        RandFlipd(keys=['source', 'target'], prob=0.5, spatial_axis=2),
        RandRotated(keys=['source', 'target'], prob=0.3, range_x=0.1),
        RandZoomd(keys=['source', 'target'], prob=0.3, min_zoom=0.9, max_zoom=1.1),
    ])


def get_val_transforms():
    """Get validation/test transforms (no augmentation)"""
    return Compose([])


def create_dataloaders(
    brats_root: str,
    upenn_root: str,
    source_modality: str = 'flair',
    target_modality: str = 't1',
    batch_size: int = 4,
    num_workers: int = 4,
    image_size: Tuple[int, int, int] = (128, 128, 128)
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders"""
    
    train_dataset = CombinedDataset(
        brats_root=brats_root,
        upenn_root=upenn_root,
        source_modality=source_modality,
        target_modality=target_modality,
        split='train',
        transform=get_train_transforms(image_size)
    )
    
    val_dataset = CombinedDataset(
        brats_root=brats_root,
        upenn_root=upenn_root,
        source_modality=source_modality,
        target_modality=target_modality,
        split='val',
        transform=get_val_transforms()
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, val_loader
