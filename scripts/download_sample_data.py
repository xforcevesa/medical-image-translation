"""
Download sample MRI data for testing
Creates synthetic MRI-like data since actual datasets require authentication
"""
import os
import numpy as np
import nibabel as nib
from tqdm import tqdm


def create_synthetic_mri(shape=(128, 128, 64), modality='flair'):
    """Create synthetic MRI-like volume"""
    # Create brain-like structure
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    
    # Ellipsoid brain shape
    cx, cy, cz = shape[2] // 2, shape[1] // 2, shape[0] // 2
    rx, ry, rz = shape[2] // 2.5, shape[1] // 2.2, shape[0] // 2.5
    
    brain_mask = ((x - cx) ** 2 / rx ** 2 + 
                  (y - cy) ** 2 / ry ** 2 + 
                  (z - cz) ** 2 / rz ** 2) <= 1
    
    # Create intensity pattern
    img = np.zeros(shape, dtype=np.float32)
    
    # Add some anatomical-like structures
    for i in range(5):
        xi = np.random.randint(cx - 20, cx + 20)
        yi = np.random.randint(cy - 20, cy + 20)
        zi = np.random.randint(cz - 10, cz + 10)
        ri = np.random.randint(5, 15)
        
        sphere = ((x - xi) ** 2 + (y - yi) ** 2 + (z - zi) ** 2) <= ri ** 2
        img[sphere] = np.random.uniform(0.5, 1.0)
    
    # Add noise
    img += np.random.normal(0, 0.1, shape)
    img = np.clip(img, 0, 1)
    img = img * brain_mask
    
    # Modality-specific contrast
    if modality == 'flair':
        img = img * 0.8 + 0.2
    elif modality == 't1':
        img = img * 1.2
    elif modality == 't1ce':
        img = img * 1.1 + 0.1
    elif modality == 't2':
        img = img * 0.9 + 0.1
    
    return img


def create_brats_sample(base_path, patient_id):
    """Create a synthetic BraTS sample"""
    patient_dir = os.path.join(base_path, f'BraTS2023_{patient_id:05d}')
    os.makedirs(patient_dir, exist_ok=True)
    
    modalities = ['flair', 't1', 't1ce', 't2']
    
    for mod in modalities:
        img = create_synthetic_mri(modality=mod)
        
        # Create NIfTI image
        affine = np.eye(4)
        nii_img = nib.Nifti1Image(img, affine)
        nii_img.header['pixdim'][1:4] = [1.0, 1.0, 1.0]
        
        filename = f'BraTS2023_{patient_id:05d}_{mod}.nii.gz'
        nib.save(nii_img, os.path.join(patient_dir, filename))


def create_upenn_sample(base_path, patient_id):
    """Create a synthetic UPenn-GBM sample"""
    patient_dir = os.path.join(base_path, f'Patient_{patient_id:03d}')
    os.makedirs(patient_dir, exist_ok=True)
    
    modalities = ['FLAIR', 'T1', 'T1CE', 'T2']
    
    for mod in modalities:
        img = create_synthetic_mri(modality=mod.lower())
        
        affine = np.eye(4)
        nii_img = nib.Nifti1Image(img, affine)
        nii_img.header['pixdim'][1:4] = [1.0, 1.0, 1.0]
        
        filename = f'{patient_id:03d}_{mod}.nii.gz'
        nib.save(nii_img, os.path.join(patient_dir, filename))


def main():
    print("Creating synthetic MRI dataset for testing...")
    
    # Create BraTS2023-like data
    brats_path = './data/sample_brats2023'
    print(f"Creating BraTS2023 samples in {brats_path}...")
    for i in tqdm(range(20), desc='BraTS2023'):
        create_brats_sample(brats_path, i)
    
    # Create UPenn-GBM-like data
    upenn_path = './data/sample_upenn_gbm'
    print(f"Creating UPenn-GBM samples in {upenn_path}...")
    for i in tqdm(range(20), desc='UPenn-GBM'):
        create_upenn_sample(upenn_path, i)
    
    print(f"\nDataset created successfully!")
    print(f"  BraTS2023: {brats_path} (20 samples)")
    print(f"  UPenn-GBM: {upenn_path} (20 samples)")
    print("\nUpdate config.yaml with these paths to train.")


if __name__ == '__main__':
    main()
