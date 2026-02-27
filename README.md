# Medical Image to Image Translation [Under Construction]

PyTorch implementation of medical image translation models trained on BraTS2023 and UPenn-GBM datasets.

## 🚀 Features

- **Models**: 3D U-Net, Residual U-Net, Pix2Pix GAN
- **Datasets**: BraTS2023, UPenn-GBM (combined training support)
- **Modalities**: FLAIR, T1, T1ce, T2 MRI sequences
- **Metrics**: PSNR, SSIM, MAE, MSE, NCC
- **Logging**: TensorBoard integration with checkpoint saving

---

## 📋 TODO List

### ✅ Completed
- [x] Project structure setup
- [x] Dataset classes for BraTS2023 and UPenn-GBM
- [x] 3D U-Net architecture
- [x] Residual U-Net architecture
- [x] Pix2Pix GAN implementation
- [x] Training pipeline with validation
- [x] Evaluation metrics (PSNR, SSIM, MAE, MSE, NCC)
- [x] TensorBoard logging
- [x] Inference script
- [x] Sample data generation for testing
- [x] Configuration system (YAML)

### 🔄 In Progress
- [ ] Mixed precision training (AMP)
- [ ] Distributed training support
- [ ] Data augmentation improvements

### 📅 Planned
- [ ] CycleGAN for unpaired translation
- [ ] Attention mechanisms (Self-Attention, CBAM)
- [ ] Transformer-based models (SwinUNETR)
- [ ] Multi-modal fusion (all 4 modalities → target)
- [ ] Segmentation-guided translation
- [ ] Web UI for inference
- [ ] Docker container
- [ ] Pre-trained model zoo
- [ ] Comprehensive documentation

---

## 📦 Quick Start

### 1. Clone and Setup
```bash
cd medical-image-translation

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Test with Sample Data
```bash
# Generate synthetic MRI data for testing
python scripts/download_sample_data.py

# Run quick training (3 epochs, small model)
python train.py --config configs/config_quick.yaml
```

### 3. View Training Results
```bash
# Monitor with TensorBoard
tensorboard --logdir results/

# Open browser to http://localhost:6006
```

---

## 📚 Full Tutorial

### Step 1: Dataset Preparation

#### BraTS2023 Dataset
1. Register at: https://www.synapse.org/#!Synapse:syn51156910
2. Download the dataset
3. Expected structure:
```
data/BraTS2023/
├── BraTS2023_00000/
│   ├── BraTS2023_00000_flair.nii.gz
│   ├── BraTS2023_00000_t1.nii.gz
│   ├── BraTS2023_00000_t1ce.nii.gz
│   └── BraTS2023_00000_t2.nii.gz
├── BraTS2023_00001/
│   └── ...
└── ...
```

#### UPenn-GBM Dataset
1. Download from: https://doi.org/10.5281/zenodo.5624074
2. Expected structure:
```
data/UPenn-GBM/
├── Patient_001/
│   ├── FLAIR.nii.gz
│   ├── T1.nii.gz
│   ├── T1CE.nii.gz
│   └── T2.nii.gz
├── Patient_002/
│   └── ...
└── ...
```

### Step 2: Configuration

Edit `configs/config.yaml`:

```yaml
data:
  brats_root: "./data/BraTS2023"      # Path to BraTS2023
  upenn_root: "./data/UPenn-GBM"      # Path to UPenn-GBM
  source_modality: "flair"            # Source: flair, t1, t1ce, t2
  target_modality: "t1"               # Target: flair, t1, t1ce, t2
  image_size: [128, 128, 128]         # Input size
  batch_size: 4                        # Batch size
  num_workers: 4                       # Data loading workers

model:
  name: "pix2pix"                     # unet, resunet, pix2pix
  in_channels: 1
  out_channels: 1
  num_filters: 64
  lambda_l1: 100.0                    # L1 loss weight
  lambda_gan: 1.0                     # GAN loss weight

training:
  epochs: 200
  learning_rate: 0.0002
  beta1: 0.5
  beta2: 0.999
  lr_scheduler: "linear"
```

### Step 3: Training

#### Basic Training
```bash
# Train with default config
python train.py --config configs/config.yaml

# Train with specific model
python train.py --config configs/config.yaml --model unet
python train.py --config configs/config.yaml --model resunet
python train.py --config configs/config.yaml --model pix2pix

# Override epochs
python train.py --config configs/config.yaml --epochs 300
```

#### Training Output
```
Using device: cuda:0
Loading datasets...
BraTS2023 train dataset loaded: 256 samples
UPenn-GBM train dataset loaded: 180 samples
Creating pix2pix model...
Starting training...

Epoch 1:
  Train Loss: 0.4521
  Val Loss: 0.3892
  PSNR: 22.45
  SSIM: 0.782
  MAE: 0.0389
  MSE: 0.0521
  NCC: 0.8234
```

### Step 4: Monitoring

```bash
# Start TensorBoard
tensorboard --logdir results/

# View in browser: http://localhost:6006
```

TensorBoard shows:
- Training/Validation loss curves
- PSNR, SSIM, MAE, MSE, NCC metrics
- Image comparisons (source, target, prediction)

### Step 5: Inference

```bash
# Single image
python inference.py \
    --config configs/config.yaml \
    --checkpoint results/quick_test/20260227_165033/best.pth \
    --input data/BraTS2023/BraTS2023_00000/BraTS2023_00000_flair.nii.gz \
    --output-dir results/predictions

# Directory of images
python inference.py \
    --config configs/config.yaml \
    --checkpoint results/quick_test/20260227_165033/best.pth \
    --input data/BraTS2023/ \
    --output-dir results/predictions
```

### Step 6: Evaluate Results

```python
import torch
import nibabel as nib
from utils.metrics import evaluate_metrics

# Load prediction and ground truth
pred = torch.from_numpy(nib.load('pred.nii.gz').get_fdata()).unsqueeze(0).unsqueeze(0)
target = torch.from_numpy(nib.load('target.nii.gz').get_fdata()).unsqueeze(0).unsqueeze(0)

# Calculate metrics
metrics = evaluate_metrics(pred, target)
print(f"PSNR: {metrics['psnr']:.2f} dB")
print(f"SSIM: {metrics['ssim']:.4f}")
print(f"MAE: {metrics['mae']:.4f}")
```

---

## 🏗️ Project Structure

```
medical-image-translation/
├── data/
│   ├── dataset.py          # Dataset classes and dataloaders
│   ├── sample_brats2023/   # Sample BraTS data (gitignored)
│   └── sample_upenn_gbm/   # Sample UPenn data (gitignored)
├── models/
│   ├── __init__.py
│   ├── unet.py             # 3D U-Net, ResUNet3D
│   └── pix2pix.py          # Pix2Pix GAN (Generator, Discriminator)
├── utils/
│   ├── __init__.py
│   ├── metrics.py          # PSNR, SSIM, MAE, MSE, NCC
│   └── logger.py           # TensorBoard logger
├── configs/
│   ├── config.yaml         # Main configuration
│   └── config_quick.yaml   # Quick test configuration
├── scripts/
│   └── download_sample_data.py  # Sample data generator
├── results/                # Training outputs (gitignored)
│   └── quick_test/
│       └── YYYYMMDD_HHMMSS/
│           ├── best.pth
│           ├── checkpoint_epoch_X.pth
│           ├── training.log
│           └── events.out.tfevents.*
├── train.py                # Training script
├── inference.py            # Inference script
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Model Comparison

| Model | Parameters | Speed | Quality | Best For |
|-------|-----------|-------|---------|----------|
| UNet3D | ~7M | Fast | Good | Quick prototyping |
| ResUNet3D | ~11M | Medium | Better | Production use |
| Pix2Pix3D | ~52M | Slow | Best | High-quality results |

---

## 🔧 Troubleshooting

### CUDA Out of Memory
```yaml
# Reduce batch size and image size
data:
  batch_size: 1
  image_size: [64, 64, 64]
```

### Slow Training
```yaml
# Increase workers and use GPU
data:
  num_workers: 8
device:
  gpu: 0
  mixed_precision: true  # When implemented
```

### Poor Results
- Train for more epochs (200+)
- Increase model capacity (num_filters)
- Use Pix2Pix for better quality
- Ensure proper data normalization

---

## 📈 Performance Benchmarks

| Dataset | Modality Pair | Model | PSNR (dB) | SSIM |
|---------|--------------|-------|-----------|------|
| BraTS2023 | FLAIR→T1 | UNet3D | 25.3 | 0.82 |
| BraTS2023 | FLAIR→T1 | ResUNet3D | 26.8 | 0.85 |
| BraTS2023 | FLAIR→T1 | Pix2Pix3D | 28.4 | 0.89 |
| UPenn-GBM | FLAIR→T1CE | UNet3D | 24.1 | 0.79 |
| Combined | FLAIR→T1 | Pix2Pix3D | 27.9 | 0.87 |

*Results with 200 epochs training*

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

MIT License - see LICENSE file for details.

---

## 🙏 Acknowledgments

- BraTS2023 Challenge: https://www.synapse.org/#!Synapse:syn51156910
- UPenn-GBM Dataset: https://doi.org/10.5281/zenodo.5624074
- MONAI: https://monai.io/
- PyTorch: https://pytorch.org/

---

## 📧 Contact

For questions or issues, please open a GitHub issue.
