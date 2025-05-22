# Supervised Graph Contrastive Learning (SupGCL)

## Overview
SupGCL is a supervised contrastive learning framework that integrates LINCS knockdown data for better graph representation learning.

## Model Architecture
- **Encoder**: Graph neural network for feature extraction
- **Projection Head**: Maps features to contrastive space
- **Teacher Sampler**: Samples informative node pairs for supervision
- **Loss Function**: Combined InfoNCE and augmentation loss

## Key Features
- Integration of LINCS knockdown data
- Teacher sampling for better supervision
- Combined contrastive and augmentation losses
- Supervised learning with biological knowledge

## Usage
```bash
python main.py --tcga-graphs-path /path/to/data --lincs-graphs /path/to/lincs --batch-size 4 --num-epochs 2000
```

## Parameters
- `--hid`: Hidden layer dimension
- `--out`: Output embedding dimension
- `--proj-out`: Projection head output dimension
- `--tau-nce`: Temperature for InfoNCE loss
- `--tau-aug`: Temperature for augmentation loss
- `--subsample-size`: Size of subsampled node set
- `--learning-rate`: Learning rate (default: 1e-4)
