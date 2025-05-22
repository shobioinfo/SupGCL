# GRACE (Graph Contrastive Learning with Adaptive Sampling)

## Overview
GRACE is an enhanced contrastive learning framework that uses adaptive sampling for better graph representation learning.

## Model Architecture
- **Encoder**: Graph neural network with adaptive sampling
- **Projection Head**: Maps node features to contrastive space
- **Loss Function**: Symmetric node contrast loss

## Key Features
- Adaptive node sampling strategy
- Symmetric contrastive learning
- Virtual node knockdown for augmentation
- Improved representation learning through better sampling

## Usage
```bash
python main.py --tcga-graphs-path /path/to/data --batch-size 8 --num-epochs 2000
```

## Parameters
- `--hidden-channels`: Hidden layer dimension
- `--out-channels`: Output embedding dimension
- `--proj-hidden-dim`: Projection head hidden dimension
- `--proj-out-dim`: Projection head output dimension
- `--tau`: Temperature parameter for contrastive loss
- `--learning-rate`: Learning rate (default: 1e-4)
