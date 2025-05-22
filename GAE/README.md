# Graph AutoEncoder (GAE)

## Overview
Graph AutoEncoder is an unsupervised learning method for graph representation learning. It learns to encode and decode graph structures, capturing both node and edge information.

## Model Architecture
- **Encoder**: Graph neural network that encodes node and edge features into a latent space
- **Decoder**: Reconstructs the original graph structure from the latent representation
- **Loss Function**: Reconstruction loss for both node features and edge features

## Key Features
- Unsupervised learning approach
- Preserves both local and global graph structure
- Suitable for gene regulatory network representation learning

## Usage
```bash
python main.py --tcga-graphs-path /path/to/data --batch-size 16 --num-epochs 2000
```

## Parameters
- `--in-channels`: Input feature dimension
- `--hidden-channels`: Hidden layer dimension
- `--out-channels`: Output embedding dimension
- `--learning-rate`: Learning rate (default: 1e-4)
