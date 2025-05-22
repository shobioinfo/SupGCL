# Self-supervised Graph Representation Learning (SGRL)

## Overview
SGRL is a self-supervised learning framework that uses online and target networks with multi-hop diffusion for graph representation learning.

## Model Architecture
- **Online Network**: Main network that learns graph representations
- **Target Network**: Momentum-updated network for stable learning
- **Predictor**: Projects online features to target space
- **Loss Function**: Contrastive loss between online and target representations

## Key Features
- Online-target network architecture
- Multi-hop diffusion for global context
- Momentum-based target network updates
- Self-supervised learning without external labels

## Usage
```bash
python main.py --tcga-graphs-path /path/to/data --batch-size 8 --num-epochs 2000
```

## Parameters
- `--hidden-channels`: Hidden layer dimension
- `--proj-dim`: Projection dimension
- `--num-heads`: Number of attention heads
- `--global-hop`: Number of diffusion hops
- `--momentum`: EMA update coefficient
- `--lr-online`: Online network learning rate
- `--lr-target`: Target network learning rate
