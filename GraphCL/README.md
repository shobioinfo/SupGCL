# GraphCL: Graph-level Contrastive Learning

## Overview
GraphCL is a self-supervised graph representation learning framework that leverages graph-level contrastive learning. It generates two augmented views of each graph via virtual gene knockdown and maximizes agreement between their representations using a contrastive loss.

## Model Architecture
- **Graph Encoder**: 5-layer TransformerConv-based GNN to encode node features
- **Projection Head**: MLP that projects graph embeddings to a contrastive space
- **Loss Function**: NT-Xent (Normalized Temperature-scaled Cross Entropy) loss between graph-level embeddings of two augmented views

## Key Features
- Graph-level contrastive learning
- Virtual knockdown data augmentation (randomly zeroing out a node and removing its edges)
- 5-layer TransformerConv encoder for expressive graph representations
- Self-supervised learning without external labels

## Usage
```bash
python train.py --tcga-graphs-path /path/to/data --batch-size 8 --num-epochs 2000
```

## Parameters
- `--tcga-graphs-path`: Path to TCGA graph data pickle file
- `--checkpoint-dir`: Directory to save model checkpoints
- `--log-dir`: Directory for TensorBoard logs
- `--seed`: Random seed
- `--batch-size`: Batch size
- `--learning-rate`: Learning rate
- `--num-epochs`: Number of training epochs
- `--temperature`: Temperature parameter for NT-Xent loss
- `--hidden-dim`: Hidden dimension of GraphEncoder
- `--out-dim`: Output dimension of GraphEncoder
- `--proj-hidden-dim`: Hidden dimension of projection head
- `--proj-out-dim`: Output dimension of projection head
- `--num-heads`: Number of attention heads in TransformerConv

## Example
```bash
python train.py \
  --tcga-graphs-path /path/to/tcga_graphs.pkl \
  --batch-size 8 \
  --num-epochs 2000 \
  --learning-rate 1e-4 \
  --temperature 0.5 \
  --hidden-dim 64 \
  --out-dim 64 \
  --proj-hidden-dim 64 \
  --proj-out-dim 64 \
  --num-heads 8
```
