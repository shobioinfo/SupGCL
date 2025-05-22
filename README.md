# Graph Learning Methods for Gene Regulatory Networks

This repository contains implementations of various graph learning methods for gene regulatory networks, specifically focusing on TCGA (The Cancer Genome Atlas) data.

## Author

**Sho Oshima**  
Email: oshima.sho.44a[at]kyoto-u.ac.jp

## Implemented Methods

1. **GAE (Graph AutoEncoder)**
   - Implementation of a graph autoencoder for unsupervised learning of gene regulatory networks
   - Uses reconstruction loss for node and edge features

2. **GraphCL (Graph Contrastive Learning)**
   - Contrastive learning approach for graph representation learning
   - Implements virtual node knockdown for data augmentation
   - Uses NT-Xent loss for contrastive learning

3. **GRACE (Graph Contrastive Learning with Adaptive Sampling)**
   - Enhanced contrastive learning with adaptive sampling
   - Implements symmetric node contrast loss
   - Uses virtual node knockdown for augmentation

4. **SGRL (Self-supervised Graph Representation Learning)**
   - Self-supervised learning approach for graph representation
   - Implements online and target networks
   - Uses multi-hop diffusion for global context

5. **SupGCL (Supervised Graph Contrastive Learning)**
   - Supervised contrastive learning approach
   - Integrates LINCS knockdown data for supervision
   - Implements teacher sampling for better representation learning

## Requirements

- Python 3.x
- PyTorch
- PyTorch Geometric
- TensorBoard

## Project Structure

```
.
├── GAE/           # Graph AutoEncoder implementation
├── GraphCL/       # Graph Contrastive Learning implementation
├── GRACE/         # GRACE implementation
├── SGRL/          # Self-supervised Graph Representation Learning
└── SupGCL/        # Supervised Graph Contrastive Learning
```

Each directory contains:
- `train.py`: Training script
- `main.py`: Entry point
- `models.py`: Model architectures
- `data.py`: Data loading and processing
- `utils.py`: Utility functions

## Usage

Each method can be run independently. For example, to run GAE:

```bash
cd GAE
python main.py
```

Common command line arguments:
- `--tcga-graphs-path`: Path to TCGA graph data
- `--batch-size`: Batch size for training
- `--num-epochs`: Number of training epochs
- `--learning-rate`: Learning rate
- `--hidden-channels`: Hidden layer dimensions
- `--out-channels`: Output embedding dimensions

## Data

The project uses TCGA gene regulatory network data. The data should be in the following format:
- Graph objects with node features (x)
- Edge indices (edge_index)
- Edge attributes (edge_attr)

## Citation

If you use this code in your research, please cite the original papers of the respective methods.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
