import pickle
import random
import torch
from torch_geometric.loader import DataLoader

def load_tcga_graphs(graphs_path: str):
    with open(graphs_path, 'rb') as f:
        graphs = pickle.load(f)
    print(f"[Data] Loaded {len(graphs)} graphs from {graphs_path}.")
    return graphs

def split_graphs(graphs, train_ratio: float = 0.8, seed: int = 42):
    random.seed(seed)
    random.shuffle(graphs)
    num_total = len(graphs)
    num_train = int(train_ratio * num_total)
    train_graphs = graphs[:num_train]
    test_graphs  = graphs[num_train:]
    print(f"[Data] Train graphs: {len(train_graphs)}, Test graphs: {len(test_graphs)}")
    return train_graphs, test_graphs

def get_dataloaders(train_graphs, test_graphs, batch_size: int, num_workers: int = 0):
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader

def to_device(data, device):
    data.x = data.x.to(device)
    data.edge_index = data.edge_index.to(device)
    if hasattr(data, 'edge_attr') and data.edge_attr is not None:
        data.edge_attr = data.edge_attr.to(device)
        if data.edge_attr.dim() == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)
    if hasattr(data, 'batch') and data.batch is not None:
        data.batch = data.batch.to(device)
    return data
