# data.py
import os
import pickle
import random
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data, Batch

def load_tcga_graphs(graphs_path: str):
    with open(graphs_path, 'rb') as f:
        graphs = pickle.load(f)
    print(f"Loaded {len(graphs)} graphs from {graphs_path}.")
    return graphs

def split_graphs(graphs, train_ratio: float = 0.8):
    random.shuffle(graphs)
    num_total = len(graphs)
    num_train = int(train_ratio * num_total)
    train_graphs = graphs[:num_train]
    test_graphs  = graphs[num_train:]
    print(f"Train graphs: {len(train_graphs)}, Test graphs: {len(test_graphs)}")
    return train_graphs, test_graphs

def get_dataloaders(train_graphs, test_graphs, batch_size: int):
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def ensure_edge_attr(graph: Data) -> Data:
    if graph.edge_attr is None:
        graph.edge_attr = torch.ones(graph.edge_index.size(1), 1, dtype=graph.x.dtype)
    else:
        if graph.edge_attr.dim() == 1:
            graph.edge_attr = graph.edge_attr.unsqueeze(-1)

        if graph.edge_attr.size(-1) != 1:
            graph.edge_attr = graph.edge_attr[..., :1]
    return graph

def to_device(data: Data, device: torch.device) -> Data:
    data.x = data.x.to(device)
    data.edge_index = data.edge_index.to(device)
    if data.edge_attr is not None:
        data.edge_attr = data.edge_attr.to(device)
        if data.edge_attr.dim() == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)
    if hasattr(data, 'batch') and data.batch is not None:
        data.batch = data.batch.to(device)
    return data
