# data.py
import os
import pickle
import random
import torch
from torch_geometric.data import Data, DataLoader

def load_graphs(tcga_path: str, lincs_path: str, lincs_meta_path: str, kdmeta_path: str):
    """各種 pickle ファイルからグラフおよびメタデータを読み込む"""
    with open(tcga_path, 'rb') as f:
        tcga_graphs = pickle.load(f)
    with open(lincs_path, 'rb') as f:
        lincs_kd_graphs = pickle.load(f)
    with open(lincs_meta_path, 'rb') as f:
        lincs_sample_ids = pickle.load(f)
    with open(kdmeta_path, 'rb') as f:
        knockdown_metadata = pickle.load(f)
    print(f"Loaded {len(tcga_graphs)} TCGA graphs and {len(lincs_kd_graphs)} LINCS KD graphs.")
    return tcga_graphs, lincs_kd_graphs, lincs_sample_ids, knockdown_metadata

def split_graphs(graphs, train_ratio: float = 0.8):
    """グラフのリストをシャッフルして train / test に分割する"""
    num_total = len(graphs)
    indices = list(range(num_total))
    random.shuffle(indices)
    train_size = int(num_total * train_ratio)
    train_graphs = [graphs[i] for i in indices[:train_size]]
    test_graphs  = [graphs[i] for i in indices[train_size:]]
    print(f"Train graphs: {len(train_graphs)}, Test graphs: {len(test_graphs)}")
    return train_graphs, test_graphs

def get_dataloaders(train_graphs, test_graphs, batch_size: int):
    """PyG の DataLoader を作成"""
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def to_device(data: Data, device: torch.device) -> Data:
    """Data オブジェクトの各テンソルを指定された device に転送"""
    data.x = data.x.to(device)
    data.edge_index = data.edge_index.to(device)
    if data.edge_attr is not None:
        data.edge_attr = data.edge_attr.to(device)
        if data.edge_attr.dim() == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)
    if hasattr(data, 'batch') and data.batch is not None:
        data.batch = data.batch.to(device)
    return data

def move_all_to_device(graphs, device: torch.device):
    """グラフリスト内のすべてのグラフを指定デバイスに転送"""
    return [to_device(graph, device) for graph in graphs]
