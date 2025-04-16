# data.py
import os
import pickle
import random
import torch
from torch_geometric.data import Data, DataLoader, Batch
from torch_geometric.utils import to_dense_adj

def load_tcga_graphs(pkl_path: str):
    """TCGAグラフデータをpickleから読み込み"""
    with open(pkl_path, 'rb') as f:
        graphs = pickle.load(f)
    print(f"Loaded {len(graphs)} graphs from {pkl_path}.")
    return graphs

def split_graphs(graphs, train_ratio: float = 0.8):
    """グラフデータをシャッフルして train/test に分割"""
    random.shuffle(graphs)
    num_total = len(graphs)
    num_train = int(train_ratio * num_total)
    train_graphs = graphs[:num_train]
    test_graphs  = graphs[num_train:]
    print(f"Train graphs: {len(train_graphs)}, Test graphs: {len(test_graphs)}")
    return train_graphs, test_graphs

def get_dataloaders(train_graphs, test_graphs, batch_size: int):
    """DataLoader の作成"""
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def to_device(data: Data, device: torch.device) -> Data:
    """Dataオブジェクト内のテンソルを指定デバイスに転送"""
    data.x = data.x.to(device)
    data.edge_index = data.edge_index.to(device)
    if data.edge_attr is not None:
        data.edge_attr = data.edge_attr.to(device)
        if data.edge_attr.dim() == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)
    if hasattr(data, 'batch') and data.batch is not None:
        data.batch = data.batch.to(device)
    return data

def get_dense_adj_for_graph(data: Data):
    """
    TCM用に、グラフのdense adjacency行列を生成。対称正規化を実施。
    """
    # 各ノードのバッチIDを作成（シングルグラフなので全て 0）
    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
    dense_adj = to_dense_adj(data.edge_index, batch=batch)[0]  # [N, N]
    deg = dense_adj.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    dense_adj = D_inv_sqrt @ dense_adj @ D_inv_sqrt
    return dense_adj
