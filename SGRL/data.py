# data.py
import os
import pickle
import random
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj

# --- データ読み込み & 前処理 ---
def load_tcga_graphs(pkl_path: str):
    """TCGAグラフデータをpickleから読み込み、dense_adjを事前計算してDataに保持"""
    with open(pkl_path, 'rb') as f:
        graphs = pickle.load(f)
    print(f"Loaded {len(graphs)} graphs from {pkl_path}.")

    # 各グラフに dense_adj を計算して保存
    for data in graphs:
        # デバイスは後で to_device で移動
        batch = torch.zeros(data.x.size(0), dtype=torch.long)
        dense = to_dense_adj(data.edge_index, batch=batch)[0]  # [N, N]
        deg = dense.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        D_inv_sqrt = torch.diag(deg_inv_sqrt)
        data.dense_adj = D_inv_sqrt @ dense @ D_inv_sqrt  # 正規化済み adjacency
        # edge_attr が 1D なら最後次元を追加
        if hasattr(data, 'edge_attr') and data.edge_attr is not None and data.edge_attr.dim() == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)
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
    from torch_geometric.loader import DataLoader
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_graphs,  batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def to_device(data: Data, device: torch.device) -> Data:
    """Dataオブジェクト内のテンソルを指定デバイスに転送"""
    # PyG の Data/Batch なら全 Tensor 属性に作用
    data = data.to(device)
    # edge_attr が 1D なら [E]→[E,1]
    if hasattr(data, 'edge_attr') and data.edge_attr is not None and data.edge_attr.dim() == 1:
        data.edge_attr = data.edge_attr.unsqueeze(-1)
    return data