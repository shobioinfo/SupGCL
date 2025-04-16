# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

class GraphTransformerEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_heads):
        """
        TransformerConvレイヤーを5層重ねたエンコーダ
        """
        super(GraphTransformerEncoder, self).__init__()
        self.conv1 = TransformerConv(in_channels, hidden_channels, heads=num_heads, edge_dim=1, dropout=0.1)
        self.conv2 = TransformerConv(hidden_channels * num_heads, hidden_channels, heads=num_heads, edge_dim=1, dropout=0.1)
        self.conv3 = TransformerConv(hidden_channels * num_heads, hidden_channels, heads=num_heads, edge_dim=1, dropout=0.1)
        self.conv4 = TransformerConv(hidden_channels * num_heads, hidden_channels, heads=num_heads, edge_dim=1, dropout=0.1)
        self.conv5 = TransformerConv(hidden_channels * num_heads, out_channels, heads=1, edge_dim=1, dropout=0.1)

    def forward(self, x, edge_index, edge_attr):
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        x = F.relu(self.conv4(x, edge_index, edge_attr))
        x = self.conv5(x, edge_index, edge_attr)
        return x

class Encoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, proj_dim, num_heads):
        """
        Encoder は GraphTransformerEncoder に基づき、ノード表現とその射影表現を出力する
        """
        super(Encoder, self).__init__()
        self.encoder = GraphTransformerEncoder(in_channels, hidden_channels, proj_dim, num_heads)
        self.projection_head = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.PReLU(),
            nn.Dropout(0.1),
            nn.Linear(proj_dim, proj_dim)
        )
    def forward(self, x, edge_index, edge_attr):
        h = self.encoder(x, edge_index, edge_attr)  # ノード表現
        h_proj = self.projection_head(h)
        return h, h_proj

class Online(nn.Module):
    def __init__(self, online_encoder: Encoder, target_encoder: Encoder, hidden_dim: int, momentum: float):
        """
        Online モジュール：
         - オンラインエンコーダの出力から予測表現を生成
         - ターゲットエンコーダは EMA 更新される
        """
        super(Online, self).__init__()
        self.online_encoder = online_encoder
        self.target_encoder = target_encoder
        self.momentum = momentum
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.PReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def update_target_encoder(self):
        """EMA更新：オンラインエンコーダのパラメータを用いてターゲット側を更新"""
        for p_target, p_online in zip(self.target_encoder.parameters(), self.online_encoder.parameters()):
            p_target.data = self.momentum * p_target.data + (1 - self.momentum) * p_online.data

    def forward(self, x, edge_index, edge_attr, dense_adj, global_hop=3):
        # オンライン側の出力（h1）を取得
        h1, _ = self.online_encoder(x, edge_index, edge_attr)
        # TCM：多ホップ拡散により global な構造を統合
        h2 = h1.clone()
        for _ in range(global_hop):
            h2 = torch.matmul(dense_adj, h2)
        h = h1 + h2
        # 予測器で予測表現 h_pred を生成
        h_pred = self.predictor(h)
        # ターゲット側はEMA更新による安定した表現を返す（勾配計算は行わない）
        with torch.no_grad():
            h_target, _ = self.target_encoder(x, edge_index, edge_attr)
        return h, h_pred, h_target

    def get_loss(self, z_pred, z_target):
        """
        オンライン側の予測とターゲット表現とのコサイン類似度に基づいた損失
        """
        z_pred = F.normalize(z_pred, dim=-1, p=2)
        z_target = F.normalize(z_target, dim=-1, p=2)
        loss = (z_pred * z_target).sum(dim=-1)
        return -loss.mean()

    def embed(self, x, edge_index, edge_attr, dense_adj, global_hop):
        h1, _ = self.online_encoder(x, edge_index, edge_attr)
        h2 = h1.clone()
        for _ in range(global_hop):
            h2 = torch.matmul(dense_adj, h2)
        return h1, h2

class Target(nn.Module):
    def __init__(self, target_encoder: Encoder):
        super(Target, self).__init__()
        self.target_encoder = target_encoder

    def forward(self, x, edge_index, edge_attr):
        h_target, _ = self.target_encoder(x, edge_index, edge_attr)
        return h_target

    def get_loss(self, z):
        """
        RSM: 各ノードの表現が全体平均（散乱中心）から離れるよう促す損失
        """
        z = F.normalize(z, dim=-1, p=2)
        return -((z - z.mean(dim=0)).pow(2).sum(dim=1)).mean()
