<<<<<<< HEAD
# train.py
import os
import random
import argparse
import torch
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch

from data import load_tcga_graphs, split_graphs, get_dataloaders, apply_virtual_knockdown, to_device
from models import GraphEncoder, GRACEModel
from utils import set_seed, symmetric_node_contrast_loss

def train_epoch(model, loader, optimizer, device, tau):
    model.train()
    total_loss = 0.0
    num_graphs = 0
    
    for batch in loader:
=======
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pickle
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import TransformerConv
# ===============================================
# 0. シード固定（再現性のため）
# ===============================================
seed = 42
random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===============================================
# 1. TCGA患者グラフの読み込み
# ===============================================
tcga_graphs_path = '/home/8/uu04598/Breast_GCL/data/graph_data_object/tcga_graphs.pkl'
with open(tcga_graphs_path, 'rb') as f:
    graphs = pickle.load(f)  # Dataオブジェクトのリストと想定
print(f"Loaded {len(graphs)} graphs from TCGA dataset.")

# ===============================================
# 2. データ拡張：バーチャルノックダウン
# ===============================================
def apply_virtual_knockdown(graph, knockdown_gene_idx):
    """
    指定した遺伝子の特徴量を0にし、その遺伝子に接続するエッジを削除して
    仮想ノックダウン操作を適用する。
    """
    x = graph.x.clone()
    x[knockdown_gene_idx] = 0
    # knockdown対象のノードが関与するエッジを削除
    mask = (graph.edge_index[0] != knockdown_gene_idx) & (graph.edge_index[1] != knockdown_gene_idx)
    edge_index = graph.edge_index[:, mask]
    edge_attr = graph.edge_attr[mask] if graph.edge_attr is not None else None
    if edge_attr is not None and edge_attr.dim() == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

# ===============================================
# 3. データの分割 (train:test = 8:2)
# ===============================================
random.shuffle(graphs)
num_total = len(graphs)
num_train = int(0.8 * num_total)
train_graphs = graphs[:num_train]
test_graphs  = graphs[num_train:]
print(f"Train graphs: {len(train_graphs)}, Test graphs: {len(test_graphs)}")

# DataLoader の作成（バッチサイズ：8）
batch_size = 8
train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)

# ===============================================
# 4. GNNエンコーダ（GraphTransformerEncoder）の実装
# ===============================================
class GraphEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_heads=8):
        """
        TransformerConv レイヤーを5層重ねたエンコーダ。
        """
        super(GraphEncoder, self).__init__()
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

# ===============================================
# 5. プロジェクションヘッド付き GraphCL モデルの定義（ノードレベル出力）
# ===============================================
class GraphCLModel(nn.Module):
    def __init__(self, encoder, proj_hidden_dim=64, proj_out_dim=64):
        """
        GraphCLModel は、GNNエンコーダの出力（各ノードの埋め込み）に対してプロジェクションヘッド（MLP）を追加し、
        対照学習用のノードレベル埋め込みを生成する。
        """
        super(GraphCLModel, self).__init__()
        self.encoder = encoder
        # ここではエンコーダ出力次元を64 (out_channels) と仮定
        self.projection_head = nn.Sequential(
            nn.Linear(64, proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_out_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        h = self.encoder(x, edge_index, edge_attr)  # 各ノードの埋め込み
        z = self.projection_head(h)               # 対照学習用の表現
        return z

# ===============================================
# 6. GRACEのノードレベル対照損失の定義
# ===============================================
def node_contrast_loss(z1, z2, tau=0.5):
    """
    GRACEで用いられるノードレベルの対照損失を計算する関数。
    z1, z2 は同一グラフの2つの拡張ビューから得られたノード埋め込み [N, d]。
    """
    # ノードごとにL2正規化
    z1_norm = F.normalize(z1, p=2, dim=1)
    z2_norm = F.normalize(z2, p=2, dim=1)
    # 内積で類似度（cos類似度相当）を計算
    refl_sim = torch.exp(torch.mm(z1_norm, z1_norm.t()) / tau)  # 同一ビュー内
    between_sim = torch.exp(torch.mm(z1_norm, z2_norm.t()) / tau)  # 異なるビュー間
    # 正例は同一ノードの2ビュー間の類似度（対角成分）
    pos_sim = torch.diag(between_sim)
    # 分母：同一ビュー間と異なるビュー間の全類似度の和から自身の同一ビュー内（対角成分）を除く
    denom = (refl_sim.sum(dim=1) - torch.diag(refl_sim)) + between_sim.sum(dim=1)
    loss = -torch.log(pos_sim / denom)
    return loss.mean()

def symmetric_node_contrast_loss(z1, z2, tau=0.5):
    """
    両方向（z1→z2, z2→z1）の損失の平均を計算する。
    """
    loss1 = node_contrast_loss(z1, z2, tau)
    loss2 = node_contrast_loss(z2, z1, tau)
    return 0.5 * (loss1 + loss2)

# ===============================================
# 7. データをデバイスに移動する関数
# ===============================================
def to_device(data, device):
    data.x = data.x.to(device)
    data.edge_index = data.edge_index.to(device)
    if data.edge_attr is not None:
        data.edge_attr = data.edge_attr.to(device)
        if data.edge_attr.dim() == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)
    if hasattr(data, 'batch') and data.batch is not None:
        data.batch = data.batch.to(device)
    return data

# ===============================================
# 8. モデル初期化とオプティマイザ設定
# ===============================================
in_channels = graphs[0].x.shape[1]
hidden_channels = 64
out_channels = 64
encoder = GraphEncoder(in_channels, hidden_channels, out_channels, num_heads=8)
model = GraphCLModel(encoder, proj_hidden_dim=64, proj_out_dim=64).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
writer = SummaryWriter(log_dir='./runs/tcga_grace_1e-4')

# ===============================================
# 9. 学習ループ（各バッチ内でグラフごとに個別に損失計算し、平均損失に対して勾配更新）
# ===============================================
num_epochs = 2000
tau = 0.5

for epoch in range(1, num_epochs + 1):
    model.train()
    total_loss = 0.0
    num_graphs = 0

    for batch in train_loader:
        # バッチ内の各グラフを個別に扱う
>>>>>>> a0723a280b00618ea0dd271bd6f743198ca6e3d8
        data_list = batch.to_data_list()
        batch_loss = 0.0
        for graph in data_list:
            graph = to_device(graph, device)
            num_nodes = graph.x.size(0)
            if num_nodes == 0:
                continue
<<<<<<< HEAD
            # 2つの拡張ビューを生成（ランダムに異なるノードをノックダウン）
=======
            # 2種類の拡張ビューを生成（ランダムに2つの遺伝子ノードを選んでノックダウン）
>>>>>>> a0723a280b00618ea0dd271bd6f743198ca6e3d8
            idx1 = random.randint(0, num_nodes - 1)
            idx2 = random.randint(0, num_nodes - 1)
            if num_nodes > 1:
                while idx2 == idx1:
                    idx2 = random.randint(0, num_nodes - 1)
            view1 = apply_virtual_knockdown(graph, idx1)
            view2 = apply_virtual_knockdown(graph, idx2)
<<<<<<< HEAD
            batch_view1 = Batch.from_data_list([view1])
            batch_view2 = Batch.from_data_list([view2])
            
=======
            # 個別グラフについて、Batch.from_data_list でバッチ化（1グラフのみ）
            batch_view1 = Batch.from_data_list([view1])
            batch_view2 = Batch.from_data_list([view2])
            # 順伝播：各グラフのノード埋め込みを取得
>>>>>>> a0723a280b00618ea0dd271bd6f743198ca6e3d8
            z1 = model(batch_view1.x, batch_view1.edge_index, batch_view1.edge_attr)
            z2 = model(batch_view2.x, batch_view2.edge_index, batch_view2.edge_attr)
            loss_graph = symmetric_node_contrast_loss(z1, z2, tau)
            batch_loss += loss_graph
            num_graphs += 1
        if num_graphs > 0:
<<<<<<< HEAD
=======
            # バッチ内の各グラフの平均損失に対して逆伝播
>>>>>>> a0723a280b00618ea0dd271bd6f743198ca6e3d8
            batch_loss = batch_loss / num_graphs
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item()
<<<<<<< HEAD
    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0
    return avg_loss

def evaluate(model, loader, device, tau):
    model.eval()
    total_loss = 0.0
    num_graphs = 0
    with torch.no_grad():
        for batch in loader:
=======

    avg_train_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
    writer.add_scalar('Loss/train', avg_train_loss, epoch)
    print(f"Epoch {epoch:04d}: Train Loss = {avg_train_loss:.4f}")

    # --- テストフェーズ ---
    model.eval()
    total_test_loss = 0.0
    num_test_graphs = 0
    with torch.no_grad():
        for batch in test_loader:
>>>>>>> a0723a280b00618ea0dd271bd6f743198ca6e3d8
            data_list = batch.to_data_list()
            for graph in data_list:
                graph = to_device(graph, device)
                num_nodes = graph.x.size(0)
                if num_nodes == 0:
                    continue
                idx1 = random.randint(0, num_nodes - 1)
                idx2 = random.randint(0, num_nodes - 1)
                if num_nodes > 1:
                    while idx2 == idx1:
                        idx2 = random.randint(0, num_nodes - 1)
                view1 = apply_virtual_knockdown(graph, idx1)
                view2 = apply_virtual_knockdown(graph, idx2)
                batch_view1 = Batch.from_data_list([view1])
                batch_view2 = Batch.from_data_list([view2])
                z1 = model(batch_view1.x, batch_view1.edge_index, batch_view1.edge_attr)
                z2 = model(batch_view2.x, batch_view2.edge_index, batch_view2.edge_attr)
                loss_graph = symmetric_node_contrast_loss(z1, z2, tau)
<<<<<<< HEAD
                total_loss += loss_graph.item()
                num_graphs += 1
    avg_loss = total_loss / num_graphs if num_graphs > 0 else 0
    return avg_loss

def main():
    parser = argparse.ArgumentParser(description="GRACE for TCGA Gene Regulatory Network Representation Learning")
    
    # ファイルパス・ディレクトリ設定
    parser.add_argument('--tcga-graphs-path', type=str,
                        default='/home/8/uu04598/Breast_GCL/data/graph_data_object/tcga_graphs.pkl',
                        help='TCGAグラフデータのpickleファイルパス')
    parser.add_argument('--checkpoint-dir', type=str,
                        default='/home/8/uu04598/Breast_GCL/GRACE/checkpoints',
                        help='チェックポイント保存ディレクトリ')
    parser.add_argument('--log-dir', type=str, default='./runs',
                        help='TensorBoardログ保存ディレクトリ')
    
    # ハイパーパラメータ
    parser.add_argument('--seed', type=int, default=42, help='乱数シード')
    parser.add_argument('--batch-size', type=int, default=8, help='バッチサイズ')
    parser.add_argument('--learning-rate', type=float, default=1e-4, help='学習率')
    parser.add_argument('--num-epochs', type=int, default=2000, help='エポック数')
    parser.add_argument('--tau', type=float, default=0.5, help='温度パラメータ tau')
    
    # モデルパラメータ
    parser.add_argument('--hidden-channels', type=int, default=64, help='GraphEncoder 隠れ層次元')
    parser.add_argument('--out-channels', type=int, default=64, help='GraphEncoder 出力次元')
    parser.add_argument('--num-heads', type=int, default=8, help='TransformerConv ヘッド数')
    parser.add_argument('--proj-hidden-dim', type=int, default=64, help='プロジェクションヘッド中間次元')
    parser.add_argument('--proj-out-dim', type=int, default=64, help='プロジェクションヘッド出力次元')
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # ハイパーパラメータをディレクトリ名に含める例
    run_name = f"lr{args.learning_rate}_tau{args.tau}_projout{args.proj_out_dim}"
    log_dir = os.path.join(args.log_dir, run_name)
    checkpoint_dir = os.path.join(args.checkpoint_dir, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # グラフデータの読み込みとDataLoader作成
    graphs = load_tcga_graphs(args.tcga_graphs_path)
    train_graphs, test_graphs = split_graphs(graphs)
    train_loader, test_loader = get_dataloaders(train_graphs, test_graphs, args.batch_size)
    
    # モデル初期化：入力次元は最初のグラフから取得
    in_channels = graphs[0].x.shape[1]
    encoder = GraphEncoder(in_channels, args.hidden_channels, args.out_channels, num_heads=args.num_heads)
    # encoder_out_dim は、ここでは out_channels として扱う
    model = GRACEModel(encoder, proj_hidden_dim=args.proj_hidden_dim, proj_out_dim=args.proj_out_dim, encoder_out_dim=args.out_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # 学習ループ
    for epoch in range(1, args.num_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, args.tau)
        test_loss = evaluate(model, test_loader, device, args.tau)
        
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/test', test_loss, epoch)
        print(f"Epoch {epoch:04d}: Train Loss = {train_loss:.4f}, Test Loss = {test_loss:.4f}")
        
        if epoch % 100 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")
    
    writer.close()

if __name__ == '__main__':
    main()
=======
                total_test_loss += loss_graph.item()
                num_test_graphs += 1
    avg_test_loss = total_test_loss / num_test_graphs if num_test_graphs > 0 else 0
    writer.add_scalar('Loss/test', avg_test_loss, epoch)
    print(f"Epoch {epoch:04d}: Test Loss  = {avg_test_loss:.4f}")

    # 100エポックごとにチェックポイントを保存
    if epoch % 100 == 0:
        checkpoint_dir = '/home/8/uu04598/Breast/GRACE/checkpoints/1e-4'
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_1e-4_epoch_{epoch}.pt')
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

writer.close()
>>>>>>> a0723a280b00618ea0dd271bd6f743198ca6e3d8

