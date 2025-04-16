# train.py
import os
import time
import argparse
import torch
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch

from data import load_tcga_graphs, split_graphs, get_dataloaders, to_device, get_dense_adj_for_graph
from models import GraphTransformerEncoder, Encoder, Online, Target
from utils import set_seed

def train_epoch(online_model, target_model, optimizer_online, optimizer_target, loader, device, global_hop):
    online_model.train()
    target_model.train()
    total_online_loss = 0.0
    total_target_loss = 0.0
    count = 0

    for batch in loader:
        graphs_in_batch = batch.to_data_list()
        for data in graphs_in_batch:
            data = to_device(data, device)
            dense_adj = get_dense_adj_for_graph(data)
            # --- オンライン側の更新 ---
            optimizer_online.zero_grad()
            _, h_pred, h_target = online_model(data.x, data.edge_index, data.edge_attr, dense_adj, global_hop)
            loss_online = online_model.get_loss(h_pred, h_target.detach())
            loss_online.backward()
            optimizer_online.step()
            online_model.update_target_encoder()
            total_online_loss += loss_online.item()
            # --- ターゲット側の更新 (RSM損失) ---
            optimizer_target.zero_grad()
            h_target_only = target_model(data.x, data.edge_index, data.edge_attr)
            loss_target = target_model.get_loss(h_target_only)
            loss_target.backward()
            optimizer_target.step()
            total_target_loss += loss_target.item()
            count += 1
    return total_online_loss / count, total_target_loss / count

@torch.no_grad()
def test_epoch(online_model, target_model, loader, device, global_hop):
    online_model.eval()
    target_model.eval()
    total_online_loss = 0.0
    total_target_loss = 0.0
    count = 0

    for batch in loader:
        graphs_in_batch = batch.to_data_list()
        for data in graphs_in_batch:
            data = to_device(data, device)
            dense_adj = get_dense_adj_for_graph(data)
            _, h_pred, h_target = online_model(data.x, data.edge_index, data.edge_attr, dense_adj, global_hop)
            loss_online = online_model.get_loss(h_pred, h_target.detach())
            total_online_loss += loss_online.item()
            h_target_only = target_model(data.x, data.edge_index, data.edge_attr)
            loss_target = target_model.get_loss(h_target_only)
            total_target_loss += loss_target.item()
            count += 1
    return total_online_loss / count, total_target_loss / count

def main():
    parser = argparse.ArgumentParser(description="SGRL for TCGA Gene Regulatory Network Representation Learning")
    # ファイルパス・ディレクトリ設定
    parser.add_argument('--tcga-graphs-path', type=str, 
                        default='/home/8/uu04598/Breast_GCL/data/graph_data_object/tcga_graphs.pkl',
                        help='TCGAグラフデータのpickleファイルパス')
    parser.add_argument('--checkpoint-dir', type=str,
                        default='/home/8/uu04598/Breast_GCL/Pretrain/SGRL/checkpoint',
                        help='チェックポイント保存ディレクトリ')
    parser.add_argument('--log-dir', type=str, default='./runs',
                        help='TensorBoardログ保存ディレクトリ')
    # ハイパーパラメータ
    parser.add_argument('--seed', type=int, default=42, help='乱数シード')
    parser.add_argument('--batch-size', type=int, default=8, help='バッチサイズ')
    parser.add_argument('--num-epochs', type=int, default=2000, help='エポック数')
    parser.add_argument('--lr-online', type=float, default=5e-4, help='オンライン側学習率')
    parser.add_argument('--lr-target', type=float, default=5e-4, help='ターゲット側学習率')
    parser.add_argument('--global-hop', type=int, default=3, help='グローバル拡散のホップ数')
    # モデルパラメータ
    parser.add_argument('--hidden-channels', type=int, default=64, help='エンコーダ隠れ層次元')
    parser.add_argument('--proj-dim', type=int, default=64, help='エンコーダ出力／射影次元')
    parser.add_argument('--num-heads', type=int, default=8, help='TransformerConvのヘッド数')
    parser.add_argument('--momentum', type=float, default=0.99, help='ターゲットエンコーダのEMA更新係数')

    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ディレクトリ名にハイパーパラメータ情報を含む例
    run_name = f"lrOnline{args.lr_online}_ghop{args.global_hop}_proj{args.proj_dim}"
    log_dir = os.path.join(args.log_dir, run_name)
    checkpoint_dir = os.path.join(args.checkpoint_dir, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # グラフデータの読み込みとDataLoader作成
    graphs = load_tcga_graphs(args.tcga_graphs_path)
    train_graphs, test_graphs = split_graphs(graphs)
    train_loader, test_loader = get_dataloaders(train_graphs, test_graphs, args.batch_size)

    # モデル初期化
    in_channels = graphs[0].x.shape[1]
    online_encoder = Encoder(in_channels, args.hidden_channels, args.proj_dim, args.num_heads).to(device)
    target_encoder = Encoder(in_channels, args.hidden_channels, args.proj_dim, args.num_heads).to(device)
    target_encoder.load_state_dict(online_encoder.state_dict())  # 同一初期化

    online_model = Online(online_encoder, target_encoder, args.proj_dim, args.momentum).to(device)
    target_model = Target(target_encoder).to(device)

    optimizer_online = torch.optim.AdamW(online_model.parameters(), lr=args.lr_online)
    optimizer_target = torch.optim.AdamW(target_model.parameters(), lr=args.lr_target)

    tag = f"SGRL_TCGA_{int(time.time())}"
    print("=== Pretraining SGRL ===")
    
    best_test_online_loss = float('inf')
    best_test_target_loss = float('inf')

    for epoch in range(1, args.num_epochs + 1):
        train_online_loss, train_target_loss = train_epoch(online_model, target_model,
                                                           optimizer_online, optimizer_target,
                                                           train_loader, device, args.global_hop)
        test_online_loss, test_target_loss = test_epoch(online_model, target_model,
                                                        test_loader, device, args.global_hop)
        writer.add_scalar('Loss/train_online', train_online_loss, epoch)
        writer.add_scalar('Loss/train_target', train_target_loss, epoch)
        writer.add_scalar('Loss/test_online', test_online_loss, epoch)
        writer.add_scalar('Loss/test_target', test_target_loss, epoch)
        print(f"Epoch {epoch:03d} | Train Online: {train_online_loss:.4f} | Train Target: {train_target_loss:.4f} | Test Online: {test_online_loss:.4f} | Test Target: {test_target_loss:.4f}")

        # 50エポックごとにチェックポイント保存
        if epoch % 50 == 0:
            ckpt_online = os.path.join(checkpoint_dir, f'checkpoint_online_{tag}_epoch_{epoch}.pt')
            ckpt_target = os.path.join(checkpoint_dir, f'checkpoint_target_{tag}_epoch_{epoch}.pt')
            torch.save(online_model.state_dict(), ckpt_online)
            torch.save(target_model.state_dict(), ckpt_target)
            print(f"Checkpoint saved: {ckpt_online}, {ckpt_target}")

    writer.close()

    # 最終的に学習済みモデルを保存
    final_online = os.path.join(checkpoint_dir, f'pretrained_online_{tag}.pt')
    final_target = os.path.join(checkpoint_dir, f'pretrained_target_{tag}.pt')
    torch.save(online_model.state_dict(), final_online)
    torch.save(target_model.state_dict(), final_target)
    print("Pretraining finished. Models are saved.")

if __name__ == '__main__':
    main()
