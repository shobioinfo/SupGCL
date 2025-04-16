# train.py
import os
import time
import argparse
import random
import torch
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import DataLoader, Batch

from data import load_graphs, split_graphs, get_dataloaders, move_all_to_device, to_device
from models import SupGCLModel
from samplers import sample_teacher_views, sample_student_views
from losses import symmetric_info_nce_loss, compute_loss_arg_full
from utils import set_seed

def train_epoch(model, tcga_graphs, train_loader, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids, tau_nce, tau_sim, subsample_size):
    model.train()
    total_loss = 0.0
    total_info_loss = 0.0
    total_arg_loss = 0.0
    batch_count = 0

    for batch in train_loader:
        batch = to_device(batch, device)
        data_list = [to_device(data, device) for data in batch.to_data_list()]
        
        graph_losses = []
        info_losses = []
        arg_losses = []
        for graph in data_list:
            if graph.x.size(0) == 0:
                continue
            # 教師側サンプリング時に subsample_size 引数を直接使用
            H_a, H_b, a_kd, b_kd, teacher_p, candidate_kd_list = sample_teacher_views(
                model,
                subsample_size=subsample_size, 
                kd_gene_to_sample_ids=kd_gene_to_sample_ids, 
                lincs_kd_graphs=lincs_kd_graphs, 
                lincs_sample_ids=lincs_sample_ids)
            # 学習側サンプリング
            G_a, G_b = sample_student_views(a_kd, b_kd, tcga_graphs)
            Z_H_a = model(H_a.x, H_a.edge_index, H_a.edge_attr)
            Z_G_a = model(G_a.x, G_a.edge_index, G_a.edge_attr)
            Z_G_b = model(G_b.x, G_b.edge_index, G_b.edge_attr)
            
            loss_info = symmetric_info_nce_loss(Z_G_a, Z_G_b, tau_nce)
            loss_arg = compute_loss_arg_full(teacher_p, Z_G_a, candidate_kd_list, model, tcga_graphs, tau_sim)
            loss_graph = loss_info + loss_arg
            
            graph_losses.append(loss_graph)
            info_losses.append(loss_info)
            arg_losses.append(loss_arg)
        
        if not graph_losses:
            continue
        
        batch_loss = sum(graph_losses) / len(graph_losses)
        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()
        
        total_loss += batch_loss.item()
        total_info_loss += sum(info_losses).item() / len(info_losses)
        total_arg_loss += sum(arg_losses).item() / len(arg_losses)
        batch_count += 1

    avg_loss = total_loss / batch_count if batch_count > 0 else 0
    avg_info = total_info_loss / batch_count if batch_count > 0 else 0
    avg_arg = total_arg_loss / batch_count if batch_count > 0 else 0
    return avg_loss, avg_info, avg_arg

def test_epoch(model, tcga_graphs, test_loader, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids, tau_nce, tau_sim, subsample_size):
    model.eval()
    total_loss = 0.0
    total_info = 0.0
    total_arg = 0.0
    batch_count = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = to_device(batch, device)
            data_list = [to_device(data, device) for data in batch.to_data_list()]
            batch_losses = []
            batch_info = []
            batch_arg = []
            for graph in data_list:
                if graph.x.size(0) == 0:
                    continue
                H_a, H_b, a_kd, b_kd, teacher_p, candidate_kd_list = sample_teacher_views(
                    model,
                    subsample_size=subsample_size, 
                    kd_gene_to_sample_ids=kd_gene_to_sample_ids, 
                    lincs_kd_graphs=lincs_kd_graphs, 
                    lincs_sample_ids=lincs_sample_ids)
                G_a, G_b = sample_student_views(a_kd, b_kd, tcga_graphs)
                Z_H_a = model(H_a.x, H_a.edge_index, H_a.edge_attr)
                Z_G_a = model(G_a.x, G_a.edge_index, G_a.edge_attr)
                Z_G_b = model(G_b.x, G_b.edge_index, G_b.edge_attr)
                loss_info = symmetric_info_nce_loss(Z_G_a, Z_G_b, tau_nce)
                loss_arg = compute_loss_arg_full(teacher_p, Z_G_a, candidate_kd_list, model, tcga_graphs, tau_sim)
                loss_graph = loss_info + loss_arg
                batch_losses.append(loss_graph)
                batch_info.append(loss_info)
                batch_arg.append(loss_arg)
            if not batch_losses:
                continue
            avg_batch_loss = sum(batch_losses) / len(batch_losses)
            total_loss += avg_batch_loss.item()
            total_info += sum(batch_info).item() / len(batch_info)
            total_arg += sum(batch_arg).item() / len(batch_arg)
            batch_count += 1
    avg_loss = total_loss / batch_count if batch_count > 0 else 0
    avg_info = total_info / batch_count if batch_count > 0 else 0
    avg_arg = total_arg / batch_count if batch_count > 0 else 0
    return avg_loss, avg_info, avg_arg


def main():
    parser = argparse.ArgumentParser(description="SupGCL for TCGA Gene Regulatory Network Representation Learning")
    
    # データ関連パス
    parser.add_argument('--tcga-graphs-path', type=str, default='/home/8/uu04598/Breast_GCL/data/graph_data_object/tcga_graphs.pkl',
                        help="TCGA グラフデータ (pickle)")
    parser.add_argument('--lincs-kd-graphs-path', type=str, default='/home/8/uu04598/Breast_GCL/data/graph_data_object/LINCS_KD_graphs.pkl',
                        help="LINCS KD グラフデータ (pickle)")
    parser.add_argument('--lincs-meta-path', type=str, default='/home/8/uu04598/Breast_GCL/data/meta_data/LINCS_KD_graphs_metadata.pkl',
                        help="LINCS KD グラフのメタデータ (pickle)")
    parser.add_argument('--kdmeta-path', type=str, default='/home/8/uu04598/Breast_GCL/data/meta_data/LINCS_sampleID_KDgene_metadata.pkl',
                        help="サンプルIDと KD 遺伝子のメタデータ (pickle)")
    
    # ログ、チェックポイント
    parser.add_argument('--checkpoint-dir', type=str, default='/home/8/uu04598/Breast_GCL/Pretrain/SupGCL/checkpoints',
                        help="チェックポイント保存ディレクトリ")
    parser.add_argument('--log-dir', type=str, default='./runs/SupGCL',
                        help="TensorBoard ログ保存ディレクトリ")
    
    # ハイパーパラメータ
    parser.add_argument('--seed', type=int, default=42, help="乱数シード")
    parser.add_argument('--batch-size', type=int, default=3, help="バッチサイズ")
    parser.add_argument('--num-epochs', type=int, default=2000, help="エポック数")
    parser.add_argument('--lr', type=float, default=1e-5, help="学習率")
    parser.add_argument('--tau-nce', type=float, default=0.5, help="InfoNCE 用温度")
    parser.add_argument('--tau-sim', type=float, default=0.5, help="KL損失 用温度")
    parser.add_argument('--subsample-size', type=int, default=32, help="サンプリングノード候補数")
    
    # モデルパラメータ
    parser.add_argument('--hidden-channels', type=int, default=64, help="エンコーダの隠れ層次元")
    parser.add_argument('--out-channels', type=int, default=64, help="エンコーダ出力（埋め込み）次元")
    parser.add_argument('--num-heads', type=int, default=8, help="TransformerConv のヘッド数")
    parser.add_argument('--proj-hidden', type=int, default=64, help="プロジェクションヘッド中間次元")
    parser.add_argument('--proj-out', type=int, default=64, help="プロジェクションヘッド出力次元")
    
    args = parser.parse_args()
    set_seed(args.seed)
    global device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ディレクトリ作成
    run_name = f"lr{args.lr}_tau{args.tau_nce}_proj{args.proj_out}"
    log_dir = os.path.join(args.log_dir, run_name)
    checkpoint_dir = os.path.join(args.checkpoint_dir, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # データ読み込み
    tcga_graphs, lincs_kd_graphs, lincs_sample_ids, knockdown_metadata = load_graphs(
        args.tcga_graphs_path, args.lincs_kd_graphs_path, args.lincs_meta_path, args.kdmeta_path)
    # kd_gene でグループ化し、サンプルIDの辞書を構築
    kd_gene_to_sample_ids = knockdown_metadata.groupby('kd_gene')['sample_id'].apply(list).to_dict()
    
    # グラフ分割と DataLoader の作成（TCGA は学習側）
    train_graphs, test_graphs = split_graphs(tcga_graphs)
    train_loader, test_loader = get_dataloaders(train_graphs, test_graphs, args.batch_size)
    
    # すべてのグラフをデバイスに移す（事前転送）
    tcga_graphs = move_all_to_device(tcga_graphs, device)
    lincs_kd_graphs = move_all_to_device(lincs_kd_graphs, device)
    
    # モデル初期化
    in_channels = tcga_graphs[0].x.shape[1]
    model = SupGCLModel(in_channels, args.hidden_channels, args.out_channels,
                        num_heads=args.num_heads, proj_hidden=args.proj_hidden, proj_out=args.proj_out).to(device)
    global optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    print("=== Training SupGCL Model ===")
    
    for epoch in range(1, args.num_epochs+1):
        train_loss, train_info, train_arg = train_epoch(model, tcga_graphs, train_loader,
                                                         kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids,
                                                         args.tau_nce, args.tau_sim, args.subsample_size)
        test_loss, test_info, test_arg = test_epoch(model, tcga_graphs, test_loader,
                                                    kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids,
                                                    args.tau_nce, args.tau_sim, args.subsample_size)
        writer.add_scalar('Loss/train_total', train_loss, epoch)
        writer.add_scalar('Loss/train_InfoNCE', train_info, epoch)
        writer.add_scalar('Loss/train_LossArg', train_arg, epoch)
        writer.add_scalar('Loss/test_total', test_loss, epoch)
        writer.add_scalar('Loss/test_InfoNCE', test_info, epoch)
        writer.add_scalar('Loss/test_LossArg', test_arg, epoch)
        print(f"Epoch {epoch:04d}: Train Loss = {train_loss:.4f}, InfoNCE = {train_info:.4f}, LossArg = {train_arg:.4f} | Test Loss = {test_loss:.4f}")
        
        if epoch % 100 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f'supgcl_epoch_{epoch}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

    writer.close()

if __name__ == '__main__':
    main()
