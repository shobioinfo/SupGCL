# train.py の修正スニペット

import torch
from torch_geometric.data import Batch
from samplers import apply_virtual_knockdown
from losses import info_nce_loss, loss_aug
from utils import to_device

def train_epoch(model, loader, sampler, optimizer, args, device):
    model.train()
    total_i = total_a = total = 0.0
    V = len(sampler.kd_meta)  # 全ノックダウン対象遺伝子数

    for batch in loader:
        graphs = batch.to_data_list()
        B = len(graphs)

        # ── ① サンプラーで a, b, p_ba, cand を取得 ──
        a, b, p_ba, cand = sampler.sample(args.tau_aug)
        # p_ba は 0-dim Tensor or float なので長さ B の Tensor に拡張
        if not isinstance(p_ba, torch.Tensor):
            p_ba = torch.tensor(p_ba, device=device)
        p_ba = p_ba.to(device).expand(B)  # shape: [B]

        # ── ② 学生側ビュー生成 ──
        G_a = Batch.from_data_list([apply_virtual_knockdown(g, a) for g in graphs])
        G_b = Batch.from_data_list([apply_virtual_knockdown(g, b) for g in graphs])
        G_a, G_b = to_device(G_a, device), to_device(G_b, device)

        Za = model(G_a.x, G_a.edge_index, G_a.edge_attr) \
                 .view(B, -1, args.proj_out)  # [B, n, d]
        Zb = model(G_b.x, G_b.edge_index, G_b.edge_attr) \
                 .view(B, -1, args.proj_out)  # [B, n, d]

        # ── ③ ノードレベル InfoNCE を計算し重み付け ──
        raw_info = info_nce_loss(Za, Zb, args.tau_nce)         # scalar
        # 重みは detach() して定数に
        weight = p_ba.detach()                                 # [B]
        # ここでもバッチ内で同一 weight なので scalar にまとめて
        l_info = V * weight[0] * raw_info                     # |V|·p_ba·InfoNCE

        # ── ④ 部分集合 cand で emb_c を作成 ──
        flat_c = [apply_virtual_knockdown(g, kd) for g in graphs for kd in cand]
        Bc     = Batch.from_data_list(flat_c)
        Bc     = to_device(Bc, device)
        Zc     = model(Bc.x, Bc.edge_index, Bc.edge_attr) \
                    .view(B, len(cand), -1, args.proj_out)  # [B, K, n, d]

        # ── ⑤ グラフレベル KL(Aug) ──
        # loss_aug の中で |V|·p_ba·(log p – log q) を計算
        l_aug = loss_aug(Za, Zb, Zc, p_ba, V, args.tau_aug)

        # ── ⑥ 合計損失  ──
        loss = l_info + l_aug
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_i += l_info.item()
        total_a += l_aug.item()
        total   += loss.item()

    return total_i/len(loader), total_a/len(loader), total/len(loader)


def test_epoch(model, loader, sampler, args, device):
    model.eval()
    total_i = total_a = total = 0.0
    V = len(sampler.kd_meta)

    with torch.no_grad():
        for batch in loader:
            graphs = batch.to_data_list()
            B = len(graphs)

            a, b, p_ba, cand = sampler.sample(args.tau_aug)
            if not isinstance(p_ba, torch.Tensor):
                p_ba = torch.tensor(p_ba, device=device)
            p_ba = p_ba.to(device).expand(B)

            G_a = Batch.from_data_list([apply_virtual_knockdown(g, a) for g in graphs])
            G_b = Batch.from_data_list([apply_virtual_knockdown(g, b) for g in graphs])
            G_a, G_b = to_device(G_a, device), to_device(G_b, device)

            Za = model(G_a.x, G_a.edge_index, G_a.edge_attr) \
                     .view(B, -1, args.proj_out)
            Zb = model(G_b.x, G_b.edge_index, G_b.edge_attr) \
                     .view(B, -1, args.proj_out)

            # InfoNCE も同様に重み付け
            raw_info = info_nce_loss(Za, Zb, args.tau_nce)
            weight   = p_ba.detach()
            l_info   = V * weight[0] * raw_info

            flat_c = [apply_virtual_knockdown(g, kd) for g in graphs for kd in cand]
            Bc = Batch.from_data_list(flat_c)
            Bc = to_device(Bc, device)
            Zc = model(Bc.x, Bc.edge_index, Bc.edge_attr) \
                     .view(B, len(cand), -1, args.proj_out)

            l_aug = loss_aug(Za, Zb, Zc, p_ba, V, args.tau_aug)

            total_i += l_info.item()
            total_a += l_aug.item()
            total   += (l_info + l_aug).item()

    return total_i/len(loader), total_a/len(loader), total/len(loader)
