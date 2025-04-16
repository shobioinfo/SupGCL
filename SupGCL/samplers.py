# samplers.py
import random
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

def apply_virtual_knockdown(graph: Data, knockdown_gene_idx: int) -> Data:
    """
    指定されたノード（遺伝子）の表現を 0 にし、そのノードに接続するエッジを削除する仮想ノックダウン
    """
    x = graph.x.clone()
    x[knockdown_gene_idx] = 0
    mask = (graph.edge_index[0] != knockdown_gene_idx) & (graph.edge_index[1] != knockdown_gene_idx)
    edge_index = graph.edge_index[:, mask]
    edge_attr = graph.edge_attr[mask] if graph.edge_attr is not None else None
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def sample_teacher_view(kd_gene, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids):
    """
    kd_gene に対応するサンプルIDリストからランダムに 1 つ選び、
    対応する LINCS KD グラフを返す
    """
    sample_id = random.choice(kd_gene_to_sample_ids[kd_gene])
    index = lincs_sample_ids.index(sample_id)
    return lincs_kd_graphs[index]

def sample_teacher_views(model, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids, subsample_size: int):
    """
    1 つの kd_gene (a_kd) を選び、残りから subsample_size 個を候補として
    教師側の複数ビューをサンプリングする。
    学習には a_kd から得たビュー H_a と、候補からサンプリングされた H_b を返す。
    また、各候補との類似度から softmax を計算して teacher の分布 teacher_p を得る。
    """
    kd_gene_full_list = list(kd_gene_to_sample_ids.keys())
    a_kd = random.choice(kd_gene_full_list)
    candidate_pool = [kd for kd in kd_gene_full_list if kd != a_kd]
    if len(candidate_pool) > subsample_size:
        candidate_kd_list = random.sample(candidate_pool, subsample_size)
    else:
        candidate_kd_list = candidate_pool
    K = len(candidate_kd_list)
    
    H_list = []
    with torch.no_grad():
        for kd in candidate_kd_list:
            H_temp = sample_teacher_view(kd, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids)
            H_list.append(H_temp)
        Z_H_list = []
        for H in H_list:
            emb = model(H.x, H.edge_index, H.edge_attr)
            Z_H_list.append(emb)
    Z_H = torch.stack(Z_H_list, dim=0)  # shape: [K, N, d]
    
    H_a = sample_teacher_view(a_kd, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids)
    with torch.no_grad():
        Z_H_a = model(H_a.x, H_a.edge_index, H_a.edge_attr)
    
    V_size = Z_H_a.size(0)
    sims = []
    for j in range(K):
        Z_H_j = Z_H[j]
        num = torch.trace(torch.matmul(Z_H_a.T, Z_H_j))
        sims.append(num / (V_size + 1e-8))
    sims = torch.stack(sims)
    scaled_sims = sims * (V_size / K)
    teacher_p = F.softmax(scaled_sims, dim=0)
    # b_kd は候補から teacher_p に基づいてサンプル
    b_idx = torch.multinomial(teacher_p, num_samples=1).item()
    b_kd = candidate_kd_list[b_idx]
    H_b = sample_teacher_view(b_kd, kd_gene_to_sample_ids, lincs_kd_graphs, lincs_sample_ids)
    return H_a, H_b, a_kd, b_kd, teacher_p, candidate_kd_list

def sample_student_views(a_kd, b_kd, tcga_graphs):
    """
    TCGA グラフからランダムに 1 つ選び、a_kd, b_kd の仮想ノックダウンを適用して
    2 つのビューを返す。
    """
    G = random.choice(tcga_graphs)
    a_node = int(a_kd)
    b_node = int(b_kd)
    from samplers import apply_virtual_knockdown  # 循環参照に注意
    G_a = apply_virtual_knockdown(G, knockdown_gene_idx=a_node)
    G_b = apply_virtual_knockdown(G, knockdown_gene_idx=b_node)
    return G_a, G_b
