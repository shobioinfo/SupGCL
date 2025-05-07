import random
import torch
from utils import to_device
from torch_geometric.data import Batch, Data 

def apply_virtual_knockdown(graph: Data, knockdown_gene_idx: int) -> Data:
    x = graph.x.clone()
    x[knockdown_gene_idx] = 0
    mask = (graph.edge_index[0] != knockdown_gene_idx) & (graph.edge_index[1] != knockdown_gene_idx)
    edge_index = graph.edge_index[:, mask]
    edge_attr = graph.edge_attr[mask] if graph.edge_attr is not None else None
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

class TeacherSampler:
    
    def __init__(self, lincs_graphs, sample_ids_list, kd_meta, model, device, subsample_size):
        """
        lincs_graphs: list of Data objects for LINCS KD graphs
        sample_ids_list: list of sample IDs in same order as lincs_graphs
        kd_meta: dict mapping kd_gene -> list of sample_id strings
        model: the shared GNN encoder + head
        device: torch.device
        subsample_size: int, size of subset C for denominator approximation
        """
        self.graphs = lincs_graphs
        self.sample_ids = sample_ids_list
        self.kd_meta = kd_meta
        self.model = model
        self.device = device
        self.subsample_size = subsample_size

    def sample(self, tau_sim: float):
        kd_list = list(self.kd_meta.keys())
        V = len(kd_list)

        # ① a, b を全 KD 遺伝子から一様サンプリング
        a = random.choice(kd_list)
        b = random.choice(kd_list)

        # ② 分母近似用の部分集合 C を一様サンプリング
        K = min(V, self.subsample_size)
        cand = random.sample(kd_list, K)

        # ③ H_a, H_b, H_c の Data オブジェクトを集める
        H_a = to_device(
            self.graphs[self.sample_ids.index(random.choice(self.kd_meta[a]))],
            self.device
        )
        H_b = to_device(
            self.graphs[self.sample_ids.index(random.choice(self.kd_meta[b]))],
            self.device
        )
        views = [H_a, H_b]
        for c in cand:
            if c == a:
                views.append(H_a)
            else:
                H_c = to_device(
                    self.graphs[self.sample_ids.index(random.choice(self.kd_meta[c]))],
                    self.device
                )
                views.append(H_c)

        # ④ 一括 Batch 処理で埋め込みを計算
        batch = Batch.from_data_list(views)
        batch = to_device(batch, self.device)
        Z_all = self.model(batch.x, batch.edge_index, batch.edge_attr)
        # 各サブグラフのノード数で分割
        sizes = [g.num_nodes for g in views]
        splits = torch.split(Z_all, sizes, dim=0)
        Za, Zb, *Zc_list = splits
        Zc = torch.stack(Zc_list, dim=0)  # shape: [K, n, d]

        # ⑤ フロベニウス内積 → log_num, log_denom
        n = Za.size(0)
        sim_ab = torch.einsum('nd,nd->', Za, Zb) / n                 # scalar
        sims_c = torch.einsum('nd,knd->k', Za, Zc) / n               # (K,)
        log_num   = sim_ab / tau_sim                                 # scalar
        log_denom = torch.logsumexp(sims_c / tau_sim, dim=0) + torch.log(torch.tensor(V/K, device=Za.device))

        # ⑥ p_theta(b|a) を Tensor scalar で返す
        p_ba = torch.exp(log_num - log_denom)                        # Tensor (0-dim)

        return a, b, p_ba, cand