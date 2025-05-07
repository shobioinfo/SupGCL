import random
import torch
from utils import to_device
from torch_geometric.data import Data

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
        """
        self.graphs = lincs_graphs
        self.sample_ids = sample_ids_list
        self.kd_meta = kd_meta
        self.model = model
        self.device = device
        self.subsample_size = subsample_size

    def sample(self, tau_sim: float):
        kd_list = list(self.kd_meta.keys())

        # ① a, b をまず一様サンプリング
        a = random.choice(kd_list)
        b = random.choice(kd_list)

        # ② 分母近似用の部分集合 cand を一様サンプリング
        C_size = min(len(kd_list), self.subsample_size)
        cand   = random.sample(kd_list, C_size)

        # ③ emb_a, emb_b, emb_c の取得
        sample_id_a = random.choice(self.kd_meta[a])
        idx_a       = self.sample_ids.index(sample_id_a)
        H_a         = to_device(self.graphs[idx_a], self.device)

        sample_id_b = random.choice(self.kd_meta[b])
        idx_b       = self.sample_ids.index(sample_id_b)
        H_b         = to_device(self.graphs[idx_b], self.device)

        with torch.no_grad():
            emb_a = self.model(H_a.x, H_a.edge_index, H_a.edge_attr)  # (n,d)
            emb_b = self.model(H_b.x, H_b.edge_index, H_b.edge_attr)  # (n,d)

            # 部分集合 cand に対する emb_c
            emb_c_list = []
            for c in cand:
                if c == a:
                    emb_c_list.append(emb_a)
                else:
                    sample_id_c = random.choice(self.kd_meta[c])
                    idx_c       = self.sample_ids.index(sample_id_c)
                    H_c         = to_device(self.graphs[idx_c], self.device)
                    emb_c_list.append(self.model(H_c.x, H_c.edge_index, H_c.edge_attr))
            emb_c = torch.stack(emb_c_list, dim=0)  # (|C|,n,d)

        # ④ フロベニウス内積で分子・分母近似
        sim_ab = torch.einsum('nd,nd->', emb_a, emb_b) / emb_a.size(0)      # scalar
        sims_c = torch.einsum('nd,knd->k', emb_a, emb_c) / emb_a.size(0)    # (|C|,)

        num   = torch.exp(sim_ab / tau_sim)                                # scalar
        denom = (torch.exp(sims_c / tau_sim).sum() * (len(kd_list)/len(cand)))  # scalar
        p_ba  = num / denom

        # ⑥ a, b, 近似確率 p(b|a) と 部分集合 cand を返す
        return a, b, p_ba, cand
