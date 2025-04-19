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
        a = random.choice(kd_list)
        pool = [k for k in kd_list if k != a]
        cand = random.sample(pool, min(len(pool), self.subsample_size))
        # サンプルIDを指定してグラフを取得
        sample_id_a = random.choice(self.kd_meta[a])  # 文字列のサンプルID
        idx_a = self.sample_ids.index(sample_id_a)
        H_a = to_device(self.graphs[idx_a], self.device)
        with torch.no_grad():
            emb_a = self.model(H_a.x, H_a.edge_index, H_a.edge_attr)
            emb_c_list = []
            for k in cand:
                sample_id_c = random.choice(self.kd_meta[k])
                idx_c = self.sample_ids.index(sample_id_c)
                H_c = to_device(self.graphs[idx_c], self.device)
                emb_c_list.append(self.model(H_c.x, H_c.edge_index, H_c.edge_attr))
            emb_c = torch.stack(emb_c_list, dim=0)
        sims = torch.einsum('nd,knd->k', emb_a, emb_c).div(emb_a.size(0))
        p = torch.softmax(sims / tau_sim, dim=0)
        b = cand[torch.multinomial(p, 1).item()]
        return a, b, p, cand