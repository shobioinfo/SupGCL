# losses.py
import random
import torch
import torch.nn.functional as F

def info_nce_loss(z1, z2, tau):
    logits = torch.matmul(z1, z2.t()) / tau
    targets = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, targets)

def symmetric_info_nce_loss(z1, z2, tau):
    return 0.5 * (info_nce_loss(z1, z2, tau) + info_nce_loss(z2, z1, tau))

def compute_q_b_given_a(student_anchor_embedding, candidate_kd_list, model, tcga_graphs, tau_sim):
    sims = []
    K = len(candidate_kd_list)
    V_size = student_anchor_embedding.size(0)
    for kd in candidate_kd_list:
        G_candidate = random.choice(tcga_graphs)
        candidate_idx = int(kd)
        from samplers import apply_virtual_knockdown
        G_view = apply_virtual_knockdown(G_candidate, knockdown_gene_idx=candidate_idx)
        Z_candidate = model(G_view.x, G_view.edge_index, G_view.edge_attr)
        num = torch.trace(torch.matmul(student_anchor_embedding.T, Z_candidate))
        sims.append(num / (V_size + 1e-8))
    sims = torch.stack(sims)
    q_b_given_a = F.softmax(sims / tau_sim, dim=0)
    return q_b_given_a

def compute_loss_arg_full(teacher_p, student_anchor_embedding, candidate_kd_list, model, tcga_graphs, tau_sim):
    q_b_given_a = compute_q_b_given_a(student_anchor_embedding, candidate_kd_list, model, tcga_graphs, tau_sim)
    kl = torch.sum(teacher_p * (torch.log(teacher_p + 1e-8) - torch.log(q_b_given_a + 1e-8)))
    return kl
