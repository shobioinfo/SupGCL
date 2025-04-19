import torch
import torch.nn.functional as F

def info_nce_loss(Z_a, Z_b, tau_nce):
    B, n, d = Z_a.shape
    sims = torch.matmul(Z_a, Z_b.transpose(1,2)) / tau_nce
    sims_flat = sims.reshape(B*n, n)
    targets = torch.arange(n, device=Z_a.device).repeat(B)
    sims_rev = torch.matmul(Z_b, Z_a.transpose(1,2)) / tau_nce
    sims_rev_flat = sims_rev.reshape(B*n, n)
    return 0.5 * (F.cross_entropy(sims_flat, targets) + F.cross_entropy(sims_rev_flat, targets))


def loss_aug(emb_a, emb_c, p_teacher, tau_aug):
    # emb_c: [B, K, n, d]
    sims = (emb_a.unsqueeze(1) * emb_c).sum(dim=(2,3)) / tau_aug  # [B, K]
    q = torch.softmax(sims, dim=1)
    return (p_teacher * (torch.log(p_teacher+1e-8) - torch.log(q+1e-8))).sum(dim=1).mean()
