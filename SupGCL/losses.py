# losses.py

import torch
import torch.nn.functional as F

def info_nce_loss(Z_a, Z_b, tau_nce):
    B, n, d = Z_a.shape
    sims = torch.matmul(Z_a, Z_b.transpose(1,2)) / tau_nce   # [B, n, n]
    flat = sims.reshape(B*n, n)                              # [B*n, n]
    targets = torch.arange(n, device=Z_a.device).repeat(B)   # [B*n]
    return F.cross_entropy(flat, targets)


def loss_aug(emb_a, emb_b, emb_c, p_ba, V, tau_aug, eps=1e-8):
    """
    emb_a : [B, n, d]
    emb_b : [B, n, d]
    emb_c : [B, K, n, d]
    p_ba   : Tensor [B]   <-- 勾配 ON の p_theta(b|a)

    V      : int
    """
    B, n, d = emb_a.shape
    K = emb_c.size(1)
    kl_vals = []
    for i in range(B):
        Za = emb_a[i]    # (n,d)
        Zb = emb_b[i]    # (n,d)
        Zc = emb_c[i]    # (K,n,d)

        # numerator
        sim_ab = torch.einsum('nd,nd->', Za, Zb) / n
        exp_ab = torch.exp(sim_ab / tau_aug)

        # denom approximation
        sims_c = torch.einsum('nd,knd->k', Za, Zc) / n   # (K,)
        exp_c  = torch.exp(sims_c / tau_aug)
        denom  = exp_c.sum() * (V / K)

        q_ba = exp_ab / (denom + eps)  # scalar

        # weight は detach() して定数に
        weight = p_ba[i].detach()

        # KL = |V| * weight * (log p_ba - log q_ba)
        kl = V * weight * (
            torch.log(p_ba[i] + eps) - torch.log(q_ba + eps)
        )
        kl_vals.append(kl)

    return torch.stack(kl_vals).mean()
