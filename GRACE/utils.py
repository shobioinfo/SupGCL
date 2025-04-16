# utils.py
import random
import torch
import torch.nn.functional as F

def set_seed(seed: int):
    """乱数シードを固定して再現性を担保"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def node_contrast_loss(z1, z2, tau=0.5):
    """
    GRACEで用いられるノードレベル対照損失を計算する関数。
    z1, z2: 同一グラフの2つの拡張ビューから得たノード埋め込み [N, d]
    """
    # L2正規化
    z1_norm = F.normalize(z1, p=2, dim=1)
    z2_norm = F.normalize(z2, p=2, dim=1)
    # 同一ビュー間の類似度
    refl_sim = torch.exp(torch.mm(z1_norm, z1_norm.t()) / tau)
    # 異なるビュー間の類似度
    between_sim = torch.exp(torch.mm(z1_norm, z2_norm.t()) / tau)
    # 正例は対角成分（同一ノードの2ビュー間）
    pos_sim = torch.diag(between_sim)
    # 分母：全類似度（対角成分除く）＋異なるビュー間の全和
    denom = (refl_sim.sum(dim=1) - torch.diag(refl_sim)) + between_sim.sum(dim=1)
    loss = -torch.log(pos_sim / denom)
    return loss.mean()

def symmetric_node_contrast_loss(z1, z2, tau=0.5):
    """z1→z2, z2→z1の両方向の損失の平均"""
    loss1 = node_contrast_loss(z1, z2, tau)
    loss2 = node_contrast_loss(z2, z1, tau)
    return 0.5 * (loss1 + loss2)
