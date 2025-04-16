# utils.py
import random
import torch

def set_seed(seed: int):
    """乱数シードを固定して再現性を保証する"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
