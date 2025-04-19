import torch
from torch_geometric.data import Batch
from samplers import TeacherSampler, apply_virtual_knockdown
from losses import info_nce_loss, loss_aug
from utils import to_device

def train_epoch(model, loader, sampler, optimizer, args, device):
    model.train()
    total_info, total_aug, total = 0.0, 0.0, 0.0
    for batch in loader:
        graphs = batch.to_data_list()
        B = len(graphs)
        a, b, p, cand = sampler.sample(args.tau_aug)
        p_batch = p.unsqueeze(0).repeat(B,1).to(device)

        G_a = to_device(Batch.from_data_list([apply_virtual_knockdown(g, a) for g in graphs]), device)
        G_b = to_device(Batch.from_data_list([apply_virtual_knockdown(g, b) for g in graphs]), device)
        Za = model(G_a.x, G_a.edge_index, G_a.edge_attr).view(B, -1, args.proj_out)
        Zb = model(G_b.x, G_b.edge_index, G_b.edge_attr).view(B, -1, args.proj_out)
        # InfoNCE
        l_info = info_nce_loss(Za, Zb, args.tau_nce)
        # LossAug
        flat_c = [apply_virtual_knockdown(g, kd) for g in graphs for kd in cand]
        Bc = to_device(Batch.from_data_list(flat_c), device)
        Zc = model(Bc.x, Bc.edge_index, Bc.edge_attr).view(B, len(cand), -1, args.proj_out)
        l_aug = loss_aug(Za, Zc, p_batch, args.tau_aug)
        loss = l_info + l_aug
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total_info += l_info.item()
        total_aug += l_aug.item()
        total += loss.item()
    return total_info / len(loader), total_aug / len(loader), total / len(loader)

def test_epoch(model, loader, sampler, args, device):
    model.eval()
    total_info, total_aug, total = 0.0, 0.0, 0.0
    with torch.no_grad():
        for batch in loader:
            graphs = batch.to_data_list()
            B = len(graphs)
            a, b, p, cand = sampler.sample(args.tau_aug)
            p_batch = p.unsqueeze(0).repeat(B,1).to(device)
            G_a = to_device(Batch.from_data_list([apply_virtual_knockdown(g, a) for g in graphs]), device)
            G_b = to_device(Batch.from_data_list([apply_virtual_knockdown(g, b) for g in graphs]), device)
            Za = model(G_a.x, G_a.edge_index, G_a.edge_attr).view(B, -1, args.proj_out)
            Zb = model(G_b.x, G_b.edge_index, G_b.edge_attr).view(B, -1, args.proj_out)
            l_info = info_nce_loss(Za, Zb, args.tau_nce)
            flat_c = [apply_virtual_knockdown(g, kd) for g in graphs for kd in cand]
            Bc = to_device(Batch.from_data_list(flat_c), device)
            Zc = model(Bc.x, Bc.edge_index, Bc.edge_attr).view(B, len(cand), -1, args.proj_out)
            l_aug = loss_aug(Za, Zc, p_batch, args.tau_aug)
            loss = l_info + l_aug
            total_info += l_info.item()
            total_aug += l_aug.item()
            total += loss.item()
    return total_info / len(loader), total_aug / len(loader), total / len(loader)
