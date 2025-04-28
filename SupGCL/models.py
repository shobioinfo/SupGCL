import torch
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

class GraphEncoder(torch.nn.Module):
    def __init__(self, in_c, hid, out, heads=8):
        super().__init__()
        self.convs = torch.nn.ModuleList([
            TransformerConv(in_c, hid,   heads=heads, edge_dim=1, dropout=0.1),
            TransformerConv(hid*heads, hid, heads=heads, edge_dim=1, dropout=0.1),
            TransformerConv(hid*heads, hid, heads=heads, edge_dim=1, dropout=0.1),
            TransformerConv(hid*heads, hid, heads=heads, edge_dim=1, dropout=0.1),
            TransformerConv(hid*heads, out,  heads=1,      edge_dim=1, dropout=0.1)
        ])
    def forward(self, x, edge_index, edge_attr):
        for conv in self.convs[:-1]:
            x = F.relu(conv(x, edge_index, edge_attr))
        return self.convs[-1](x, edge_index, edge_attr)

class SupGCLModel(torch.nn.Module):
    def __init__(self, in_c, hid, out, heads=8, proj_h=64, proj_out=64):
        super().__init__()
        self.encoder = GraphEncoder(in_c, hid, out, heads)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(out, proj_h), torch.nn.ReLU(),
            torch.nn.Linear(proj_h, proj_out)
        )
    def forward(self, x, edge_index, edge_attr):
        h = self.encoder(x, edge_index, edge_attr)
        z = self.head(h)
        return F.normalize(z, p=2, dim=1)
