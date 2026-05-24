import pickle
import random
from torch_geometric.data import DataLoader

def load_tcga_graphs(path: str):
    with open(path, 'rb') as f:
        graphs = pickle.load(f)
    print(f"[Data] loaded {len(graphs)} graphs from {path}")
    return graphs

def split_graphs(graphs, train_ratio=0.8, seed=42):
    random.Random(seed).shuffle(graphs)
    num_train = int(len(graphs) * train_ratio)
    return graphs[:num_train], graphs[num_train:]

def get_loaders(train_graphs, test_graphs, batch_size):
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
