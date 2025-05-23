
import pandas as pd
import pickle
from tqdm import tqdm
from torch_geometric.data import Data
import torch
import argparse


def load_data(node_feature_path: str, edge_feature_path: str):
    """Load node and edge feature matrices from CSV files."""
    node_feature_mat = pd.read_csv(node_feature_path)
    edge_feature_mat = pd.read_csv(edge_feature_path)
    return node_feature_mat, edge_feature_mat


def create_node_mapping(node_feature_mat: pd.DataFrame):
    """Map node names to integer indices."""
    return {gene: idx for idx, gene in enumerate(node_feature_mat['@name'])}


def create_graphs(node_feature_mat: pd.DataFrame, edge_feature_mat: pd.DataFrame, node_mapping: dict):
    """Create graph objects for each patient."""
    graphs = []
    sample_ids = node_feature_mat.columns[1:].tolist()

    edge_feature_mat.set_index('Unnamed: 0', inplace=True)

    for sample_id in tqdm(sample_ids, desc="Creating graphs"):
        edge_list = []
        edge_weights = []

        for edge in edge_feature_mat.columns:
            source, target = edge.split(':')
            source_idx = node_mapping[source]
            target_idx = node_mapping[target]
            weight = edge_feature_mat.at[sample_id, edge]
            edge_list.append((source_idx, target_idx))
            edge_weights.append(weight)

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_weights, dtype=torch.float)
        patient_node_features = torch.tensor(node_feature_mat[sample_id].values, dtype=torch.float).unsqueeze(1)

        graph_data = Data(x=patient_node_features, edge_index=edge_index, edge_attr=edge_attr)
        graphs.append(graph_data)

    return graphs, sample_ids


def save_pickle(obj, path: str):
    """Save a Python object as a pickle file."""
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate graph dataset from node and edge features.")
    parser.add_argument('--node_feature_path', type=str, required=True, help='Path to node feature CSV file.')
    parser.add_argument('--edge_feature_path', type=str, required=True, help='Path to edge feature CSV file.')
    parser.add_argument('--graph_output_path', type=str, required=True, help='Path to save graph dataset pickle file.')
    parser.add_argument('--metadata_output_path', type=str, required=True, help='Path to save metadata pickle file.')
    return parser.parse_args()


def main():
    args = parse_args()

    # Load data
    node_feature_mat, edge_feature_mat = load_data(args.node_feature_path, args.edge_feature_path)

    # Create node mapping
    node_mapping = create_node_mapping(node_feature_mat)

    # Create graph data
    graphs, sample_ids = create_graphs(node_feature_mat, edge_feature_mat, node_mapping)

    # Save graphs and metadata
    save_pickle(graphs, args.graph_output_path)
    save_pickle(sample_ids, args.metadata_output_path)


if __name__ == "__main__":
    main()