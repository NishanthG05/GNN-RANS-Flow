"""
Synthetic Dataset Generator for GNN-RANS-Flow

Generates a small synthetic PyG dataset that matches the exact format
expected by the training pipeline. Each graph simulates a 2D CFD mesh
with node features [x_coord, y_coord, node_tag] and labels [ux, uy, wss].

This is for development/debugging. Replace with real CFD data for actual results.

Usage: python generate_dataset.py
"""

import torch
import numpy as np
from torch_geometric.data import Data
from pathlib import Path
import argparse


def generate_triangular_mesh(num_nodes_x=15, num_nodes_y=12):
    """
    Generate a simple 2D triangular mesh over [0, 0.2] x [0, 0.005].
    Returns node positions, edge_index, and wall/fluid node tags.
    """
    # Domain matches the real data ranges from minmax_normalization_stats.csv
    x_coords = np.linspace(0.0, 0.199, num_nodes_x)
    y_coords = np.linspace(0.0, 0.005, num_nodes_y)

    # Create grid nodes
    nodes = []
    for j, y in enumerate(y_coords):
        for i, x in enumerate(x_coords):
            nodes.append([x, y])
    nodes = np.array(nodes, dtype=np.float32)
    num_nodes = len(nodes)

    # Create triangular connectivity
    edges_set = set()
    for j in range(num_nodes_y - 1):
        for i in range(num_nodes_x - 1):
            # Node indices for the quad
            n0 = j * num_nodes_x + i
            n1 = n0 + 1
            n2 = (j + 1) * num_nodes_x + i
            n3 = n2 + 1

            # Two triangles per quad
            for e in [(n0, n1), (n0, n2), (n1, n2), (n1, n3), (n2, n3)]:
                edges_set.add(e)
                edges_set.add((e[1], e[0]))  # Reverse for undirected

    edge_index = torch.tensor(list(edges_set), dtype=torch.long).t().contiguous()

    # Tag boundary nodes as wall (0), interior as fluid (1)
    node_tags = np.ones(num_nodes, dtype=np.float32)
    for j in range(num_nodes_y):
        for i in range(num_nodes_x):
            idx = j * num_nodes_x + i
            if j == 0 or j == num_nodes_y - 1 or i == 0 or i == num_nodes_x - 1:
                node_tags[idx] = 0.0  # Wall

    return nodes, edge_index, node_tags


def generate_flow_field(nodes, node_tags, ub=1.0):
    """
    Generate synthetic but physically-plausible flow field values.
    Simulates a simple channel flow with parabolic velocity profile.
    """
    num_nodes = len(nodes)
    x = nodes[:, 0]
    y = nodes[:, 1]
    y_max = y.max()

    # Parabolic velocity profile: ux = 4*Ub*y*(y_max-y)/y_max^2
    ux = 4.0 * ub * y * (y_max - y) / (y_max ** 2 + 1e-8)
    # Add some x-dependence and noise
    ux = ux * (1.0 + 0.1 * np.sin(2 * np.pi * x / x.max()))
    ux += np.random.normal(0, 0.05, num_nodes).astype(np.float32)

    # Small vertical velocity component
    uy = 0.1 * ub * np.sin(2 * np.pi * x / x.max()) * np.sin(np.pi * y / y_max)
    uy += np.random.normal(0, 0.02, num_nodes).astype(np.float32)

    # Wall shear stress: dux/dy at walls
    wss = np.zeros(num_nodes, dtype=np.float32)
    wss = 0.05 * (1.0 - 2 * y / y_max) * ub
    wss += np.random.normal(0, 0.01, num_nodes).astype(np.float32)

    # Scale to match real data ranges
    ux = ux * 3.0   # ux range: roughly [-1.5, 10]
    uy = uy * 1.5   # uy range: roughly [-1, 3]
    wss = wss * 0.3  # wss range: roughly [-0.5, 0.15]

    return ux.astype(np.float32), uy.astype(np.float32), wss.astype(np.float32)


def create_pyg_graph(num_nodes_x=15, num_nodes_y=12, ub=1.0):
    """Create a single PyG Data object."""
    nodes, edge_index, node_tags = generate_triangular_mesh(num_nodes_x, num_nodes_y)
    ux, uy, wss = generate_flow_field(nodes, node_tags, ub=ub)

    # Feature matrix: [x_coord, y_coord, node_tag] — 3 features matching INPUT_FEATURES=3
    x = torch.tensor(
        np.column_stack([nodes[:, 0], nodes[:, 1], node_tags]),
        dtype=torch.float32
    )

    # Label matrix: [ux, uy, wss] — 3 outputs matching OUTPUT_LABELS=3
    y = torch.tensor(
        np.column_stack([ux, uy, wss]),
        dtype=torch.float32
    )

    return Data(x=x, edge_index=edge_index, y=y)


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic PyG dataset')
    parser.add_argument('--num_graphs', type=int, default=50, help='Number of graphs to generate')
    parser.add_argument('--output', type=str, default='./data/test_dataset.pt', help='Output file path')
    args = parser.parse_args()

    np.random.seed(2112)
    torch.manual_seed(2112)

    obstacle_types = ['airfoil', 'bump', 'triangle']
    pyg_graph_dict = {}

    print(f"Generating {args.num_graphs} synthetic graphs...")

    for i in range(args.num_graphs):
        # Vary mesh size slightly for diversity
        nx = np.random.randint(12, 18)
        ny = np.random.randint(8, 14)
        ub = np.random.uniform(0.5, 5.0)
        obstacle = obstacle_types[i % 3]
        case_num = str(i)

        graph = create_pyg_graph(num_nodes_x=nx, num_nodes_y=ny, ub=ub)
        pyg_graph_dict[(obstacle, case_num)] = graph

        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{args.num_graphs} graphs")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(exist_ok=True)
    torch.save(pyg_graph_dict, str(output_path))

    # Print summary
    sample_key = list(pyg_graph_dict.keys())[0]
    sample = pyg_graph_dict[sample_key]
    print(f"\nDataset saved to {output_path}")
    print(f"  Total graphs: {len(pyg_graph_dict)}")
    print(f"  Sample graph key: {sample_key}")
    print(f"  Sample x shape: {sample.x.shape} (features: [x, y, node_tag])")
    print(f"  Sample y shape: {sample.y.shape} (labels: [ux, uy, wss])")
    print(f"  Sample edge_index shape: {sample.edge_index.shape}")


if __name__ == '__main__':
    main()
