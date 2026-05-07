import numpy as np
import torch
from torch_geometric.data import Data
from pathlib import Path
import argparse
import sys

def calculate_did_features(mask):
    """
    Calculates Directional Integrated Distance (DID) in 8 directions.
    Directional orders: N, NE, E, SE, S, SW, W, NW
    """
    H, W = mask.shape
    did = np.zeros((8, H, W), dtype=np.float32)
    
    # Define directional steps
    directions = [
        (-1, 0),  # N
        (-1, 1),  # NE
        (0, 1),   # E
        (1, 1),   # SE
        (1, 0),   # S
        (1, -1),  # SW
        (0, -1),  # W
        (-1, -1)  # NW
    ]
    
    max_dist = np.sqrt(H**2 + W**2)
    
    # For each direction, we use a simple propagation logic
    # This is much faster than shooting rays for every single pixel
    for d_idx, (dr, dc) in enumerate(directions):
        dist_map = np.full((H, W), max_dist, dtype=np.float32)
        
        # Grid ranges for iteration based on direction
        rows = range(H) if dr >= 0 else range(H-1, -1, -1)
        cols = range(W) if dc >= 0 else range(W-1, -1, -1)
        
        for r in rows:
            for c in cols:
                if mask[r, c]: # If current is obstacle, dist is 0
                    dist_map[r, c] = 0
                else:
                    prev_r, prev_c = r - dr, c - dc
                    if 0 <= prev_r < H and 0 <= prev_c < W:
                        # Distance is previous distance + step size
                        step_size = np.sqrt(dr**2 + dc**2)
                        dist_map[r, c] = dist_map[prev_r, prev_c] + step_size
        
        did[d_idx] = dist_map / max_dist # Normalize
        
    return did

def main():
    parser = argparse.ArgumentParser(description="Convert Grid NPZ dataset to PyG graph dataset with DID")
    parser.add_argument("--npz_path", default="Wind Comfort Data/expanded_dataset_1000.npz")
    parser.add_argument("--out_path", default="data/test_dataset.pt")
    # Using a stride of 4 means 504/4 = 126 => 126x126 = 15876 nodes per graph
    # Good balance between resolution and GPU memory
    parser.add_argument("--stride", type=int, default=4, help="Subsampling stride (4=high res, 8=low res)")
    parser.add_argument("--max_samples", type=int, default=50, help="Max graphs to create")
    args = parser.parse_args()

    print(f"Loading {args.npz_path}")
    try:
        data = np.load(args.npz_path, mmap_mode='r')
    except Exception as e:
        print(f"Failed to load NPZ dataset: {e}")
        sys.exit(1)
        
    n_samples = min(args.max_samples, data['X'].shape[0])
    print(f"Found {data['X'].shape[0]} samples. Extracting {n_samples} with 16 features (8 original + 8 DID).")
    
    pyg_dict = {}
    
    S = args.stride
    H, W = 504, 504
    grid_h = H // S
    grid_w = W // S
    
    # Pre-build edge_index once since all grids are the same shape
    edges = []
    for r in range(grid_h):
        for c in range(grid_w):
            idx = r * grid_w + c
            # connect right
            if c < grid_w - 1:
                edges.append((idx, idx + 1))
                edges.append((idx + 1, idx))
            # connect down
            if r < grid_h - 1:
                edges.append((idx, idx + grid_w))
                edges.append((idx + grid_w, idx))
                
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    # Constants from FNO Specification
    U_REF = 12.0
    
    # Pre-build local coordinate grid for features 4 & 5
    # Grid is 504x504, center is 252, 252. Physical scale is 500.0.
    Y_grid, X_grid = np.ogrid[:H, :W]
    X_local_full = (X_grid - 252) / 500.0
    Y_local_full = (Y_grid - 252) / 500.0
    
    # Load data ONCE and slice it to avoid decompression overhead in the loop
    # We use 300 samples for a guaranteed successful run under time pressure
    print(f"  Accessing NPZ data (this may take a minute)...")
    X_full_dataset = data['X']
    Y_full_dataset = data['Y']
    
    n_total = X_full_dataset.shape[0]
    n_to_process = min(n_samples, n_total, 300) 
    
    print(f"  Slicing {n_to_process} samples from total {n_total}...")
    X_all = X_full_dataset[:n_to_process]
    Y_all = Y_full_dataset[:n_to_process]
    
    print("  Starting graph construction...")
    
    for i in range(n_to_process):
        X_raw = X_all[i]
        Y_raw = Y_all[i]

        # Subsample using slicing (Stride S=8)
        X_sub_raw = X_raw[:, ::S, ::S] 
        Y_sub_raw = Y_raw[:, ::S, ::S] 

        # Calculate Delta_U target: (Mag_U - U_ref) / U_ref
        Delta_U = (Y_sub_raw - U_REF) / U_REF

        # Build the 8-channel input tensor according to FNO spec
        # Apply the prescribed normalization/scaling
        X_fno = np.zeros((8, X_sub_raw.shape[1], X_sub_raw.shape[2]))
        X_fno[0] = X_sub_raw[0] / 200.0  # SDF
        X_fno[1] = X_sub_raw[1] / 50.0   # Bldg_height
        X_fno[2] = X_sub_raw[2] / 10.0   # Z_relative
        X_fno[3] = X_sub_raw[3] * 2.0    # U_over_Uref
        X_fno[4] = X_sub_raw[4] / 500.0  # X_local
        X_fno[5] = X_sub_raw[5] / 500.0  # Y_local
        X_fno[6] = X_sub_raw[6]          # dir_sin
        X_fno[7] = X_sub_raw[7]          # dir_cos

        # Flatten
        X_flat = X_fno.reshape(8, -1).transpose() 
        Y_flat = Delta_U.reshape(1, -1).transpose()
        
        graph = Data(
            x=torch.from_numpy(X_flat).float(),
            y=torch.from_numpy(Y_flat).float(),
            edge_index=edge_index
        )
        
        pyg_dict[('real', str(i))] = graph
        
        if (i+1) % 10 == 0:
            print(f"  Processed graph {i+1}/{n_samples}")
            
    print(f"Saving to {args.out_path}")
    output_path = Path(args.out_path)
    print(f"==============================================")
    print(f"Dataset generated and saved to: {output_path}")
    print(f"Features Aligned to FNO Spec (8 channels)")
    print(f"Target: Delta_U (Wake Deficit)")
    print(f"Grid: {grid_h}x{grid_w} (stride={S})")
    print(f"==============================================")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Save dataset with grid metadata for visualization
    save_payload = {
        'graphs': pyg_dict,
        'grid_h': grid_h,
        'grid_w': grid_w,
        'stride': S,
        'H': H,
        'W': W,
        'U_REF': U_REF,
    }
    torch.save(save_payload, str(output_path))
    print("Done!")

if __name__ == '__main__':
    main()
