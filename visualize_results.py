"""
Visualization Script for GNN-RANS-Flow

Generates output images after training:
1. Training & validation loss curves (from CSV logger)
2. Scatter plot: predicted vs ground truth velocity magnitude
3. Velocity distribution comparison
4. 4-Panel Template Inference Plot (matching FNO format):
   Domain Setup | Ground Truth (U) | Prediction (U) | Diff (Pred - GT) (U)

Usage: python visualize_results.py
"""

import os
import csv
import glob
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# User-defined libraries
from lib import gnn_architecture_uwss
from lib import data_utils


# ============================================================================
# Constants
# ============================================================================
U_REF = 12.0


# ============================================================================
# 1. Loss Curves
# ============================================================================
def plot_loss_curves(output_dir):
    """Plot training and validation loss curves from CSV logger output."""
    csv_dir = Path('./logs/csv_logs/')

    versions = sorted(glob.glob(str(csv_dir / 'version_*')))
    if not versions:
        print("Warning: No CSV log files found. Skipping loss curves.")
        return

    latest = versions[-1]
    metrics_file = os.path.join(latest, 'metrics.csv')

    if not os.path.exists(metrics_file):
        print(f"Warning: {metrics_file} not found. Skipping loss curves.")
        return

    train_losses = []
    val_losses = []
    train_steps = []
    val_steps = []

    with open(metrics_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = int(row.get('step', 0))
            if row.get('train_loss_step') and row['train_loss_step'] != '':
                train_losses.append(float(row['train_loss_step']))
                train_steps.append(step)
            if row.get('val_loss') and row['val_loss'] != '':
                val_losses.append(float(row['val_loss']))
                val_steps.append(step)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    if train_losses:
        ax.plot(train_steps, train_losses, 'b-', alpha=0.7, label='Train Loss', linewidth=1.5)
    if val_losses:
        ax.plot(val_steps, val_losses, 'r-o', alpha=0.8, label='Val Loss', markersize=4, linewidth=1.5)

    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title('Training & Validation Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'loss_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================================
# 2. Scatter Plot (Predicted vs Ground Truth)
# ============================================================================
def plot_scatter(pred_vmag, truth_vmag, output_dir, filename):
    """Create a scatter plot of predicted vs ground truth velocity magnitude."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    label = "Velocity Magnitude (|V|)"

    pred_col = pred_vmag.copy()
    truth_col = truth_vmag.copy()

    # Sample points if too many
    n = len(pred_col)
    if n > 5000:
        idx = np.random.choice(n, 5000, replace=False)
        pred_col = pred_col[idx]
        truth_col = truth_col[idx]

    ax.scatter(truth_col, pred_col, alpha=0.3, s=10, c='steelblue', edgecolors='none')

    # Perfect prediction line
    all_vals = np.concatenate([truth_col, pred_col])
    vmin, vmax = all_vals.min(), all_vals.max()
    margin = (vmax - vmin) * 0.05
    ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin],
            'r--', linewidth=2, label='Perfect prediction')

    # R² score
    ss_res = np.sum((truth_col - pred_col) ** 2)
    ss_tot = np.sum((truth_col - np.mean(truth_col)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)

    ax.set_xlabel(f'Ground Truth {label}', fontsize=12)
    ax.set_ylabel(f'Predicted {label}', fontsize=12)
    ax.set_title(f'Predicted vs Ground Truth: {label}\nR² = {r2:.4f}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================================
# 3. Velocity Distribution
# ============================================================================
def plot_velocity_distribution(pred_vmag, truth_vmag, output_dir):
    """Plot distribution (histogram) of predicted vs truth velocity magnitude."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    bins = np.linspace(0, 1.2 * truth_vmag.max(), 100)
    ax.hist(truth_vmag, bins=bins, alpha=0.5, label='Ground Truth', color='blue', density=True)
    ax.hist(pred_vmag, bins=bins, alpha=0.5, label='Predicted', color='red', density=True)

    ax.set_xlabel('Velocity Magnitude |V| (m/s)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Velocity Distribution Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Annotate negative percentages (before clipping)
    neg_pct = (pred_vmag < 0).sum() / len(pred_vmag) * 100
    plt.annotate(f'Predictions < 0 before clipping: {neg_pct:.2f}%',
                 xy=(0.05, 0.95), xycoords='axes fraction',
                 bbox=dict(boxstyle="round", fc="w", alpha=0.8))

    save_path = os.path.join(output_dir, 'velocity_dist.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================================
# 4. Template Inference Plot (4-Panel, matching FNO format)
# ============================================================================
def plot_domain_panel(ax, x_input_2d, grid_h, grid_w):
    """
    Panel 1: Domain Setup with buildings, wind direction, inlet/outlet arcs.
    x_input_2d: shape (8, grid_h, grid_w) — the 8 input feature channels.
    """
    H, W = grid_h, grid_w
    cx, cy = W // 2, H // 2
    R = min(H, W) // 2 - 2

    # Wind direction from dir_sin (ch6) and dir_cos (ch7)
    sin_val = float(x_input_2d[6].mean())
    cos_val = float(x_input_2d[7].mean())
    mag = np.sqrt(sin_val**2 + cos_val**2)
    if mag < 1e-6:
        sin_val, cos_val = 1.0, 0.0
    wind_dir_deg = np.degrees(np.arctan2(cos_val, sin_val))
    inlet_center_deg = (wind_dir_deg + 180) % 360

    ax.set_facecolor("white")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")

    # Polar grid circles
    for i in range(1, 8):
        ax.add_patch(plt.Circle((cx, cy), R * i / 7, fill=False,
                     edgecolor="#d0d0d0", linewidth=0.4, zorder=1))
    # Radial lines
    for angle_deg in range(0, 360, 30):
        rad = np.radians(angle_deg)
        ax.plot([cx, cx + R * np.cos(rad)], [cy, cy + R * np.sin(rad)],
                color="#d0d0d0", linewidth=0.4, zorder=1)

    # Building mask from Bldg_height (channel 1)
    bldg_mask = x_input_2d[1] > 0
    if np.any(bldg_mask):
        bldg_rgba = np.zeros((H, W, 4), dtype=np.float32)
        bldg_rgba[bldg_mask] = [0.0, 0.0, 0.0, 1.0]
        ax.imshow(bldg_rgba, origin="lower", extent=[0, W, 0, H], zorder=2)
        ys, xs = np.where(bldg_mask)
        gan_r = np.clip(np.sqrt(((xs - cx)**2 + (ys - cy)**2).max()) * 1.15, R * 0.35, R * 0.85)
    else:
        gan_r = R * 0.6

    # GAN area circle
    ax.add_patch(plt.Circle((cx, cy), gan_r, fill=False,
                 edgecolor="goldenrod", linestyle="--", linewidth=1.5, zorder=3))

    # Inlet arc (blue)
    ax.add_patch(mpatches.Arc((cx, cy), R * 2, R * 2, angle=0,
                 theta1=inlet_center_deg - 90, theta2=inlet_center_deg + 90,
                 edgecolor="royalblue", linewidth=2.5, fill=False, zorder=4))
    # Outlet arc (red)
    ax.add_patch(mpatches.Arc((cx, cy), R * 2, R * 2, angle=0,
                 theta1=wind_dir_deg - 90, theta2=wind_dir_deg + 90,
                 edgecolor="red", linewidth=2.5, fill=False, zorder=4))

    # Wind direction arrows
    mid_angle = np.radians(inlet_center_deg)
    dx_arrow, dy_arrow = -28 * np.cos(mid_angle) * (R / 250), -28 * np.sin(mid_angle) * (R / 250)
    n_arrows = min(9, max(3, R // 15))
    for i in range(n_arrows):
        frac = (i + 0.5) / n_arrows
        angle = np.radians(inlet_center_deg - 90 + frac * 180)
        xs_a = cx + R * np.cos(angle)
        ys_a = cy + R * np.sin(angle)
        ax.annotate("", xy=(xs_a + dx_arrow, ys_a + dy_arrow), xytext=(xs_a, ys_a),
                    arrowprops=dict(arrowstyle="->", color="royalblue", lw=1.3), zorder=5)

    # Labels
    ax.text(cx + (R + 10) * np.cos(np.radians(inlet_center_deg + 45)),
            cy + (R + 10) * np.sin(np.radians(inlet_center_deg + 45)),
            "inlet", color="royalblue", fontweight="bold", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="none", alpha=0.8))
    ax.text(cx + (R + 10) * np.cos(np.radians(wind_dir_deg + 45)),
            cy + (R + 10) * np.sin(np.radians(wind_dir_deg + 45)),
            "outlet", color="red", fontweight="bold", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="none", alpha=0.8))

    if np.any(bldg_mask):
        ax.text(cx, cy - gan_r * 0.7, "GAN Area", color="goldenrod", fontsize=7,
                ha='center', fontstyle='italic')

    ax.set_title("Domain Setup", pad=20, fontsize=13, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="whitesmoke",
                           edgecolor="gray", alpha=0.9))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_template_inference(pred_2d, truth_2d, x_input_2d, grid_h, grid_w, output_dir):
    """
    Generate 4-panel template inference plot matching FNO format.
    
    Args:
        pred_2d: (grid_h, grid_w) predicted velocity magnitude in physical units
        truth_2d: (grid_h, grid_w) ground truth velocity magnitude in physical units
        x_input_2d: (8, grid_h, grid_w) input features
        grid_h, grid_w: grid dimensions
    """
    H, W = grid_h, grid_w
    cy_m, cx_m = H // 2, W // 2
    Yc_m, Xc_m = np.ogrid[:H, :W]
    outside = np.sqrt((Xc_m - cx_m)**2 + (Yc_m - cy_m)**2) >= (min(H, W) // 2 - 2)

    # Mask outside circular domain
    truth_vis = np.ma.masked_where(outside, truth_2d)
    pred_vis = np.ma.masked_where(outside, np.maximum(pred_2d, 0))
    diff_vis = np.ma.masked_where(outside, pred_2d - truth_2d)

    # Building mask for overlay
    bldg_area = x_input_2d[1] > 0

    fig = plt.figure(figsize=(24, 8))

    # Panel 1: Domain Setup
    ax0 = plt.subplot(1, 4, 1)
    plot_domain_panel(ax0, x_input_2d, grid_h, grid_w)

    # Panel 2: Ground Truth (U)
    ax1 = plt.subplot(1, 4, 2)
    ax1.set_title("Ground Truth (U)", pad=20, fontsize=13, fontweight="bold",
                  bbox=dict(boxstyle="round", facecolor="whitesmoke", edgecolor="gray", alpha=0.9))
    im1 = ax1.imshow(truth_vis, cmap="viridis", vmin=0.0, vmax=2.0, origin="lower")
    if np.any(bldg_area):
        bldg_rgba = np.zeros((H, W, 4), dtype=np.float32)
        bldg_rgba[bldg_area] = [1.0, 1.0, 1.0, 1.0]
        ax1.imshow(bldg_rgba, origin="lower", extent=[0, W, 0, H], zorder=10)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(False)

    # Panel 3: Prediction (U)
    ax2 = plt.subplot(1, 4, 3)
    ax2.set_title("Prediction (U)", pad=20, fontsize=13, fontweight="bold",
                  bbox=dict(boxstyle="round", facecolor="whitesmoke", edgecolor="gray", alpha=0.9))
    ax2.imshow(pred_vis, cmap="viridis", vmin=0.0, vmax=2.0, origin="lower")
    if np.any(bldg_area):
        bldg_rgba = np.zeros((H, W, 4), dtype=np.float32)
        bldg_rgba[bldg_area] = [1.0, 1.0, 1.0, 1.0]
        ax2.imshow(bldg_rgba, origin="lower", extent=[0, W, 0, H], zorder=10)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)

    # Panel 4: Diff (Pred - GT)
    ax3 = plt.subplot(1, 4, 4)
    ax3.set_title("Diff (Pred - GT) (U)", pad=20, fontsize=13, fontweight="bold",
                  bbox=dict(boxstyle="round", facecolor="whitesmoke", edgecolor="gray", alpha=0.9))
    im3 = ax3.imshow(diff_vis, cmap="RdBu", vmin=-2.0, vmax=2.0, origin="lower")
    ax3.set_xticks([])
    ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_visible(False)

    # ---- Compute Metrics ----
    dm = ~outside
    diff_m = (pred_2d - truth_2d)[dm]
    abs_m = np.abs(diff_m)
    mae = np.mean(abs_m)
    rmse = np.sqrt(np.mean(diff_m**2))

    valid_mape = np.abs(truth_2d[dm]) > 0.1
    if np.any(valid_mape):
        mape = np.mean(abs_m[valid_mape] / np.abs(truth_2d[dm][valid_mape])) * 100.0
    else:
        mape = 0.0

    gt_m = truth_2d[dm]
    ss_res = np.sum(diff_m**2)
    ss_tot = np.sum((gt_m - np.mean(gt_m))**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    # SSIM (optional)
    try:
        from skimage.metrics import structural_similarity
        dr = max(truth_2d.max(), pred_2d.max()) - min(truth_2d.min(), pred_2d.min())
        ssim_val = structural_similarity(truth_2d, np.maximum(pred_2d, 0), data_range=dr)
        ssim_str = f"{ssim_val:.3f}"
    except Exception:
        ssim_str = "N/A"

    # Gradient correlation
    def _grad_corr(pred, true, mask):
        pdx = np.diff(pred, axis=1, prepend=pred[:, :1])
        pdy = np.diff(pred, axis=0, prepend=pred[:1, :])
        tdx = np.diff(true, axis=1, prepend=true[:, :1])
        tdy = np.diff(true, axis=0, prepend=true[:1, :])
        pg = np.concatenate([pdx.flatten(), pdy.flatten()])
        tg = np.concatenate([tdx.flatten(), tdy.flatten()])
        mm = np.concatenate([mask.flatten(), mask.flatten()])
        pg, tg = pg[mm], tg[mm]
        if np.std(pg) < 1e-8 or np.std(tg) < 1e-8:
            return 0.0
        return np.corrcoef(pg, tg)[0, 1]

    grad_corr = _grad_corr(np.maximum(pred_2d, 0), truth_2d, dm)

    line1 = f"MAE:{mae:.3f} | RMSE:{rmse:.3f} | MAPE:{mape:.1f}%"
    line2 = f"SSIM:{ssim_str} | GradCorr:{grad_corr:.3f} | R²:{r2:.3f}"

    # ---- Colorbars ----
    pos1 = ax1.get_position()
    pos2 = ax2.get_position()
    x_center_top = (pos1.x0 + pos2.x1) / 2.0

    cb_w = 0.16
    cb_h = 0.025
    cb_y = pos1.y0 - 0.16

    cax_shared = fig.add_axes([x_center_top - cb_w / 2, cb_y, cb_w, cb_h])
    fig.colorbar(im1, cax=cax_shared, orientation="horizontal")

    pos3 = ax3.get_position()
    x_center_diff = pos3.x0 + pos3.width / 2.0 + 0.065

    cax_diff = fig.add_axes([x_center_diff - cb_w / 2, cb_y, cb_w, cb_h])
    fig.colorbar(im3, cax=cax_diff, orientation="horizontal")

    # Metrics box
    metrics_y = cb_y - 0.12
    fig.text(x_center_diff, metrics_y, f"{line1}\n{line2}",
             ha="center", va="top", fontsize=9, family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray", alpha=0.9))

    plt.tight_layout(pad=1.5)
    save_path = os.path.join(output_dir, 'inference_template.png')
    plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"Saved: {save_path}")

    # Print metrics summary
    print(f"  Metrics: {line1}")
    print(f"  Metrics: {line2}")


# ============================================================================
# Prediction Runner
# ============================================================================
def run_predictions(gnn_model, gnn_dm):
    """Run model predictions on the test set and return predictions + ground truth."""
    gnn_model.eval()

    all_preds = []
    all_truth = []
    all_x = []

    test_loader = gnn_dm.test_dataloader()

    with torch.no_grad():
        for batch in test_loader:
            pred = gnn_model(batch.x, batch.edge_index)
            all_preds.append(pred.cpu())
            all_truth.append(batch.y.cpu())
            all_x.append(batch.x.cpu())

    preds = torch.cat(all_preds, dim=0).numpy()
    truth = torch.cat(all_truth, dim=0).numpy()
    features = torch.cat(all_x, dim=0).numpy()

    return preds, truth, features


def inverse_normalize_to_physical(preds_norm, truth_norm, features_norm, norm_stats):
    """
    Inverse Z-score normalization and convert from Delta_U back to physical velocity.
    
    Delta_U = (Mag_U - U_ref) / U_ref
    => Mag_U = (Delta_U * U_ref) + U_ref
    """
    mean_x, std_x, mean_y, std_y = norm_stats
    
    # Convert tensors if needed
    if hasattr(mean_y, 'numpy'):
        mean_y_np = mean_y.numpy()
        std_y_np = std_y.numpy()
    else:
        mean_y_np = np.array(mean_y)
        std_y_np = np.array(std_y)
    
    # Inverse Z-score on predictions and truth
    preds_delta = preds_norm * std_y_np + mean_y_np
    truth_delta = truth_norm * std_y_np + mean_y_np
    
    # Delta_U -> physical velocity
    pred_vmag = (preds_delta[:, 0] * U_REF) + U_REF
    truth_vmag = (truth_delta[:, 0] * U_REF) + U_REF
    
    # Physical constraint: velocity cannot be negative
    pred_vmag = np.maximum(pred_vmag, 0.0)
    
    return pred_vmag, truth_vmag


def inverse_normalize_features(features_norm, norm_stats):
    """Inverse Z-score normalize features."""
    mean_x, std_x, mean_y, std_y = norm_stats
    if hasattr(mean_x, 'numpy'):
        mean_x_np = mean_x.numpy()
        std_x_np = std_x.numpy()
    else:
        mean_x_np = np.array(mean_x)
        std_x_np = np.array(std_x)
    return features_norm * std_x_np + mean_x_np


# ============================================================================
# Main
# ============================================================================
def main():
    output_dir = './output_images'
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("GNN-RANS-Flow Visualization")
    print("=" * 60)

    # 1. Loss curves
    print("\n[1/5] Plotting loss curves...")
    plot_loss_curves(output_dir)

    # 2-5. Need model + data
    print("\n[2-5/5] Generating prediction plots...")

    # Load model
    model_path = './gnn_L10_ABT3000.pt'
    if not os.path.exists(model_path):
        ckpts = sorted(glob.glob('./checkpoints/*.ckpt'))
        if ckpts:
            print(f"  Loading from checkpoint: {ckpts[-1]}")
            gnn_model = gnn_architecture_uwss.LightningEdgeConvModel()
            checkpoint = torch.load(ckpts[-1], map_location='cpu', weights_only=False)
            gnn_model.load_state_dict(checkpoint['state_dict'])
        else:
            print("  Warning: No trained model found. Skipping prediction plots.")
            return
    else:
        gnn_model = gnn_architecture_uwss.LightningEdgeConvModel()
        state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
        gnn_model.load_state_dict(state_dict)

    # Load dataset (with metadata)
    dataset_path = Path('./data/test_dataset.pt')
    if not dataset_path.exists():
        print(f"  Warning: {dataset_path} not found. Skipping prediction plots.")
        return

    raw_data = torch.load(str(dataset_path), map_location='cpu', weights_only=False)
    if isinstance(raw_data, dict) and 'graphs' in raw_data:
        pyg_graph_dict = raw_data['graphs']
        grid_h = raw_data.get('grid_h', 63)
        grid_w = raw_data.get('grid_w', 63)
    else:
        pyg_graph_dict = raw_data
        # Infer grid size from number of nodes in first graph
        first_graph = next(iter(pyg_graph_dict.values()))
        n_nodes = first_graph.x.shape[0]
        grid_h = grid_w = int(np.sqrt(n_nodes))

    gnn_dm = gnn_architecture_uwss.GNNDataModule(pyg_graph_dict=pyg_graph_dict)
    gnn_dm.setup(stage='test')

    # Get normalization stats
    norm_stats = getattr(gnn_dm, 'norm_stats', None)

    # Run predictions (in normalized space)
    preds_norm, truth_norm, features_norm = run_predictions(gnn_model, gnn_dm)

    # Convert to physical units
    if norm_stats is not None:
        pred_vmag, truth_vmag = inverse_normalize_to_physical(preds_norm, truth_norm, features_norm, norm_stats)
        features_phys = inverse_normalize_features(features_norm, norm_stats)
    else:
        # No normalization was applied (legacy)
        pred_vmag = (preds_norm[:, 0] * U_REF) + U_REF
        truth_vmag = (truth_norm[:, 0] * U_REF) + U_REF
        pred_vmag = np.maximum(pred_vmag, 0.0)
        features_phys = features_norm

    # 2. Scatter plot
    print("\n[2/5] Generating scatter plot...")
    plot_scatter(pred_vmag, truth_vmag, output_dir, 'scatter_mag_U.png')

    # 3. Velocity distribution
    print("\n[3/5] Generating velocity distribution plot...")
    plot_velocity_distribution(pred_vmag, truth_vmag, output_dir)

    # 4. Legacy flow field (simple side-by-side scatter)
    print("\n[4/5] Generating flow field comparison...")
    plot_flow_field_simple(pred_vmag, truth_vmag, features_phys, grid_h, grid_w, output_dir)

    # 5. Template inference plot (4-panel matching FNO format)
    print("\n[5/5] Generating 4-panel template inference plot...")
    plot_template_from_test(pred_vmag, truth_vmag, features_phys, grid_h, grid_w, output_dir)

    print(f"\n{'=' * 60}")
    print(f"All images saved to: {output_dir}/")
    print(f"{'=' * 60}")


def plot_flow_field_simple(pred_vmag, truth_vmag, features_phys, grid_h, grid_w, output_dir):
    """High-resolution imshow flow field comparison (replaces old scatter with s=15)."""
    nodes_per_graph = grid_h * grid_w
    n_graphs = len(pred_vmag) // nodes_per_graph

    # Use first test graph
    start = 0
    end = nodes_per_graph
    p = pred_vmag[start:end]
    t = truth_vmag[start:end]

    pred_2d = p.reshape(grid_h, grid_w)
    truth_2d = t.reshape(grid_h, grid_w)

    vmin = 0.0
    vmax = max(truth_2d.max(), pred_2d.max())

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    im1 = axes[0].imshow(truth_2d, cmap='jet', vmin=vmin, vmax=vmax, origin='lower', interpolation='bilinear')
    axes[0].set_title('Ground Truth: Velocity Magnitude', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='|V| (m/s)')

    im2 = axes[1].imshow(pred_2d, cmap='jet', vmin=vmin, vmax=vmax, origin='lower', interpolation='bilinear')
    axes[1].set_title('Predicted: Velocity Magnitude', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='|V| (m/s)')

    for ax in axes.flat:
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    # Metrics
    r2_mag = 1 - np.sum((t - p)**2) / (np.sum((t - np.mean(t))**2) + 1e-8)
    mae = np.mean(np.abs(t - p))
    max_err = np.max(np.abs(t - p))

    plt.suptitle('Flow Field Comparison: Predicted vs CFD Ground Truth (m/s)', fontsize=14, fontweight='bold', y=1.02)

    table_data = [
        ["Metric", "Value"],
        ["R² (Velocity Mag)", f"{r2_mag:.4f}"],
        ["MAE (m/s)", f"{mae:.4f}"],
        ["Max Error (m/s)", f"{max_err:.4f}"],
        ["Pred Max (m/s)", f"{p.max():.4f}"],
        ["Truth Max (m/s)", f"{t.max():.4f}"]
    ]

    table = plt.table(cellText=table_data, colWidths=[0.35, 0.35],
                      loc='bottom', bbox=[0.1, -0.45, 0.8, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    plt.subplots_adjust(bottom=0.3, wspace=0.3)

    save_path = os.path.join(output_dir, 'flow_field.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_template_from_test(pred_vmag, truth_vmag, features_phys, grid_h, grid_w, output_dir):
    """Reshape flat predictions to 2D grid and generate template inference plot."""
    nodes_per_graph = grid_h * grid_w

    # Use first test graph
    start = 0
    end = nodes_per_graph
    p = pred_vmag[start:end]
    t = truth_vmag[start:end]
    f = features_phys[start:end]

    pred_2d = p.reshape(grid_h, grid_w)
    truth_2d = t.reshape(grid_h, grid_w)
    # Reshape features: flat (N, 8) -> (8, grid_h, grid_w)
    x_input_2d = f.T.reshape(8, grid_h, grid_w)

    plot_template_inference(pred_2d, truth_2d, x_input_2d, grid_h, grid_w, output_dir)


if __name__ == '__main__':
    main()
