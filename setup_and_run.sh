#!/bin/bash
# ============================================================================
# GNN-RANS-Flow: Setup and Run Script
# ============================================================================
# This script does everything end-to-end:
#   1. Installs Python dependencies (if needed)
#   2. Generates a small synthetic dataset
#   3. Trains the GNN model
#   4. Runs visualization to produce output images
#
# Usage (interactive):
#   bash setup_and_run.sh
#
# Usage (SLURM on GT ICE PACE):
#   sbatch setup_and_run.sh
#
# ============================================================================

#SBATCH --job-name=gnn-rans-flow
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:H200:1

set -e  # Exit on error

# Load PACE Python Stack
module load anaconda3 2>/dev/null || true

echo "=============================================="
echo "GNN-RANS-Flow Pipeline"
echo "=============================================="
echo "Start time: $(date)"
echo ""

# --- Step 0: Navigate to project directory ---
if [ -n "$SLURM_SUBMIT_DIR" ]; then
    cd "$SLURM_SUBMIT_DIR"
else
    cd "$(dirname "$0")"
fi
echo "Working directory: $(pwd)"

# --- Step 1: Check/Install dependencies ---
echo ""
echo "[Step 1/4] Setting up Python environment..."

VENV_DIR="./venv_gpu"
if [ ! -d "$VENV_DIR" ]; then
    echo "  Creating Virtual Environment: $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi

echo "  Activating Virtual Environment..."
source "$VENV_DIR/bin/activate"

# Check if GPU Torch is already installed in this venv
if ! python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "  GPU PyTorch not found. Installing CUDA-enabled dependencies..."
    python3 -m pip install --upgrade pip
    # Explicitly use CUDA 12.1 index for PACE H200/A100 compatibility
    python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    python3 -m pip install torch-geometric pytorch-lightning matplotlib numpy tensorboard
    echo "  Dependencies installed."
else
    echo "  GPU PyTorch confirmed in Virtual Environment."
fi

# Verify all imports work
python3 -c "
import torch
import torch_geometric
import pytorch_lightning
import matplotlib
print(f'  PyTorch: {torch.__version__}')
print(f'  PyG: {torch_geometric.__version__}')
print(f'  Lightning: {pytorch_lightning.__version__}')
print(f'  Matplotlib: {matplotlib.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
"

echo "[Step 2/4] Generating sub-sampled dataset..."
# Force delete old results, logs, and datasets for a clean sweep
rm -rf ./output_images/
rm -rf ./logs/
rm -rf ./checkpoints/
rm -f ./data/test_dataset.pt
rm -f ./data/*_normalization_stats.csv
python3 convert_npz_to_pyg.py --stride 4 --max_samples 300 --out_path ./data/test_dataset.pt

# --- Step 3: Train the model ---
echo ""
echo "[Step 3/4] Training the GNN model..."
echo "  (Deleting old checkpoints to prevent feature-size mismatch)"
rm -rf checkpoints/
rm -rf logs/
echo "  (This may take a few minutes on CPU, much faster on GPU)"
echo ""

python3 train_model.py

# --- Step 4: Visualization (also called by train_model.py, but run standalone too) ---
echo ""
echo "[Step 4/4] Generating visualizations..."

python3 visualize_results.py

# --- Done ---
echo ""
echo "=============================================="
echo "Pipeline complete!"
echo "=============================================="
echo ""
echo "Output files:"
echo "  Model:       ./gnn_L10_ABT3000.pt"
echo "  Checkpoints: ./checkpoints/"
echo "  Images:      ./output_images/"
ls -la ./output_images/ 2>/dev/null || echo "  (no images directory found)"
echo ""
echo "End time: $(date)"
