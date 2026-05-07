#!/bin/bash
#SBATCH -J gnn_rans_flow
#SBATCH -A gts-pkastner3
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o logs/gnn_%j.out
#SBATCH -e logs/gnn_%j.err
#SBATCH --gres=gpu:H200:1

echo "Job started on $(date)"
echo "Running on node $(hostname)"
echo "CUDA devices: ${CUDA_VISIBLE_DEVICES:-not set}"

# Go to the directory where sbatch was submitted from
cd $SLURM_SUBMIT_DIR

# Ensure logs and output directories exist
mkdir -p logs
mkdir -p output_images

# ---- Environment Setup ----
# Use conda environment (gnn-flow) since this project uses PyTorch-Geometric
# which works better with conda than uv for compiled extensions

# Load conda
module load anaconda3 2>/dev/null || true

# Activate environment
if conda info --envs | grep -q "gnn-flow"; then
    conda activate gnn-flow
    echo "Activated existing gnn-flow environment"
else
    echo "Creating gnn-flow environment..."
    conda create -n gnn-flow python=3.10 -y
    conda activate gnn-flow
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip install torch-geometric
    pip install pytorch-lightning tensorboard matplotlib numpy
    echo "Environment created and packages installed"
fi

# Verify GPU access
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"

# ---- Generate Dataset (if needed) ----
if [ ! -f "./data/test_dataset.pt" ]; then
    echo "Generating synthetic dataset..."
    python3 convert_npz_to_pyg.py --stride 4 --max_samples 300 --out_path ./data/test_dataset.pt
else
    echo "Dataset already exists, skipping generation"
fi

# ---- Train ----
echo ""
echo "Starting GNN-RANS-Flow training..."
python3 train_model.py

# ---- Visualize ----
echo ""
echo "Generating output images..."
python3 visualize_results.py

echo ""
echo "Output images saved to ./output_images/"
echo "Job finished on $(date)"
