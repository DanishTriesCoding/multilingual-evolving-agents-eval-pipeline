#!/bin/bash
# ==============================================================================
# setup_env.sh
# One-time environment setup for the multilingual eval pipeline.
# Run this from inside eval_pipeline/:   bash setup_env.sh
# ==============================================================================
set -e

echo "== 1. Creating virtual environment (venv) =="
python3 -m venv venv
source venv/bin/activate

echo "== 2. Upgrading pip =="
pip install --upgrade pip

echo "== 3. Installing PyTorch with CUDA 12.1 support (RTX 4090) =="
# If this fails or you have a different CUDA version, check:
# https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "== 4. Installing remaining requirements =="
pip install -r requirements.txt

echo ""
echo "== 5. Sanity checks =="

echo "--- GPU check ---"
python3 -c "
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
    print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"

echo "--- Docker check ---"
if docker info > /dev/null 2>&1; then
    echo "Docker is running."
else
    echo "WARNING: Docker daemon does not seem to be running."
    echo "Start Docker Desktop (or 'sudo systemctl start docker') before running SkillsBench evals."
fi

echo ""
echo "== Setup complete =="
echo "Activate the environment in future sessions with:"
echo "    source venv/bin/activate"
