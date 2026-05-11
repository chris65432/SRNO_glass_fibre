#!/bin/bash
set -e

# Setup script for fresh vast.ai instance
# Assumes: vast.ai pod with PyTorch base image already including CUDA 12.8
# Run from /workspace/ after git cloning the SRNO repo

WORKSPACE=/workspace
SRNO_DIR=$WORKSPACE/SRNO
DATA_DIR=$WORKSPACE/SRNO_data

cd $WORKSPACE

# 1. Verify GPU is visible
echo "=== GPU check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

# 2. Install Python deps
echo ""
echo "=== Installing dependencies ==="
cd $SRNO_DIR
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -r requirements.txt

# 3. Verify install
echo ""
echo "=== Verifying PyTorch ==="
python -c "import torch; print('torch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'CUDA version:', torch.version.cuda)"

# 4. Sync data from S3
echo ""
echo "=== Syncing data from S3 ==="
echo "Make sure AWS credentials are configured (aws configure or env vars)"
mkdir -p $DATA_DIR
aws s3 cp s3://californiabucket938576/srno_data.tar.gz /tmp/srno_data.tar.gz
echo "Downloaded $(du -h /tmp/srno_data.tar.gz | cut -f1)"
tar xzf /tmp/srno_data.tar.gz -C $DATA_DIR
rm /tmp/srno_data.tar.gz
ls $DATA_DIR

# 5. Verify data layout
echo ""
echo "=== Data verification ==="
for res in 20um 10um 5um 2.5um; do
  count=$(ls $DATA_DIR/raw_data_excluding_2.5_cropped/GlassFibre_${res}_tomo-A_recon/*.tif* 2>/dev/null | wc -l)
  echo "$res: $count slices"
done

echo ""
echo "=== Setup complete. Ready to train. ==="
echo "Next: edit configs/<your config>.yaml if needed, then launch training:"
echo "  tmux new-session -d -s sr_training \"cd $SRNO_DIR && python train.py --config configs/<config>.yaml --name <run-name> --gpu 0 2>&1 | tee save/<run-name>_stdout.log\""
