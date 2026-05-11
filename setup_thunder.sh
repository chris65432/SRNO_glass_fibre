#!/bin/bash
# Generic Thunder Compute setup script for SRNO.
# Goes from a fresh Thunder pod to a state where training can be launched
# manually via the example tmux commands printed at the end.
# AWS credentials are entered interactively in step 5; nothing is hardcoded.

set -e

# ---- Step 1: Banner ----
echo "============================================================"
echo "Thunder Compute setup for SRNO"
echo "Date: $(date)"
echo "------------------------------------------------------------"
echo "Will: install tmux + AWS CLI v2, run aws configure"
echo "      (interactive), clone/update repo, install Python deps,"
echo "      set up /workspace symlinks, download dataset tarball,"
echo "      verify size, extract with permissions workaround,"
echo "      verify slice counts, then print example launch cmds."
echo "============================================================"

# ---- Step 2: (skipped) credentials are entered interactively in step 5 ----

# ---- Step 3: Install tmux + unzip ----
echo
echo "[3] Installing tmux + unzip..."
sudo apt-get update
sudo apt-get install -y tmux unzip

# ---- Step 4: Install AWS CLI v2 if not already present ----
echo
echo "[4] Checking AWS CLI..."
if aws --version 2>&1 | grep -q "aws-cli/2"; then
    echo "AWS CLI v2 already installed: $(aws --version)"
else
    echo "Installing AWS CLI v2..."
    cd /tmp
    curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
    unzip -q -o awscliv2.zip
    sudo ./aws/install --update
    hash -r
    echo "AWS CLI installed: $(aws --version)"
fi

# ---- Step 5: aws configure (interactive) ----
echo
echo "============================================================"
echo "[5] AWS CLI interactive configuration"
echo "------------------------------------------------------------"
echo "You will now be prompted for FOUR values, paste each and"
echo "press Enter:"
echo "    1. AWS Access Key ID"
echo "    2. AWS Secret Access Key"
echo "    3. Default region name (e.g. us-west-2)"
echo "    4. Default output format (e.g. json)"
echo "============================================================"
aws configure

# ---- Step 6: Clone or update SRNO repo ----
echo
echo "[6] Cloning/updating SRNO repo..."
cd ~
if [ -d "$HOME/SRNO/.git" ]; then
    echo "SRNO repo already exists; pulling latest..."
    cd ~/SRNO
    git pull
else
    git clone https://github.com/chris65432/SRNO.git
fi

# ---- Step 7: Install Python deps ----
echo
echo "[7] Installing Python deps..."
cd ~/SRNO
grep -v -E "^torch(vision)?==" requirements.txt > /tmp/reqs_filtered.txt
pip install -r /tmp/reqs_filtered.txt
pip install opencv-python-headless

# ---- Step 8: Symlinks for /workspace ----
echo
echo "[8] Creating /workspace symlinks..."
sudo mkdir -p /workspace
sudo ln -sfn /home/ubuntu/SRNO_data /workspace/SRNO_data
sudo ln -sfn /home/ubuntu/SRNO /workspace/SRNO

# ---- Step 9: Download tarball + size check ----
echo
echo "[9] Downloading dataset tarball from S3..."
aws s3 cp s3://californiabucket938576/raw_data_excluding_2.5_cropped.tar.gz /tmp/data.tar.gz
TARBALL_SIZE=$(stat -c%s /tmp/data.tar.gz)
MIN_SIZE=$((1024 * 1024 * 1024))
if [ "$TARBALL_SIZE" -lt "$MIN_SIZE" ]; then
    echo "ERROR: tarball is only ${TARBALL_SIZE} bytes (< 1 GB)."
    echo "       Aborting to prevent the empty-tar failure mode."
    exit 1
fi
echo "Tarball size OK: ${TARBALL_SIZE} bytes"

# ---- Step 10: Extract with permissions workaround ----
echo
echo "[10] Extracting dataset..."
mkdir -p ~/SRNO_data
chmod -R u+rwX ~/SRNO_data/ 2>/dev/null || true
rm -rf ~/SRNO_data/raw_data_excluding_2.5_cropped/
cd ~/SRNO_data
mkdir -p raw_data_excluding_2.5_cropped/GlassFibre_20um_tomo-A_recon
mkdir -p raw_data_excluding_2.5_cropped/GlassFibre_10um_tomo-A_recon
mkdir -p raw_data_excluding_2.5_cropped/GlassFibre_5um_tomo-A_recon
chmod -R 755 raw_data_excluding_2.5_cropped
tar xzf /tmp/data.tar.gz \
    --no-same-owner --no-same-permissions \
    --no-overwrite-dir --delay-directory-restore \
    raw_data_excluding_2.5_cropped/GlassFibre_20um_tomo-A_recon/ \
    raw_data_excluding_2.5_cropped/GlassFibre_10um_tomo-A_recon/ \
    raw_data_excluding_2.5_cropped/GlassFibre_5um_tomo-A_recon/
chmod -R u+rwX ~/SRNO_data/

# ---- Step 11: Verify slice counts ----
echo
echo "[11] Verifying slice counts..."
COUNT_20=$(ls ~/SRNO_data/raw_data_excluding_2.5_cropped/GlassFibre_20um_tomo-A_recon/ | wc -l)
COUNT_10=$(ls ~/SRNO_data/raw_data_excluding_2.5_cropped/GlassFibre_10um_tomo-A_recon/ | wc -l)
COUNT_5=$(ls ~/SRNO_data/raw_data_excluding_2.5_cropped/GlassFibre_5um_tomo-A_recon/ | wc -l)

if [ "$COUNT_20" -ne 254 ]; then
    echo "ERROR: 20um slice count is ${COUNT_20}, expected 254."
    exit 1
fi
if [ "$COUNT_10" -ne 506 ]; then
    echo "ERROR: 10um slice count is ${COUNT_10}, expected 506."
    exit 1
fi
if [ "$COUNT_5" -ne 1012 ]; then
    echo "ERROR: 5um slice count is ${COUNT_5}, expected 1012."
    exit 1
fi
echo "Slice counts verified: 20um=${COUNT_20}, 10um=${COUNT_10}, 5um=${COUNT_5}"

# ---- Step 12: READY banner with example launch commands ----
echo
echo "============================================================"
echo "READY  --  setup complete."
echo "============================================================"
echo
echo "To launch training, run e.g.:"
echo
echo "    cd ~/SRNO"
echo "    mkdir -p save/<TASK_NAME>"
echo "    TMUX= tmux new-session -d -s sr_training 'cd ~/SRNO && echo n | python train.py --config configs/<TASK_NAME>.yaml --name <TASK_NAME> --gpu 0 2>&1 | tee save/<TASK_NAME>_stdout.log'"
echo
echo "    TMUX= tmux new-session -d -s s3_backup 'while true; do aws s3 sync ~/SRNO/save/<TASK_NAME>/ s3://californiabucket938576/checkpoints/<TASK_NAME>/ --exclude \"*tensorboard*\"; sleep 60; done'"
echo
echo "Replace <TASK_NAME> with the config base name, e.g."
echo "    train20_10_480um_synthetic_trilinear"
echo
