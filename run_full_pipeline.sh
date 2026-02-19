#!/bin/bash
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=06:00:00
#SBATCH --mem=30G
#SBATCH --job-name=lpb_transport_pipeline
#SBATCH --output=./job_logs/output_pipeline_%j.out
#SBATCH --error=./job_logs/error_pipeline_%j.err

# =============================================================================
# LATENT POLICY BARRIER - TRANSPORT TASK PIPELINE - END-TO-END JOB
# =============================================================================

# Assume we are running from the repository root (lpb/)
PROJECT_ROOT=$(pwd)

# Exit immediately if a command exits with a non-zero status
# and ensure pipelined commands propagate failure
set -e
set -o pipefail

LOG_DIR="${PROJECT_ROOT}/job_logs"
mkdir -p "$LOG_DIR"

RUN_TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RUN_LOG="${LOG_DIR}/pipeline_${RUN_TIMESTAMP}.log"

log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$RUN_LOG"
}

log_message "========================================="
log_message "STARTING FULL PIPELINE: lpb_transport_pipeline"
log_message "========================================="
log_message "Project Root: $PROJECT_ROOT"
log_message "Log File: $RUN_LOG"
log_message "Slurm Job ID: ${SLURM_JOB_ID:-Local}"

# =============================================================================
# 1. ENVIRONMENT SETUP
# =============================================================================
log_message ""
log_message "--- 1. Setting up Environment ---"

# Load Modules (Adjust as per cluster config)
# Attempt to load common cuda modules, ignore if fail (might already be loaded or different names)
module load cuda/11.6.0 2>/dev/null || module load cuda/12.1.0 2>/dev/null || echo "Module load cuda failed or not needed."
module load anaconda 2>/dev/null || echo "Module load anaconda failed or not needed."

# Activate Venv
# Check and Setup Virtual Environment
if [ -d ".venv" ]; then
    # logical check: try running python --version. If it fails, the binary is likely from a different OS.
    if ! .venv/bin/python --version > /dev/null 2>&1; then
        log_message "⚠️  Detected broken .venv (likely from another OS). Deleting..."
        rm -rf .venv
    fi
fi

if [ ! -d ".venv" ]; then
    log_message "Creating new virtual environment using python3.9..."
    # Explicitly use python3.9. If not found, fall back to python3 or python
    PYTHON_CMD=$(which python3.9 || which python3 || which python)
    $PYTHON_CMD -m venv .venv
fi

# Activate
source .venv/bin/activate
log_message "Activated virtual environment: .venv"

# Upgrade pip and install dependencies
log_message "Checking and installing dependencies..."
python -m pip install --upgrade pip

# Install dependencies from requirements.txt
if [ -f "requirements.txt" ]; then
    log_message "Installing requirements from requirements.txt..."
    # Install with valid constraints if needed, but here we just try straight install
    pip install -r requirements.txt | tee -a "$RUN_LOG"
else
    log_message "⚠️ No requirements.txt found. Trying manual install of critical packages."
    pip install torch==1.12.1 torchvision==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
    pip install hydra-core==1.2.0 dill==0.3.5.1
fi

# Fix for DGL not finding CUDA libraries (if relevant for LPB, kept from sample just in case)
# Note: LPB mainly uses PyTorch and custom diffusion code, DGL might not be strict req but good to safekeep env vars
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(python -c "import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)) + '/nvidia/cusparse/lib')")
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(python -c "import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)) + '/nvidia/cublas/lib')")

# Verify Dependencies
python -c "import torch; print(f'Torch: {torch.__version__}, CUDA Available: {torch.cuda.is_available()}')" 2>&1 | tee -a "$RUN_LOG"

# =============================================================================
# 2. PHASE: TRAINING BASE DIFFUSION POLICY (TRANSPORT TASK)
# =============================================================================
log_message ""
log_message "--- 2. PHASE: TRAINING BASE POLICY (Transport) ---"
log_message "Starting training for Transport task..."

# Construct the command
# Using a fixed seed and cuda:0 device as per plan
# Output dir uses hydra syntax for timestamping
CMD_TRAIN="python train.py --config-dir=. --config-name=image_transport_diffusion_policy_cnn.yaml training.seed=42 training.device=cuda:0 hydra.run.dir=\"data/outputs/\${now:%Y.%m.%d}/\${now:%H.%M.%S}_\${name}_\${task_name}\""

log_message "Executing: $CMD_TRAIN"

# Evaluate the command string to handle variable expansion if needed, but simple execution is safer
eval $CMD_TRAIN 2>&1 | tee -a "$RUN_LOG"
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    log_message "❌ Training Failed! code: $EXIT_CODE"
    exit $EXIT_CODE
fi
log_message "✅ Training Complete."

# =============================================================================
# SUMMARY
# =============================================================================
log_message ""
log_message "========================================="
log_message "🎉 PIPELINE COMPLETED SUCCESSFULLY"
log_message "========================================="
log_message "Logs saved to: $RUN_LOG"

exit 0
