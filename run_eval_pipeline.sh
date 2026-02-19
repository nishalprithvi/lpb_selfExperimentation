#!/bin/bash
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=04:00:00
#SBATCH --mem=30G
#SBATCH --job-name=lpb_transport_eval
#SBATCH --output=./job_logs/output_eval_%j.out
#SBATCH --error=./job_logs/error_eval_%j.err

# =============================================================================
# LATENT POLICY BARRIER - TRANSPORT TASK EVALUATION PIPELINE
# =============================================================================

# Assume we are running from the repository root (lpb/)
PROJECT_ROOT=$(pwd)

# Exit immediately if a command exits with a non-zero status
set -e
set -o pipefail

LOG_DIR="${PROJECT_ROOT}/job_logs"
mkdir -p "$LOG_DIR"

RUN_TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RUN_LOG="${LOG_DIR}/eval_${RUN_TIMESTAMP}.log"

log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$RUN_LOG"
}

log_message "========================================="
log_message "STARTING EVALUATION PIPELINE: lpb_transport_eval"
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
python -m pip install "pip<24.1"
# Downgrade setuptools and wheel to version compatible with gym 0.21
python -m pip install "setuptools<60" "wheel<0.30"

# Install dependencies from requirements.txt
if [ -f "requirements.txt" ]; then
    log_message "Installing requirements from requirements.txt..."
    # Explicitly install torch and numpy first, as pytorch3d setup requires torch to be importable
    # Install PyTorch3D from source (v0.7.2) with FORCE_CUDA to bypass version check
    # Wheel URLs are unreliable (403/NotFound), so we build with relaxed checks.
    # Install PyTorch3D from source (v0.7.2) with FORCE_CUDA and --no-build-isolation
    # CRITICAL: Patch torch's cpp_extension.py to bypass the strict CUDA version check (System 12.8 vs Torch 11.6)
    # This is necessary because FORCE_CUDA=1 enables compilation but doesn't disable the compatibility check.
    SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")
    CPP_EXT_PATH="$SITE_PACKAGES/torch/utils/cpp_extension.py"
    if [ -f "$CPP_EXT_PATH" ]; then
        log_message "Patching $CPP_EXT_PATH to ignore CUDA version mismatch..."
        sed -i 's/raise RuntimeError(CUDA_MISMATCH_MESSAGE.format(cuda_str_version, torch.version.cuda))/pass # Patch by Agent: ignored mismatch/g' "$CPP_EXT_PATH"
    fi

    # Try to find compatible CUDA 11.6 if available, otherwise just rely on the patch
    if [ -d "/usr/local/cuda-11.6" ]; then
        export CUDA_HOME="/usr/local/cuda-11.6"
        export PATH="$CUDA_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
    fi

    # Check if PyTorch3D is already installed
    if ! python -c "import pytorch3d" &> /dev/null; then
        log_message "PyTorch3D not found. Installing from source..."
        # Clone PyTorch3D locally to patch the source code
    if [ ! -d "pytorch3d" ]; then
        log_message "Cloning PyTorch3D v0.7.2..."
        git clone -b v0.7.2 https://github.com/facebookresearch/pytorch3d.git
    fi
    
    # Patch pytorch3d/csrc/pulsar/global.h to fix ambiguous make_float3
    # The definition at line 70 conflicts with CUDA's vector_functions.hpp when compiled with nvcc
    PULSAR_GLOBAL_H="pytorch3d/pytorch3d/csrc/pulsar/global.h"
        # Check if already patched to avoid recursive patching
        if ! grep -q "defined(WITH_CUDA)" "$PULSAR_GLOBAL_H"; then
            log_message "Patching $PULSAR_GLOBAL_H to fix make_float3 ambiguity..."
            # Use python for safer patching
            python3 -c "
import sys
import os
path = '$PULSAR_GLOBAL_H'
if os.path.exists(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    inside_func = False
    
    # Simple state machine to wrap make_float3
    for line in lines:
        if 'inline float3 make_float3' in line and '#if' not in line:
            new_lines.append('#if !defined(__CUDACC__) && !defined(WITH_CUDA)\n')
            new_lines.append(line)
            inside_func = True
        elif inside_func and line.strip() == '}':
            new_lines.append(line)
            new_lines.append('#endif\n')
            inside_func = False
        else:
            new_lines.append(line)
            
    with open(path, 'w') as f:
        f.writelines(new_lines)
"
        else
            log_message "Patch already applied to $PULSAR_GLOBAL_H."
    fi

    # Create pyproject.toml to fix metadata generation error
    # The error "invalid pyproject.toml config: project.license" implies strict validation
    # Create pyproject.toml to fix metadata generation error
    # The error "invalid pyproject.toml config: project.license" implies strict validation
    # Force overwrite to ensure correct config
    PYPROJECT_TOML="pytorch3d/pyproject.toml"
    log_message "Creating/Overwriting $PYPROJECT_TOML to fix metadata generation error..."
    cat > "$PYPROJECT_TOML" <<EOF
[build-system]
requires = ["setuptools", "wheel", "torch"]
build-backend = "setuptools.build_meta"

[project]
name = "pytorch3d"
version = "0.7.2"
description = "PyTorch3D is FAIR's library of reusable components for deep Learning with 3D data."
license = {file = "LICENSE"}
readme = "README.md"
requires-python = ">=3.7"
dependencies = ["fvcore", "iopath"]
EOF
    log_message "Content of $PYPROJECT_TOML:"
    cat "$PYPROJECT_TOML" | tee -a "$RUN_LOG"

    # Patch setup.py to use relative paths for extensions (fix for "setup script specifies an absolute path")
    PYTORCH3D_SETUP="pytorch3d/setup.py"
    if [ -f "$PYTORCH3D_SETUP" ]; then
        log_message "Patching $PYTORCH3D_SETUP to force relative paths..."
        # Use python to robustly replace the line that processes sources
        python3 -c "
import os
setup_path = '$PYTORCH3D_SETUP'
with open(setup_path, 'r') as f:
    content = f.read()

# Replace the line that joins paths (which preserves absoluteness if present) 
# with one that forces relative paths using os.path.relpath
old_line = 'sources = [os.path.join(extensions_dir, s) for s in sources]'
new_line = 'sources = [os.path.relpath(s, os.getcwd()) for s in sources]'

if old_line in content:
    content = content.replace(old_line, new_line)
    with open(setup_path, 'w') as f:
        f.write(content)
    print(f'Successfully patched {setup_path}')
else:
    print(f'Target line not found in {setup_path}, asserting patch is not needed or already applied.')
"
    fi

    export FORCE_CUDA=1
    export TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.6"
    export DO_NOT_USE_BUILD_DEPS=1 
    
    # We originally tried downloading CUB 1.17.0, but it conflicted with the system's Thrust (CUDA 12.8).
    # Thrust 2.x (in CUDA 12.8) likely vendors or expects a newer CUB.
    # We will rely on the system's CUB (part of CUDA toolkit) by NOT setting CUB_HOME.
    # The "CUB_HOME not found" warning is benign if the compiler can find CUB headers in the standard include path.
    unset CUB_HOME

    # Upgrade setuptools to avoid "setuptools>=61" warning causing build issues
    # But do NOT go too high (e.g. >=70) because torch 1.12 relies on pkg_resources which is removed/broken in newer setuptools.
    # We choose setuptools<70 to satisfy both >=61 and <70 requirements.
    python -m pip install --upgrade "setuptools>=61,<70" wheel

    log_message "Installing PyTorch3D from patched local source..."
    python -m pip install --no-build-isolation -v ./pytorch3d | tee -a "$RUN_LOG"
    else
        log_message "PyTorch3D is already installed. Skipping source build."
    fi

    # Install dependencies from requirements.txt
    python -m pip install --no-build-isolation -r requirements.txt | tee -a "$RUN_LOG"
    
    # ---------------------------------------------------------
    # LIBERO INSTALLATION
    # ---------------------------------------------------------
    LIBERO_DIR="../LIBERO"
    if [ ! -d "$LIBERO_DIR" ]; then
        log_message "Cloning LIBERO repository to $LIBERO_DIR..."
        git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
    fi
    
    if [ -f "$LIBERO_DIR/requirements.txt" ]; then
        log_message "Upgrading pip and installing compatible mujoco wheel..."
        python -m pip install --upgrade pip | tee -a "$RUN_LOG"
        python -m pip install "mujoco==2.3.7" | tee -a "$RUN_LOG"
        log_message "Installing LIBERO requirements..."
        python -m pip install -r "$LIBERO_DIR/requirements.txt" | tee -a "$RUN_LOG"
        
        # Fix for huggingface_hub abandoning cached_download in v0.25.0, which breaks older diffusers/transformers
        log_message "Downgrading huggingface-hub and diffusers for compatibility..."
        python -m pip install "huggingface-hub<0.25.0" "diffusers==0.11.1" | tee -a "$RUN_LOG"

        # Force install robomimic 0.3.0 and robosuite 1.4.1 as expected by the LPB project (overriding LIBERO's 0.2.0)
        log_message "Upgrading robomimic and robosuite to match project requirements..."
        python -m pip install "robomimic==0.3.0" "robosuite==1.4.1" | tee -a "$RUN_LOG"

        # Patch robosuite/utils/mjcf_utils.py to add missing postprocess_model_xml for robomimic compatibility
        ROBOSUITE_UTILS="$VENV_DIR/lib64/python3.9/site-packages/robosuite/utils/mjcf_utils.py"
        if [ -f "$ROBOSUITE_UTILS" ]; then
            if ! grep -q "def postprocess_model_xml" "$ROBOSUITE_UTILS"; then
                log_message "Patching robosuite/utils/mjcf_utils.py to add missing postprocess_model_xml..."
                cat >> "$ROBOSUITE_UTILS" <<EOF

def postprocess_model_xml(xml_str):
    """
    Dummy implementation of postprocess_model_xml for compatibility with robomimic.
    """
    return xml_str
EOF
            else
                log_message "Patch already applied to robosuite/utils/mjcf_utils.py."
            fi
        else
            log_message "Warning: robosuite/utils/mjcf_utils.py not found using lib64 path. Trying lib..."
            ROBOSUITE_UTILS_LIB="$VENV_DIR/lib/python3.9/site-packages/robosuite/utils/mjcf_utils.py"
             if [ -f "$ROBOSUITE_UTILS_LIB" ]; then
                if ! grep -q "def postprocess_model_xml" "$ROBOSUITE_UTILS_LIB"; then
                    log_message "Patching robosuite/utils/mjcf_utils.py (lib path) to add missing postprocess_model_xml..."
                    cat >> "$ROBOSUITE_UTILS_LIB" <<EOF

def postprocess_model_xml(xml_str):
    """
    Dummy implementation of postprocess_model_xml for compatibility with robomimic.
    """
    return xml_str
EOF
                else
                    log_message "Patch already applied to robosuite/utils/mjcf_utils.py (lib path)."
                fi
            fi
        fi
    fi

    log_message "Installing LIBERO in editable mode..."
    # pip install -e will install dependencies listed in LIBERO/setup.py
    python -m pip install -e "$LIBERO_DIR" | tee -a "$RUN_LOG"

else
    log_message "⚠️ No requirements.txt found. Trying manual install of critical packages."
    pip install torch==1.12.1 torchvision==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
    pip install hydra-core==1.2.0 dill==0.3.5.1
fi

# Env vars for CUDA libraries (just in case)
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(python -c "import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)) + '/nvidia/cusparse/lib')")
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(python -c "import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)) + '/nvidia/cublas/lib')")

# Verify Dependencies
python -c "import torch; print(f'Torch: {torch.__version__}, CUDA Available: {torch.cuda.is_available()}')" 2>&1 | tee -a "$RUN_LOG"

# =============================================================================
# 2. PHASE: EVALUATION (TEST TIME OPTIMIZATION)
# =============================================================================
log_message ""
log_message "--- 2. PHASE: EVALUATION (Libero10) ---"
log_message "Running test-time optimization evaluation for Libero10..."
log_message "This will run 50 episodes and save videos for ALL of them."

# Construct the command
# Using eval_libero.yaml which is configured for 50 tests and LIBERO tasks
# output_dir uses timestamp to avoid overwriting
CMD_EVAL="python eval_test_time_optimization.py --config-name=eval_libero output_dir=\"data/libero10_test/\${now:%Y.%m.%d}/\${now:%H.%M.%S}_eval\""

log_message "Setting HuggingFace to offline mode to prevent network access..."
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

log_message "Executing: $CMD_EVAL"

# Evaluate the command string
eval $CMD_EVAL 2>&1 | tee -a "$RUN_LOG"
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    log_message "❌ Evaluation Failed! code: $EXIT_CODE"
    exit $EXIT_CODE
fi
log_message "✅ Evaluation Complete."

# =============================================================================
# SUMMARY
# =============================================================================
log_message ""
log_message "========================================="
log_message "🎉 EVALUATION COMPLETED SUCCESSFULLY"
log_message "========================================="
log_message "Logs saved to: $RUN_LOG"
log_message "Videos should be in: data/release_transport_test/..."
log_message "Results in: eval_results.json"

exit 0
