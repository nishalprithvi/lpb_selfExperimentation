
import sys
import os

# Add current directory to path just in case
sys.path.append(os.getcwd())

try:
    print("Attempting to import SequentialLiberoImageRunner...")
    from diffusion_policy.env_runner.libero_image_sequential_runner import SequentialLiberoImageRunner
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()

print("Checking libero import...")
try:
    from libero.libero.envs.bddl_base_domain import TASK_MAPPING
    print("Libero import successful!")
except Exception as e:
    print(f"Libero import failed: {e}")
    traceback.print_exc()
