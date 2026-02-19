import torch
import dill
import sys

checkpoint_path = "data/libero10/model_ckpt/dyn_model/checkpoints/model_50.pth"

try:
    with open(checkpoint_path, 'rb') as f:
        payload = torch.load(f, map_location='cpu', pickle_module=dill)
    
    print("Keys in payload:", payload.keys())
    
    # helper function to search for keys
    def search_keys(d, name_prefix=""):
        found = False
        for k in d.keys():
            if isinstance(d[k], dict):
                 search_keys(d[k], name_prefix + k + ".")
            elif 'normalizer' in str(k):
                 print(f"Found normalizer key: {name_prefix}{k}")
                 found = True
        return found

    for key, val in payload.items():
        if isinstance(val, dict):
            print(f"Inspecting payload[{key}]...")
            # Check if this dictionary itself looks like a state dict
            normalizer_keys = [k for k in val.keys() if 'normalizer' in str(k)]
            if len(normalizer_keys) > 0:
                print(f"Found {len(normalizer_keys)} normalizer keys in {key}")
                print(f"Sample: {normalizer_keys[:5]}")
            else:
                print(f"No explicit 'normalizer' keys found in {key} top level.")
                # Optional: deep search if needed, but usually state_dicts are flat
        else:
            print(f"payload[{key}] is type {type(val)}")

    if 'cfg' in payload:
        print("Found 'cfg' in payload")
        print(payload['cfg'])

except Exception as e:
    print(f"Error loading checkpoint: {e}")
