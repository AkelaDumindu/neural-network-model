import os, json, numpy as np
from utils import save_json

# --- Robust Path Configuration ---
# Get the directory of the current script (e.g., .../scripts)
script_dir = os.path.dirname(os.path.abspath(__file__))
# Get the project root (one level up, e.g., .../neural-network-model)
project_root = os.path.dirname(script_dir)
# Define the data directory path relative to the project root
data_dir = os.path.join(project_root, "data")
# --- End of new logic ---

# Use the new data_dir variable
base_dir = data_dir
profiles = {}

if not os.path.exists(base_dir):
    print(f"Error: Data directory not found at {base_dir}")
    exit()

print(f"Scanning for commit data in: {base_dir}")
for folder in os.listdir(base_dir):
    # Make sure we only check directories
    folder_path = os.path.join(base_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    cpath = os.path.join(folder_path, "commits.json")
    if not os.path.exists(cpath):
        continue
    
    try:
        with open(cpath, 'r', encoding='utf-8') as f:
            commits = json.load(f)
        
        for c in commits:
            # Ensure author is present and is a string
            if "author" in c and isinstance(c["author"], str):
                dev = c["author"]
                profiles.setdefault(dev, {"commits": 0})
                profiles[dev]["commits"] += 1
    except Exception as e:
        print(f"Warning: Could not process file {cpath}. Error: {e}")

if not profiles:
    print("Warning: No developer profiles were built. Check if 'commits.json' files exist and contain valid data.")
    exit()

# Convert to vectors
devs, vecs = [], []
for dev, feats in profiles.items():
    devs.append(dev)
    vecs.append([feats["commits"]])

vecs = np.array(vecs)

# --- Use the new data_dir for saving files ---
print("Saving profiles and features...")
save_json(profiles, os.path.join(data_dir, "dev_profiles.json"))
np.save(os.path.join(data_dir, "dev_features.npy"), vecs)
save_json({d: i for i, d in enumerate(devs)}, os.path.join(data_dir, "dev_to_idx.json"))

print(f"✅ Built {len(devs)} developer profiles")