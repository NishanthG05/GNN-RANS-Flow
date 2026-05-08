import numpy as np
import os

path = 'Wind Comfort Data/expanded_dataset_1000.npz'
if not os.path.exists(path):
    print(f"File not found: {path}")
else:
    try:
        print(f"Inspecting {path}...")
        data = np.load(path)
        print(f"Keys: {list(data.keys())}")
        for k in data.keys():
            # Accessing .shape on an NpzFile item shouldn't trigger a full load in recent numpy
            # but let's be safe and just print if we can.
            s = data[k].shape
            dt = data[k].dtype
            print(f"  - {k}: shape={s}, dtype={dt}")
    except Exception as e:
        print(f"Error during inspection: {e}")
