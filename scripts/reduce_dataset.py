import os
import shutil

def reduce_dataset(src, dest, limit=100):
    # Clear destination if it exists to ensure a strict reduction
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest, exist_ok=True)
    
    files = os.listdir(src)[:limit]
    print(f"Copying {len(files)} files from {src} to {dest}...")

    for f in files:
        shutil.copy(os.path.join(src, f), os.path.join(dest, f))

# Use lowercase 'processed' to match main.py
reduce_dataset("data/raw/train/NORMAL", "data/processed/train/normal", 100)
reduce_dataset("data/raw/train/PNEUMONIA", "data/processed/train/pneumonia", 100)
