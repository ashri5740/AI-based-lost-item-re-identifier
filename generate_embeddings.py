import os
import numpy as np
from model import get_image_embedding

DATASET_DIR = "dataset/images"
EMBEDDINGS_FILE = "dataset/embeddings.npy"

os.makedirs("dataset", exist_ok=True)

files = [f for f in os.listdir(DATASET_DIR)
         if f.lower().endswith((".jpg", ".png", ".jpeg"))]

if len(files) == 0:
    print("❌ No images found in dataset/images/")
    exit()

embeddings = []

for file in files:
    path = os.path.join(DATASET_DIR, file)
    print("🔹 Embedding:", file)
    emb = get_image_embedding(path)
    embeddings.append(emb)

# Convert list of 1D arrays → 2D array
embeddings = np.vstack(embeddings).astype("float32")
print("✅ Embeddings shape:", embeddings.shape)

# Save as .npy file
np.save(EMBEDDINGS_FILE, embeddings)
print(f"💾 Embeddings saved to {EMBEDDINGS_FILE}")