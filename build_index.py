import os
import faiss
import numpy as np
import pandas as pd
from model import get_image_embedding

DATASET_DIR = "dataset/images"
INDEX_FILE = "dataset/faiss.index"
METADATA_FILE = "dataset/metadata.csv"

os.makedirs("dataset", exist_ok=True)

files = [f for f in os.listdir(DATASET_DIR)
         if f.lower().endswith((".jpg", ".png", ".jpeg"))]

if len(files) == 0:
    print("❌ No images found in dataset/images/")
    exit()

embeddings = []
metadata = []

for file in files:
    path = os.path.join(DATASET_DIR, file)
    print("🔹 Embedding:", file)
    emb = get_image_embedding(path)
    embeddings.append(emb)
    metadata.append({"filename": file})

embeddings = np.vstack(embeddings).astype("float32")
dim = embeddings.shape[1]

print("🔥 Building FAISS index...")
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

print("💾 Saving index...")
faiss.write_index(index, INDEX_FILE)

print("💾 Saving metadata...")
pd.DataFrame(metadata).to_csv(METADATA_FILE, index=False)

print("✅ INDEX BUILD COMPLETE!")

