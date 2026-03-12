from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np

model = SentenceTransformer("clip-ViT-B-32")

def get_image_embedding(image_path):
    img = Image.open(image_path).convert("RGB")
    emb = model.encode(img, convert_to_numpy=True, normalize_embeddings=True)
    return np.array(emb, dtype="float32")
