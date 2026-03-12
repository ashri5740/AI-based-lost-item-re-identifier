from flask import Flask, render_template, request
import os
import faiss
import pandas as pd
from model import get_image_embedding # Assuming model.py is in the same directory

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

INDEX_FILE = "dataset/faiss.index"
METADATA_FILE = "dataset/metadata.csv"
TOP_K = 5

# --- Added Index Loading Logic with Error Handling ---
index = None
metadata = None
try:
    if os.path.exists(INDEX_FILE) and os.path.exists(METADATA_FILE):
        index = faiss.read_index(INDEX_FILE)
        metadata = pd.read_csv(METADATA_FILE)
        print("✅ FAISS Index and Metadata loaded successfully.")
    else:
        print("⚠️ Index files not found. Please run build_index.py first.")
except Exception as e:
    print(f"❌ Error loading index files: {e}")

@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    error_message = None

    if index is None or metadata is None:
        error_message = "Index not loaded. Please run 'build_index.py' to generate the dataset index."
        return render_template("index.html", results=results, error_message=error_message)

    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename != '':
            try:
                query_path = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(query_path)

                # Get query embedding
                query_emb = get_image_embedding(query_path).reshape(1, -1).astype("float32")

                # Search top-k
                distances, indices = index.search(query_emb, TOP_K)
                for dist, idx in zip(distances[0], indices[0]):
                    # Check if index is valid before access (for extra safety)
                    if idx < len(metadata):
                        results.append({
                            "filename": metadata.iloc[idx]["filename"],
                            "distance": round(float(dist), 4)
                        })
                    else:
                        print(f"Warning: Index {idx} out of bounds.")
            except Exception as e:
                error_message = f"An error occurred during search: {e}"
        else:
            error_message = "No file selected."

    return render_template("index.html", results=results, error_message=error_message)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)