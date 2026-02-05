import numpy as np
import faiss
import pickle
import os

from ingest import load_documents
from embed import embeddings_model
from llm import llm   # ⭐ Used for image captioning

INDEX_PATH = "data/storage/faiss.index"
META_PATH = "data/storage/metadata.pkl"

os.makedirs("data/storage", exist_ok=True)

CHUNK_SIZE = 200
CHUNK_OVERLAP = 50


# ---------------------------
# Chunk text
# ---------------------------
def chunk_text(text):

    words = text.split()
    chunks = []

    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunks.append(" ".join(words[i:i + CHUNK_SIZE]))

    return chunks


# ---------------------------
# OFFLINE PIPELINE
# ---------------------------
def build_index():

    print("🚀 Building multimodal FAISS index...")

    documents = load_documents()

    chunk_metadata = []
    chunk_embeddings = []

    chunk_id = 0

    for doc in documents:

        # =====================================================
        # IMAGE DOCUMENT
        # =====================================================
        if doc["image"] is not None:

            print(f"🖼️ Captioning image: {doc['doc_id']}")

            try:
                # ⭐ Generate semantic caption
                caption = llm.describe_image(
                    doc["image"],
                    "Describe this image in detail for knowledge retrieval."
                )

            except Exception as e:
                print(f"⚠️ Captioning failed: {e}")
                caption = f"Image file: {doc['doc_id']}"

            # ⭐ Embed image + caption together
            emb = embeddings_model.embed_image_text_pairs(
                [doc["image"]],
                [caption]
            )[0]

            chunk_metadata.append({
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "text": caption,
                "image": doc["image"]
            })

            chunk_embeddings.append(emb)
            chunk_id += 1


        # =====================================================
        # TEXT DOCUMENT
        # =====================================================
        else:

            chunks = chunk_text(doc["text"])

            for chunk in chunks:

                emb = embeddings_model.embed_documents([chunk])[0]

                chunk_metadata.append({
                    "chunk_id": chunk_id,
                    "doc_id": doc["doc_id"],
                    "text": chunk,
                    "image": None
                })

                chunk_embeddings.append(emb)
                chunk_id += 1


    # =====================================================
    # CREATE FAISS INDEX
    # =====================================================
    chunk_embeddings = np.array(chunk_embeddings, dtype=np.float32)

    faiss.normalize_L2(chunk_embeddings)

    dim = chunk_embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(chunk_embeddings)

    # Save index
    faiss.write_index(index, INDEX_PATH)

    # Save metadata
    with open(META_PATH, "wb") as f:
        pickle.dump(chunk_metadata, f)

    print("✅ Multimodal index saved successfully")
    print(f"   Total chunks stored: {len(chunk_metadata)}")


# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    build_index()
