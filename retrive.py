import numpy as np
import faiss
import pickle

from embed import embeddings_model
from reranker import reranker

INDEX_PATH = "data/storage/faiss.index"
META_PATH = "data/storage/metadata.pkl"


# ---------------------------
# Load index + metadata
# ---------------------------
index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

print("✅ Retrieval pipeline ready")


# ---------------------------
# ONLINE RETRIEVAL FUNCTION
# ---------------------------
def retrieve(query, top_k=3):

    print(f"\n🔍 Query: {query}")

    # Embed query
    query_embedding = np.array(
        [embeddings_model.embed_query(query)],
        dtype=np.float32
    )

    faiss.normalize_L2(query_embedding)

    # Retrieve larger candidate pool
    scores, indices = index.search(query_embedding, top_k * 4)

    candidates = [metadata[i] for i in indices[0]]

    # ⭐ Defensive validation for image field
    for c in candidates:
        if c.get("image") is not None and not hasattr(c["image"], "size"):
            c["image"] = None

    # Rerank
    reranked = reranker.rerank(query, candidates, top_k=top_k)

    return reranked


# ---------------------------
# TEST
# ---------------------------
if __name__ == "__main__":

    test_query = "Git works"

    results = retrieve(test_query, top_k=3)

    print("\n🏆 Top Chunks:\n")

    for i, chunk in enumerate(results, 1):

        print(f"--- Result {i} ---")
        print("Document:", chunk["doc_id"])
        print(chunk["text"][:300])
        print()
