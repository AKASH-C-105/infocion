import faiss
from embed import document_embeddings

# Normalize embeddings for cosine similarity
faiss.normalize_L2(document_embeddings)

# Create index
dimension = document_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity after normalization
index.add(document_embeddings)

print(f"✅ FAISS index created with {index.ntotal} vectors")

