import numpy as np
import faiss
import pickle


class Retriever:

    def __init__(
        self,
        embeddings_model,
        reranker,
        index_path="data/storage/faiss.index",
        meta_path="data/storage/metadata.pkl"
    ):
        self.embeddings_model = embeddings_model
        self.reranker = reranker

        print("📦 Loading FAISS index...")
        self.index = faiss.read_index(index_path)

        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        print("✅ Retriever initialized")

    def retrieve(self, query: str, top_k: int = 3):

        print(f"\n🔍 Query: {query}")

        query_embedding = np.array(
            [self.embeddings_model.embed_query(query)],
            dtype=np.float32
        )

        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k * 4)

        candidates = [self.metadata[i] for i in indices[0]]

        # Defensive validation
        for c in candidates:
            if c.get("image") is not None and not hasattr(c["image"], "size"):
                c["image"] = None

        reranked = self.reranker.rerank(query, candidates, top_k=top_k)

        return reranked
