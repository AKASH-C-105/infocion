import torch
from transformers import AutoModel
from typing import List
from PIL import Image

from transformers import AutoModelForSequenceClassification, AutoProcessor

class NemotronVLReranker:
    """Multimodal reranker using llama-nemotron-rerank-vl-1b-v2."""
    
    def __init__(self, model_name: str = "nvidia/llama-nemotron-rerank-vl-1b-v2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading reranking model: {model_name}...")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            attn_implementation="eager",  # Use standard attention (Flash Attention not required)
        ).eval()
        
        # Force eager attention on nested language model (fix for Flash Attention not installed)
        # For SequenceClassification models, the path is model.model.language_model
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'language_model'):
            self.model.model.language_model.config._attn_implementation = "eager"
        
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
            max_input_tiles=6,
            use_thumbnail=True,
            rerank_max_length=8192
        )
        print("✅ Reranking model loaded!")
    
    def rerank(
        self,
        query: str,
        documents: List[dict],  # [{"text": ..., "image": ...}]
        top_k: int = 5
    ) -> List[dict]:
        """Rerank documents by relevance to the query."""
        
        # Build examples for the reranker
        examples = []
        for doc in documents:
            example = {
                "question": query,
                "doc_text": doc.get("text", ""),
                "doc_image": doc.get("image", "")
            }
            examples.append(example)
        
        # Process and run inference
        batch_dict = self.processor.process_queries_documents_crossencoder(examples)
        batch_dict = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch_dict.items()
        }
        
        with torch.no_grad():
            outputs = self.model(**batch_dict, return_dict=True)
        
        # Get scores and sort
        logits = outputs.logits.squeeze(-1).cpu().numpy()
        scored_docs = [(doc, score) for doc, score in zip(documents, logits)]
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return [doc for doc, _ in scored_docs[:top_k]]

# Initialize the reranker
reranker = NemotronVLReranker()