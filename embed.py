import torch
from transformers import AutoModel
from typing import List
from PIL import Image
from huggingface_hub import login
import os
import getpass
from dotenv import load_dotenv
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    raise ValueError("HF_TOKEN not found in environment variables")

login(token=hf_token)

print("✅ Logged into HuggingFace!")
class NemotronVLEmbeddings:
    """Custom multimodal embedding model using llama-nemotron-embed-vl-1b-v2."""
    
    def __init__(self, model_name: str = "nvidia/llama-nemotron-embed-vl-1b-v2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading embedding model: {model_name}...")
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            attn_implementation="eager",  # Use standard attention (Flash Attention not required)
        ).eval()
        
        # Force eager attention on nested language model (fix for Flash Attention not installed)
        if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'config'):
            self.model.language_model.config._attn_implementation = "eager"
        
        # Configure processor for different modalities
        self.model.processor.p_max_length = 8192  # Text-only default
        self.model.processor.max_input_tiles = 6
        self.model.processor.use_thumbnail = True
        print("✅ Embedding model loaded!")
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a text query."""
        with torch.inference_mode():
            embeddings = self.model.encode_queries([text])
            return embeddings[0].cpu().float().numpy().tolist()
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed text documents."""
        with torch.inference_mode():
            embeddings = self.model.encode_documents(texts=texts)
            return embeddings.cpu().float().numpy().tolist()
    
    def embed_images(self, images: List[Image.Image]) -> List[List[float]]:
        """Embed document images."""
        self.model.processor.p_max_length = 2048  # Image mode
        with torch.inference_mode():
            embeddings = self.model.encode_documents(images=images)
        self.model.processor.p_max_length = 8192  # Reset
        return embeddings.cpu().float().numpy().tolist()
    
    def embed_image_text_pairs(self, images: List[Image.Image], texts: List[str]) -> List[List[float]]:
        """Embed image + text pairs for maximum retrieval accuracy."""
        self.model.processor.p_max_length = 10240  # Image+text mode
        with torch.inference_mode():
            embeddings = self.model.encode_documents(images=images, texts=texts)
        self.model.processor.p_max_length = 8192  # Reset
        return embeddings.cpu().float().numpy().tolist()

# Initialize the embedding model
embeddings_model = NemotronVLEmbeddings()