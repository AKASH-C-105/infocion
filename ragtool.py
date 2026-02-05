from langchain_core.tools import tool
from llm import llm
from retrive import retrieve_and_rerank
# Define RAG tool
@tool
def search_knowledge_base(query: str) -> str:
    """Search the knowledge base for information about NVIDIA technologies, robotics, AI, and related topics.
    
    Use this tool when you need factual information about:
    - NVIDIA Isaac Lab and robotics
    - Autonomous vehicles and NVIDIA DRIVE  
    - Nemotron models and architecture
    - Genomics research (Evo-2)
    - RAG fundamentals
    - Any other technical topics in the knowledge base
    
    Args:
        query: The search query to find relevant documents
        
    Returns:
        Relevant information from the knowledge base with image descriptions
    """
    # Retrieve and rerank documents
    docs = retrieve_and_rerank(query, top_k=3)
    
    # Build context with text
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(f"{i}. {doc['text']}")
    
    # Describe images if present
    for doc in docs:
        if doc.get("image") is not None:
            desc = llm.describe_image(
                doc["image"],
                f"Describe this image in the context of: {query}"
            )
            context_parts.append(f"\n[Image from {doc['id']}]: {desc}")
    
    return "\n\n".join(context_parts)


print("✅ RAG tool defined!")
print("   Function: search_knowledge_base")
print("   Capabilities: Multimodal retrieval + reranking + image description")