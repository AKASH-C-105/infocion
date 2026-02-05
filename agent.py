# Create LangChain v1.0 Agent using the modern create_agent API
from langchain.agents import create_agent
from langchain_nvidia_ai_endpoints import ChatNVIDIA

import warnings
from ragtool import search_knowledge_base
NVIDIA_API_KEY = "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"
# Suppress the type warning for custom NVIDIA models
warnings.filterwarnings("ignore", message="Found nvidia/nemotron-3-nano-30b-a3b")

# Configure the LLM for the agent using ChatNVIDIA
agent_llm = ChatNVIDIA(
    model="nvidia/nemotron-3-nano-30b-a3b",
    api_key=NVIDIA_API_KEY,
    temperature=0.7,
)

# System prompt for the agent
AGENT_SYSTEM_PROMPT = """You are a helpful AI assistant with access to a knowledge base about NVIDIA technologies, AI, and robotics.

IMPORTANT: When the user asks a question that requires factual information about:
- NVIDIA Isaac Lab or robotics
- Autonomous vehicles or NVIDIA DRIVE
- Nemotron models and architecture
- Genomics research (Evo-2)
- RAG fundamentals
- Any other technical topics

You MUST use the search_knowledge_base tool to retrieve accurate information.
Do NOT make up information - always search first for factual queries.

For simple greetings or conversational responses, you may respond directly.

Always be concise, helpful, and ground your answers in the retrieved information."""

# Create the agent using LangChain v1.0 create_agent API
# This returns a CompiledStateGraph that automatically loops until done
agent_graph = create_agent(
    model=agent_llm,
    tools=[search_knowledge_base],
    system_prompt=AGENT_SYSTEM_PROMPT,
)

print("✅ LangChain v1.0 Agent created!")
print("   API: langchain.agents.create_agent (LangChain v1.0)")
print("   Model: nvidia/nemotron-3-nano-30b-a3b via ChatNVIDIA")
print("   Tools: search_knowledge_base")
print("   Returns: CompiledStateGraph (auto-loops until complete)")