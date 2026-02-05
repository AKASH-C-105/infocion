from agent import agent_graph
from audio import asr_model
from llm import llm
from safety import safety_guard
class VoiceRAGAgent:
    """
    Voice-powered RAG agent with mandatory safety checks.
    
    Pipeline:
    1. Voice Input → ASR transcription
    2. Input Safety Check → Reject if unsafe
    3. Agent Loop (with RAG tool as needed)
       - If image in context → VLM describes it
       - LLM reasons over context
    4. Output Safety Check → Filter if unsafe
    5. Return safe response
    """
    
    def __init__(self, agent_graph, asr_model, safety_guard, vlm_model=None):
        self.agent = agent_graph  # CompiledStateGraph from create_agent
        self.asr = asr_model
        self.safety = safety_guard
        self.vlm = vlm_model  # NemotronLLM for image descriptions
    
    def _extract_response(self, result: dict) -> str:
        """Extract the final response from agent result."""
        messages = result.get("messages", [])
        if not messages:
            return ""
        
        # Get the last AI message
        for msg in reversed(messages):
            if hasattr(msg, 'content') and hasattr(msg, 'type'):
                if msg.type == 'ai' and msg.content:
                    return msg.content
            elif isinstance(msg, dict) and msg.get('type') == 'ai':
                return msg.get('content', '')
        
        # Fallback: return last message content
        last_msg = messages[-1]
        if hasattr(last_msg, 'content'):
            return last_msg.content
        return str(last_msg)
    
    def run_voice(self, audio_path: str, verbose: bool = True) -> dict:
        """
        Run the full voice RAG pipeline.
        
        Pipeline Steps:
        1. ASR: Convert voice to text
        2. Safety Check: Validate input is safe
        3. Agent: Process with RAG tool (auto-loops until satisfied)
           - Uses VLM if images are retrieved
           - Uses LLM for reasoning
        4. Safety Check: Validate output is safe
        5. Return: Safe response
        
        Args:
            audio_path: Path to audio file
            verbose: Print pipeline steps
            
        Returns:
            dict with query, response, is_safe, and metadata
        """
        # ═══════════════════════════════════════════════════════════════
        # STEP 1: Voice → Text (ASR)
        # ═══════════════════════════════════════════════════════════════
        if verbose:
            print("=" * 70)
            print("🎤 STEP 1: Voice Transcription (Nemotron ASR)")
            print("=" * 70)
        
        transcription = self.asr.transcribe(audio_path)
        
        # Handle different transcription output formats
        if hasattr(transcription, 'text'):
            query = transcription.text
        else:
            query = str(transcription)
        
        # Clean up query if it contains Hypothesis wrapper
        if "text='" in query:
            import re
            match = re.search(r"text='([^']+)'", query)
            if match:
                query = match.group(1)
        
        if not query or not query.strip():
            return {"error": "No speech detected in audio", "is_safe": False}
        
        if verbose:
            print(f"📝 Transcription: {query}\n")
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 2: Input Safety Check
        # ═══════════════════════════════════════════════════════════════
        if verbose:
            print("=" * 70)
            print("🛡️ STEP 2: Input Safety Validation")
            print("=" * 70)
        
        input_safety = self.safety.check_safety(query)
        input_is_safe = input_safety.get("User Safety", "unsafe").lower() == "safe"
        
        if verbose:
            print(f"   Safety Result: {input_safety}")
        
        if not input_is_safe:
            if verbose:
                print("❌ INPUT REJECTED: Safety violation detected\n")
            return {
                "query": query,
                "response": "I cannot process this request due to safety concerns.",
                "is_safe": False,
                "safety_details": input_safety,
                "blocked_at": "input_validation"
            }
        
        if verbose:
            print("✅ Input is safe - proceeding to agent\n")
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 3: Agent Processing (with RAG tool)
        # ═══════════════════════════════════════════════════════════════
        if verbose:
            print("=" * 70)
            print("🤖 STEP 3: Agent Processing (RAG Tool Available)")
            print("=" * 70)
            print("   Agent will automatically:")
            print("   - Decide if knowledge base search is needed")
            print("   - Call RAG tool to retrieve documents")
            print("   - Use VLM if images are in retrieved context")
            print("   - Generate response grounded in facts")
            print("-" * 70)
        
        try:
            # Invoke the agent with proper message format for LangChain v1.0
            result = self.agent.invoke({
                "messages": [("user", query)]
            })
            
            # Extract the final response
            response = self._extract_response(result)
            
            if verbose:
                print("-" * 70)
                print("✅ Agent completed successfully\n")
                
        except Exception as e:
            if verbose:
                print(f"❌ Agent error: {e}\n")
            return {
                "query": query,
                "error": str(e),
                "is_safe": False,
                "blocked_at": "agent_execution"
            }
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 4: Output Safety Check
        # ═══════════════════════════════════════════════════════════════
        if verbose:
            print("=" * 70)
            print("🛡️ STEP 4: Output Safety Validation")
            print("=" * 70)
        
        output_safety = self.safety.check_safety(query, response)
        
        user_safe = output_safety.get("User Safety", "unsafe").lower() == "safe"
        response_safe = output_safety.get("Response Safety", "safe").lower() == "safe"
        is_safe = user_safe and response_safe
        
        if verbose:
            print(f"   Safety Result: {output_safety}")
        
        if not is_safe:
            if verbose:
                print("❌ OUTPUT FILTERED: Safety violation in response\n")
            return {
                "query": query,
                "response": "The generated response was filtered due to safety concerns.",
                "is_safe": False,
                "safety_details": output_safety,
                "blocked_at": "output_validation"
            }
        
        if verbose:
            print("✅ Output is safe\n")
        
        # ═══════════════════════════════════════════════════════════════
        # STEP 5: Return Safe Response
        # ═══════════════════════════════════════════════════════════════
        return {
            "query": query,
            "response": response,
            "is_safe": True,
            "safety_details": output_safety
        }


# Create the voice RAG agent with all components
voice_agent = VoiceRAGAgent(
    agent_graph=agent_graph,
    asr_model=asr_model,
    safety_guard=safety_guard,
    vlm_model=llm  # NemotronLLM for VLM image description
)

print("✅ Voice RAG Agent initialized!")
print()
print("Pipeline Flow:")
print("  1. 🎤 Voice Input → Nemotron ASR → Text")
print("  2. 🛡️ Safety Check (input) → Reject if unsafe")
print("  3. 🤖 Agent Loop (LangChain v1.0 create_agent)")
print("     └─ RAG Tool → Embed + Rerank + VLM (if images)")
print("  4. 🛡️ Safety Check (output) → Filter if unsafe")
print("  5. ✅ Return safe response")