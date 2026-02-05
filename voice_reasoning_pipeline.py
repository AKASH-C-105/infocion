from audio import asr_model
from safety import safety_guard
from retrive import retrieve
from llm import llm


class VoiceSafetyReasoningPipeline:

    def __init__(self):
        self.asr = asr_model
        self.safety = safety_guard

    # ----------------------------------
    # Voice → Text
    # ----------------------------------
    def transcribe_voice(self, audio_path):

        print("\n🎤 Transcribing voice...")

        result = self.asr.transcribe(audio_path)

        if hasattr(result, "text"):
            query = result.text
        else:
            query = str(result)

        print("📝 Transcription:", query)

        return query

    # ----------------------------------
    # Input Safety
    # ----------------------------------
    def input_safety_check(self, query):

        print("\n🛡️ Checking input safety...")

        safety = self.safety.check_safety(query)

        is_safe = safety.get("User Safety", "unsafe").lower() == "safe"

        return is_safe, safety

    # ----------------------------------
    # Retrieval + Reasoning
    # ----------------------------------
    def reasoning_step(self, query):

        print("\n📚 Retrieving knowledge...")

        chunks = retrieve(query, top_k=3)

        context = "\n\n".join([c["text"] for c in chunks])

        prompt = f"""
Use the following context to answer the user question.

Context:
{context}

Question:
{query}

Answer clearly and accurately.
"""

        print("\n🤖 Running reasoning LLM...")

        return llm.generate(prompt, enable_thinking=True)

    # ----------------------------------
    # Output Safety
    # ----------------------------------
    def output_safety_check(self, query, response):

        print("\n🛡️ Checking output safety...")

        safety = self.safety.check_safety(query, response)

        is_safe = (
            safety.get("User Safety", "unsafe").lower() == "safe"
            and safety.get("Response Safety", "safe").lower() == "safe"
        )

        return is_safe, safety

    # ----------------------------------
    # MAIN PIPELINE
    # ----------------------------------
    def run(self, audio_path):

        query = self.transcribe_voice(audio_path)

        safe, safety_info = self.input_safety_check(query)
        if not safe:
            return {"error": "Unsafe input", "safety": safety_info}

        response = self.reasoning_step(query)

        safe, safety_info = self.output_safety_check(query, response)
        if not safe:
            return {"error": "Unsafe output", "safety": safety_info}

        return {
            "query": query,
            "response": response,
            "safety": safety_info
        }
