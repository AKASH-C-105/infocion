class VoiceSafetyReasoningPipeline:

    def __init__(self, asr, safety, retriever, llm):
        self.asr = asr
        self.safety = safety
        self.retriever = retriever
        self.llm = llm

    def run(self, audio_path):

        print("\n🎤 Transcribing voice...")
        result = self.asr.transcribe(audio_path)
        if hasattr(result, "text"):
            query = result.text
        else:
            query = str(result)

        print("📝 Transcription:", query)

        # Input Safety
        print("\n🛡️ Checking input safety...")
        if not self.safety.is_safe(query):
            return {"error": "Unsafe input"}

        # Retrieval
        print("\n📚 Retrieving knowledge...")
        chunks = self.retriever.retrieve(query, top_k=3)
        context = "\n\n".join([c["text"] for c in chunks])

        # LLM Reasoning
        prompt = f"""
Use the following context to answer the user question.

Context:
{context}

Question:
{query}

Answer clearly and accurately.
"""
        print("\n🤖 Running reasoning LLM...")
        response = self.llm.generate(prompt)

        # Output Safety
        print("\n🛡️ Checking output safety...")
        if not self.safety.is_safe(query, response):
            return {"error": "Unsafe output"}

        return {
            "query": query,
            "response": response,
            "is_safe": True
        }
