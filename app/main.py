from models.asr.nemotron_asr import NemotronASR
from models.llm.nemotron_llm import NemotronLLM
from models.safety.nemotron_safety import NemotronSafetyGuard
from models.embeddings.nemotron_embeddings import embeddings_model
from models.reranker.nemotron_reranker import reranker
from rag.retrieval.retrieve import Retriever
from pipelines.voice_pipeline import VoiceSafetyReasoningPipeline
from app.config import settings

def main():

    print("🚀 Initializing system...\n")

    asr = NemotronASR()
    llm = NemotronLLM(settings.NVIDIA_API_KEY)
    safety = NemotronSafetyGuard()

    retriever = Retriever(
        embeddings_model=embeddings_model,
        reranker=reranker
    )

    pipeline = VoiceSafetyReasoningPipeline(
        asr=asr,
        safety=safety,
        retriever=retriever,
        llm=llm
    )

    result = pipeline.run("robotics.flac")

    print("\n🎯 FINAL RESULT:\n")
    print(result)


if __name__ == "__main__":
    main()
