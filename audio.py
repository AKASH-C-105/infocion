from something import asr_model
from voice_query import get_voice_query

# Only run when audio.py is executed directly
if __name__ == "__main__":
    transcription = asr_model.transcribe(get_voice_query)
    print(f"\n📝 Transcription: {transcription}")
