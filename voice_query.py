from record_voice import record_audio
from audio import asr_model


def get_voice_query():

    # Record voice
    audio_file = record_audio()

    # Transcribe
    print("\n📝 Transcribing...")

    transcription = asr_model.transcribe(audio_file)

    query = str(transcription)

    print("✅ Query:", query)

    return query


if __name__ == "__main__":
    get_voice_query()
