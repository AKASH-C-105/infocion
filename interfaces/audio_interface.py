from something import asr_model
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write


def record_audio(filename="user_query.wav", duration=5, samplerate=16000):

    print("\n🎤 Recording... Speak now")

    audio = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype=np.float32
    )

    sd.wait()

    write(filename, samplerate, audio)

    print("✅ Recording saved:", filename)

    return filename

# Only run when audio.py is executed directly
if __name__ == "__main__":
    transcription = asr_model.transcribe(record_audio)
    print(f"\n📝 Transcription: {transcription}")
