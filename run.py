from voice_reasoning_pipeline import VoiceSafetyReasoningPipeline

pipeline = VoiceSafetyReasoningPipeline()

audio_file = "user_query.wav"

result = pipeline.run(audio_file)

print(result)
