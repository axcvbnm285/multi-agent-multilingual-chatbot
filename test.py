import whisper

model = whisper.load_model("tiny")  
result = model.transcribe("tts_test.wav")

print("Detected language:", result["language"])
print("Text:", result["text"])

