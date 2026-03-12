from TTS.api import TTS

tts = TTS(
    model_name="tts_models/multilingual/multi-dataset/xtts_v2",
    gpu=False
)

text = "你好，这是一个文本转语音测试。"
language = "zh"

# Use ANY short wav as reference voice (3–10 sec is ideal)
speaker_wav = "audio.wav"

tts.tts_to_file(
    text=text,
    file_path="tts_test.wav",
    speaker_wav=speaker_wav,   # ← REQUIRED for XTTS
    language=language
)

print("TTS audio generated: tts_test.wav")
