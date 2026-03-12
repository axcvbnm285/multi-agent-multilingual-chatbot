from .stt import speech_to_text
from .emotion_tool import detect_emotion
from .llm_tool import generate_response
from .tts import text_to_speech

TOOLS = [
    speech_to_text,
    detect_emotion,
    generate_response,
    text_to_speech
]
