from langchain.tools import tool
from TTS.api import TTS

tts = TTS(
    model_name="tts_models/multilingual/multi-dataset/xtts_v2",
    gpu=False
)

REFERENCE_VOICE = "audio.wav"

@tool
def text_to_speech(text: str, language: str) -> str:
    """
    Converts text to speech using XTTS.
    Returns path to generated audio file.
    """
    output_path = "response.wav"

    tts.tts_to_file(
        text=text,
        file_path=output_path,
        speaker_wav=REFERENCE_VOICE,
        language=language
    )

    return output_path
