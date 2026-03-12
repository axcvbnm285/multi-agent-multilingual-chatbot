from langchain.tools import tool
import whisper

model = whisper.load_model("small")  # CPU-friendly

@tool
def speech_to_text(audio_path: str) -> dict:
    """
    Converts speech to text and detects language.
    Input: path to audio file (.wav)
    Output: {text, language}
    """
    result = model.transcribe(audio_path)

    return {
        "text": result["text"],
        "language": result["language"]
    }
