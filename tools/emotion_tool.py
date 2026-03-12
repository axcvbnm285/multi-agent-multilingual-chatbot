from langchain.tools import tool
from speechbrain.inference import foreign_class

emotion_classifier = foreign_class(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    pymodule_file="custom_interface.py",
    classname="CustomEncoderWav2vec2Classifier",
    savedir="pretrained_models/emotion"
)

EMOTION_MAP = {
    0: "neutral",
    1: "happy",
    2: "sad",
    3: "angry",
    4: "fear",
    5: "surprise",
}

@tool
def detect_emotion(audio_path: str) -> str:
    """
    Detects emotion from speech audio.
    Always returns a STRING label.
    """
    out = emotion_classifier.classify_file(audio_path)

    # Case 1: (scores, index, ['neu'])
    if isinstance(out, tuple):
        if len(out) >= 3 and isinstance(out[2], list):
            return out[2][0]
        return str(out)

    # Case 2: tensor(0)
    if hasattr(out, "item"):
        idx = int(out.item())
        return EMOTION_MAP.get(idx, "neutral")

    # Case 3: already string
    return str(out)
