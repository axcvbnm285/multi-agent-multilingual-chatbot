from typing import TypedDict, Optional

class ChatState(TypedDict):
    audio_path: str

    text: Optional[str]
    language: Optional[str]
    emotion: Optional[str]

    response_text: Optional[str]
    response_audio: Optional[str]
