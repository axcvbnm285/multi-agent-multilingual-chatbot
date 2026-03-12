from langgraph.graph import StateGraph, END
from langraph_app.state import ChatState
from dotenv import load_dotenv

load_dotenv()

from tools.stt import speech_to_text
from tools.emotion_tool import detect_emotion
from tools.llm_tool import generate_response
from tools.tts import text_to_speech


def stt_agent(state: ChatState) -> ChatState:
    result = speech_to_text.invoke(
        {"audio_path": state["audio_path"]}
    )
    state["text"] = result["text"]
    state["language"] = result["language"]
    return state


def emotion_agent(state: ChatState) -> ChatState:
    # Emotion tool already returns a STRING
    state["emotion"] = detect_emotion.invoke(
        {"audio_path": state["audio_path"]}
    )
    return state


def llm_agent(state: ChatState) -> ChatState:
    state["response_text"] = generate_response.invoke(
        {
            "text": state["text"],
            "language": state["language"],
            "emotion": state["emotion"],
        }
    )
    return state


def tts_agent(state: ChatState) -> ChatState:
    state["response_audio"] = text_to_speech.invoke(
        {
            "text": state["response_text"],
            "language": state["language"],
        }
    )
    return state


def build_graph():
    graph = StateGraph(ChatState)

    graph.add_node("stt_agent", stt_agent)
    graph.add_node("emotion_agent", emotion_agent)
    graph.add_node("llm_agent", llm_agent)
    graph.add_node("tts_agent", tts_agent)

    graph.set_entry_point("stt_agent")

    graph.add_edge("stt_agent", "emotion_agent")
    graph.add_edge("emotion_agent", "llm_agent")
    graph.add_edge("llm_agent", "tts_agent")
    graph.add_edge("tts_agent", END)

    return graph.compile()
