from langraph_app.graph import build_graph


if __name__ == "__main__":
    graph = build_graph()

    initial_state = {
        "audio_path": "audio.wav",

        "text": None,
        "language": None,
        "emotion": None,

        "response_text": None,
        "response_audio": None
    }

    print("\n🚀 Running LangGraph multi-agent chatbot...\n")

    final_state = graph.invoke(initial_state)

    print("Language :", final_state["language"])
    print("User Text:", final_state["text"])
    print("Emotion  :", final_state["emotion"])
    print("Response :", final_state["response_text"])
    print("Audio    :", final_state["response_audio"])
