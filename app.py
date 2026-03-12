import streamlit as st
import tempfile
import numpy as np
import soundfile as sf

from streamlit_webrtc import (
    webrtc_streamer,
    AudioProcessorBase,
    WebRtcMode,
)

from langraph_app.graph import build_graph


# -------------------------
# Streamlit Config
# -------------------------
st.set_page_config(
    page_title="Multilingual Emotion-Aware Voice Chatbot",
    layout="centered"
)

st.title("🎙️ Multilingual Emotion-Aware Voice Chatbot")
st.write(
    "Choose an input method: speak via microphone or upload an audio file. "
    "The system will respond in the same language with appropriate emotion."
)

# -------------------------
# Load LangGraph (once)
# -------------------------
@st.cache_resource
def load_graph():
    return build_graph()

graph = load_graph()


# -------------------------
# Result Display Helper
# -------------------------
def display_results(final_state):
    st.subheader("🧠 Analysis")
    st.write(f"**Language:** {final_state['language']}")
    st.write(f"**Emotion:** {final_state['emotion']}")
    st.write(f"**User Text:** {final_state['text']}")

    st.subheader("🤖 Assistant Response")
    st.write(final_state["response_text"])

    st.subheader("🔊 Spoken Response")
    st.audio(final_state["response_audio"], format="audio/wav")


# -------------------------
# Input Mode Selector
# -------------------------
input_mode = st.radio(
    "Select input method:",
    ["🎤 Microphone", "📁 Upload Audio File"]
)


# =========================================================
# 🎤 MICROPHONE MODE
# =========================================================
class AudioRecorder(AudioProcessorBase):
    def __init__(self):
        self.audio_frames = []

    def recv_audio(self, frame):
        audio = frame.to_ndarray()
        self.audio_frames.append(audio)
        return frame


if input_mode == "🎤 Microphone":
    st.markdown("### 🎤 Microphone Instructions")
    st.markdown(
        """
1. Click **Start**
2. Wait 1 second
3. Speak clearly for 2–5 seconds
4. Click **Stop & Process**
"""
    )

    ctx = webrtc_streamer(
        key="mic",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=AudioRecorder,
        media_stream_constraints={
            "audio": True,
            "video": False,
        },
    )

    if ctx.audio_processor:
        if st.button("🛑 Stop & Process"):
            frames = ctx.audio_processor.audio_frames

            if len(frames) == 0:
                st.warning("⚠️ No audio detected. Please speak and try again.")
                st.stop()

            audio_data = np.concatenate(frames, axis=0)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                sf.write(tmp.name, audio_data, 16000)
                audio_path = tmp.name

            st.audio(audio_path, format="audio/wav")

            # Run pipeline
            with st.spinner("Running multi-agent pipeline..."):
                final_state = graph.invoke({
                    "audio_path": audio_path,
                    "text": None,
                    "language": None,
                    "emotion": None,
                    "response_text": None,
                    "response_audio": None,
                })

            st.success("✅ Done!")
            display_results(final_state)


# =========================================================
# 📁 FILE UPLOAD MODE
# =========================================================
if input_mode == "📁 Upload Audio File":
    uploaded_file = st.file_uploader(
        "Upload a WAV audio file",
        type=["wav"]
    )

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.read())
            audio_path = tmp.name

        st.audio(audio_path, format="audio/wav")

        if st.button("🚀 Process Audio"):
            with st.spinner("Running multi-agent pipeline..."):
                final_state = graph.invoke({
                    "audio_path": audio_path,
                    "text": None,
                    "language": None,
                    "emotion": None,
                    "response_text": None,
                    "response_audio": None,
                })

            st.success("✅ Done!")
            display_results(final_state)
