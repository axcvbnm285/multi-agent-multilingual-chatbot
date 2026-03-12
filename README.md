# Multilingual Emotion-Aware Voice Chatbot

A Streamlit-based voice chatbot that:

- transcribes spoken input with Whisper,
- detects the speaker's emotion with SpeechBrain,
- generates a reply in the same language with Groq + Llama,
- converts the reply back to speech with Coqui XTTS,
- orchestrates the full flow with LangGraph.

The app accepts either microphone input or an uploaded `.wav` file and returns both text and audio output.

## Features

- Multilingual speech-to-text
- Emotion detection from audio
- Emotion-aware LLM response generation
- Text-to-speech reply in the detected language
- Streamlit UI for microphone and file-upload workflows
- LangGraph pipeline that keeps each stage isolated

## Project Structure

```text
.
├── app.py                    # Streamlit UI
├── langraph_app/
│   ├── graph.py              # LangGraph orchestration
│   ├── run.py                # CLI-style graph runner
│   └── state.py              # Shared state definition
├── tools/
│   ├── stt.py                # Whisper speech-to-text
│   ├── emotion_tool.py       # SpeechBrain emotion detection
│   ├── llm_tool.py           # Groq LLM response generation
│   └── tts.py                # XTTS speech synthesis
└── requirements.txt
```

## How It Works

The pipeline runs in this order:

1. `stt_agent` converts audio to text and detects language.
2. `emotion_agent` classifies the emotion from the same audio clip.
3. `llm_agent` generates a response in the detected language and matching tone.
4. `tts_agent` synthesizes the final spoken response.

State is passed through the graph using the `ChatState` typed dictionary.

## Tech Stack

- `Streamlit` for the web UI
- `streamlit-webrtc` for microphone capture
- `openai-whisper` for transcription
- `speechbrain` for emotion recognition
- `langgraph` for multi-step orchestration
- `langchain-groq` for LLM access
- `coqui-tts` via `TTS` for multilingual speech synthesis

## Prerequisites

- Python 3.10 or 3.11 recommended
- `ffmpeg` installed and available on your `PATH`
- A `GROQ_API_KEY`

First run may download large model files for Whisper, SpeechBrain, and XTTS.

## Installation

Clone the repository and create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies listed in the repo and the runtime packages used by the code:

```bash
pip install -r requirements.txt
pip install streamlit streamlit-webrtc soundfile numpy python-dotenv langgraph TTS
```

Set your environment variable:

```bash
export GROQ_API_KEY="your_groq_api_key"
```

Optional: create a local `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

## Run The App

Start the Streamlit interface:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser.

## Run The Graph Directly

To test the pipeline without the UI:

```bash
python -m langraph_app.run
```

This uses `audio.wav` as the input file by default and prints the final state to the terminal.

## Input / Output

### Input

- Microphone audio from the browser
- Uploaded `.wav` audio file

### Output

- Detected language
- Detected emotion
- Transcribed text
- Generated assistant reply
- Synthesized response audio saved as `response.wav`

## Notes And Current Limitations

- `tools/tts.py` uses `audio.wav` as the reference speaker sample for XTTS.
- The app currently assumes `.wav` input and writes generated output to `response.wav`.
- `requirements.txt` is not exhaustive for the full Streamlit app, so the extra install command above is needed.
- The first run can be slow because several models are downloaded and initialized.
- Large downloaded model directories should not be committed to Git.

## Example Flow

1. Speak into the microphone or upload a `.wav` file.
2. Whisper transcribes the speech and detects the language.
3. SpeechBrain predicts the user's emotion.
4. Groq generates a short response in the same language and tone.
5. XTTS produces an audio reply.

## Future Improvements

- Add a complete pinned dependency list
- Support more input formats than `.wav`
- Make reference voice configurable
- Stream partial responses instead of waiting for full completion
- Add automated tests for each tool and the graph

## License

Add a license file if you plan to distribute or open-source this project broadly.
