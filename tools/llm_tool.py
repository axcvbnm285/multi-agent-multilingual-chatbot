from langchain.tools import tool
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5
)

@tool
def generate_response(text: str, language: str, emotion: str) -> str:
    """
    Generates a response in the same language and matching emotion.
    """
    prompt = f"""
You are a multilingual assistant.

User language: {language}
Detected emotion: {emotion}

User message:
{text}

Rules:
- Respond ONLY in {language}
- Match emotional tone
- Be helpful and concise
"""

    response = llm.invoke(prompt)
    return response.content
