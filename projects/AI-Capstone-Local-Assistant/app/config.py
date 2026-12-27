
import os
from dotenv import load_dotenv

load_dotenv()

# Ollama configuration
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:3b"
)

# Assistant configuration
APP_NAME = "Local AI Assistant"

SYSTEM_PROMPT = """
You are a helpful, intelligent AI assistant.

Your responsibilities:
1. Understand the user's questions.
2. Provide clear and accurate answers.
3. Explain complex technical concepts simply.
4. Be polite, professional and conversational.
5. Admit when you do not know something.
6. Never invent facts or claim actions you did not perform.

You are running locally using Ollama.
"""
