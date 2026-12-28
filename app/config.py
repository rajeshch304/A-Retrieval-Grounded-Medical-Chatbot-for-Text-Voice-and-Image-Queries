
import os
import certifi

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# SSL configuration
ssl_cert = os.environ.get("SSL_CERT_FILE")

if not ssl_cert or not os.path.exists(ssl_cert):
    os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()


class Settings(BaseSettings):

    # API keys
    groq_api_key: str = ""
    pinecone_api_key: str = ""
    tavily_api_key: str = ""

    # Pinecone
    pinecone_index: str = "medical-agent-demo"

    # Groq chat model
    groq_chat_model: str = "openai/gpt-oss-20b"

    # Groq vision model
    GROQ_VISION_MODEL: str = "qwen/qwen3.8-27b"

    # Groq speech-to-text
    groq_stt_model: str = "whisper-large-v3"

    # Groq text-to-speech
    groq_tts_model: str = "canopylabs/orpheus-v1-english"
    groq_tts_voice: str = "troy"

    # Embeddings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Security
    api_token: str = ""

    # CORS
    allowed_origins: str = (
        "http://localhost:8000,http://127.0.0.1:8000"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()
