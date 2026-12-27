from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4o-mini", env="OPENAI_MODEL")
    openai_embedding_model: str = Field("text-embedding-3-small", env="OPENAI_EMBEDDING_MODEL")

    # WhatsApp Business API
    whatsapp_token: str = Field(..., env="WHATSAPP_TOKEN")
    whatsapp_phone_number_id: str = Field(..., env="WHATSAPP_PHONE_NUMBER_ID")
    whatsapp_verify_token: str = Field(..., env="WHATSAPP_VERIFY_TOKEN")
    whatsapp_api_url: str = "https://graph.facebook.com/v19.0"
    admin_phone_number: str = Field(..., env="ADMIN_PHONE_NUMBER")

    # Qdrant
    qdrant_host: str = Field("localhost", env="QDRANT_HOST")
    qdrant_port: int = Field(6333, env="QDRANT_PORT")
    qdrant_kb_collection: str = "knowledge_base"
    qdrant_style_collection: str = "style_memory"

    # n8n
    n8n_base_url: str = Field("http://n8n:5678", env="N8N_BASE_URL")
    n8n_webhook_url: str = Field("http://n8n:5678/webhook/whatsapp", env="N8N_WEBHOOK_URL")

    # Google Calendar
    google_calendar_credentials: str = Field(
        "./data/google_credentials.json", env="GOOGLE_CALENDAR_CREDENTIALS"
    )
    google_calendar_token: str = Field(
        "./data/google_token.json", env="GOOGLE_CALENDAR_TOKEN"
    )
    google_calendar_id: str = Field("primary", env="GOOGLE_CALENDAR_ID")

    # Pipeline settings
    timezone: str = Field("UTC", env="TIMEZONE")
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.3
    style_top_k: int = 3
    memory_max_turns: int = 5

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
