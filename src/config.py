import os
from pydantic import BaseSettings
from typing import List, Optional, Dict, Any

class Settings(BaseSettings):
    """Application configuration settings loaded from environment variables."""
    
    # API settings
    API_TITLE: str = "Resolve AI API"
    API_DESCRIPTION: str = "Enterprise-grade AI-powered customer support platform"
    API_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = False
    
    # Security settings
    API_KEY_NAME: str = "X-API-Key"
    API_KEYS: List[str] = ["test_key"]  # Replace with secure keys in production
    SECRET_KEY: str = "supersecretkey"  # Used for token encryption
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours
    
    # CORS settings
    CORS_ORIGINS: List[str] = ["*"]  # Restrict in production
    
    # Database settings
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/resolve_ai"
    
    # Redis settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: Optional[str] = None
    
    # NLP settings
    SPACY_MODEL: str = "en_core_web_lg"
    LOWERCASE_TEXT: bool = True
    REMOVE_SPECIAL_CHARS: bool = False
    
    # Intent classification settings
    INTENT_MODEL: str = "distilbert-base-uncased-finetuned-sst-2-english"
    
    # Sentiment analysis settings
    SENTIMENT_MODEL: str = "cardiffnlp/twitter-roberta-base-sentiment"
    
    # Vector database settings
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-west1-gcp")
    PINECONE_INDEX: str = os.getenv("PINECONE_INDEX", "resolve-ai")
    PINECONE_NAMESPACE: str = os.getenv("PINECONE_NAMESPACE", "support-docs")
    
    # OpenAI settings
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_MODEL: str = "text-embedding-ada-002"
    LLM_MODEL: str = "gpt-4"
    LLM_TEMPERATURE: float = 0.2
    
    # Monitoring settings
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9090
    LOG_LEVEL: str = "INFO"
    
    # Feature flags
    ENABLE_SENTIMENT_ANALYSIS: bool = True
    ENABLE_INTENT_CLASSIFICATION: bool = True
    ENABLE_RAG: bool = True
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

# Create settings instance
settings = Settings()

# Environment-specific configurations
if os.getenv("ENVIRONMENT") == "production":
    settings.DEBUG = False
    settings.CORS_ORIGINS = [
        "https://app.example.com",
        "https://admin.example.com"
    ]
elif os.getenv("ENVIRONMENT") == "staging":
    settings.DEBUG = True
    settings.CORS_ORIGINS = [
        "https://staging.example.com",
        "http://localhost:3000"
    ]
else:  # development
    settings.DEBUG = True
