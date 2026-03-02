from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore",
    )

    # Embedding API
    embedding_api_url: str = "https://your-embedding-api.example.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-multilingual-gemma2"
    embedding_dimension: int = 768

    # LLM API
    llm_api_url: str = "https://your-llm-api.example.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "rag_documents"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval
    top_k: int = 5

    # GitHub
    github_token: str = ""
    github_max_file_size: int = 1_000_000


settings = Settings()
