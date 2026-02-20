from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    # API Auth
    api_key: str = "dev-test-key-123"

    # Agent Selection
    agent_similarity_threshold: float = 0.4
    default_top_n_agents: int = 3
    message_history_window: int = 20

    # Database
    database_url: str = "sqlite+aiosqlite:///./data/prototype.db"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
