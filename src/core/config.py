from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: SecretStr | None = Field(default=None, description="OpenAI API key")
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="Default OpenAI model to use for representation",
    )
    embed_model: str = Field(
        default="paraphrase-multilingual-MiniLM-L12-v2",
        description="Default embedding model to use for semantic clustering",
    )

    # Service
    host: str = Field(default="127.0.0.1", description="API host")
    port: int = Field(default=8000, description="API port")

    model_config = SettingsConfigDict(env_prefix="SC_")

    def openai_api_key_value(self) -> str | None:
        if self.openai_api_key:
            return self.openai_api_key.get_secret_value()
        return None


settings = Settings()
