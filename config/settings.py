"""Application runtime settings powered by pydantic-settings.

Loads configuration from environment variables with automatic fallback
to .env file and robust defaults. Fully compatible with Python 3.12 and myenv.
"""

from typing import List, Union
from pydantic import Field, AliasChoices, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration contract for AegisGuard."""

    app_name: str = "AegisGuard Insurance Premium Underwriting API"
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, validation_alias=AliasChoices("api_port", "port"))
    api_base_url: str = "http://127.0.0.1:8000"
    model_version: str = "1.7.2"
    environment: str = "production"
    cors_origins: Union[str, List[str]] = ["*"]
    log_level: str = "INFO"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.strip() == "*":
                return ["*"]
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# Global settings instance
settings = Settings()

