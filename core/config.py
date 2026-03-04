from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    hf_model_name: str = Field(
        # Smaller, CPU-friendlier default; can be overridden in .env
        "Qwen/Qwen2.5-1.5B-Instruct",
        alias="HF_MODEL_NAME",
    )
    # Smaller default for CPU-only environments; can be increased in .env
    hf_max_new_tokens: int = Field(256, alias="HF_MAX_NEW_TOKENS")
    hf_device: str = Field("cpu", alias="HF_DEVICE")

    embedding_model_name: str = Field(
        "BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL_NAME"
    )

    index_dir: Path = Field(Path("./data/indexes"), alias="INDEX_DIR")
    metadata_db_path: Path = Field(
        Path("./data/metadata.sqlite"), alias="METADATA_DB_PATH"
    )

    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # Smaller chunks for faster CPU inference and less context size
    chunk_size_chars: int = 1400
    chunk_overlap_chars: int = 200

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings: Optional[Settings] = None


def get_settings() -> Settings:
    global settings
    if settings is None:
        settings = Settings()  # type: ignore[call-arg]
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        settings.metadata_db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings

