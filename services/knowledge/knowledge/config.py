from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/documents"
REVIEW = ROOT / "data/processed/knowledge"
PIPELINE = "KB-v3"
PROMPT = "grounded-answer-v1"
DIMENSIONS = 768


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_ignore_empty=True, extra="ignore")
    database_url: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    jwt_secret: SecretStr | None = None
    google_cloud_project: str = ""
    google_credentials_json: SecretStr | None = None  # a service account key, so .env is the only file to share
    knowledge_answer_model: str = "gemini-3.5-flash-lite"
    knowledge_embedding_model: str = "gemini-embedding-2"
    knowledge_rank_model: str = "semantic-ranker-default-005"
    knowledge_rank_threshold: float = Field(0.5, ge=0, le=1)
    knowledge_chunking: Literal["section", "clause"] = "section"
    knowledge_chunk_words: int = Field(180, ge=20, le=500)
    knowledge_overlap_words: int = Field(24, ge=0)
    knowledge_bm25_k1: float = Field(1.2, gt=0)
    knowledge_bm25_b: float = Field(0.75, ge=0, le=1)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.knowledge_overlap_words >= self.knowledge_chunk_words:
            raise ValueError("overlap must be smaller than the chunk cap")
        return self
