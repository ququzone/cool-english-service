"""Runtime settings.

Every field can be overridden with an environment variable (prefix SERVICE_) or set in a
.env file.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SERVICE_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    # ---- OCR ----
    ocr_lang: str = "ch"
    ocr_min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    ocr_max_upload_mb: int = Field(default=20, gt=0)
    # OCR handles one job at a time, and one huge PDF would block every request behind it,
    # so the page count is capped.
    ocr_max_pages: int = Field(default=10, gt=0)
    ocr_max_image_pixels: int = Field(default=50_000_000, gt=0)
