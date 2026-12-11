"""Runtime configuration for security, CORS, upload limits, and persistence."""

import os
from pathlib import Path


def _parse_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "final_churn_model.joblib")))
DB_PATH: Path = Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "predictions.db")))

CLASSIFICATION_THRESHOLD: float = float(os.getenv("CLASSIFICATION_THRESHOLD", "0.45"))

# Security & request limits
API_KEY: str = os.getenv("API_KEY", "").strip()
ALLOWED_ORIGINS: list[str] = _parse_origins(
    os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000,http://localhost:8080",
    )
)
MAX_BATCH_ROWS: int = int(os.getenv("MAX_BATCH_ROWS", "500"))
MAX_CSV_BYTES: int = int(os.getenv("MAX_CSV_BYTES", str(2 * 1024 * 1024)))  # 2 MB
RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
DEFAULT_RETENTION_DAYS: int = int(os.getenv("RETENTION_DAYS", "90"))
