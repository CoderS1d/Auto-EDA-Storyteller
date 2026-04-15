"""Global configuration. Values can be overridden via environment variables."""
import os

from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "llama3")
OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "./outputs")
MAX_ROWS_DISPLAY: int = int(os.getenv("MAX_ROWS_DISPLAY", "10000"))
