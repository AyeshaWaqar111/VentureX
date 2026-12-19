"""Load settings from the project .env file and locate the local databases."""

from pathlib import Path
import os

from dotenv import load_dotenv

# Use the project folder even when the app starts from a different working directory.
ROOT = Path(__file__).resolve().parents[1]
# Keep any settings already supplied by the shell.
load_dotenv(ROOT / ".env", override=False)
DATA_DIR = Path(os.getenv("VENTUREX_DATA_DIR") or ROOT / ".venturex")


def model_names() -> tuple[str, str]:
    """Return the primary and backup model routes for the selected provider."""
    backend = os.getenv("LLM_BACKEND", "groq").lower().strip()
    if backend == "omniroute":
        primary = "omniroute:" + os.getenv("OMNIROUTE_MODEL", "cx/gpt-5.6-terra").strip()
        fallback = "omniroute:groq/openai/gpt-oss-20b"
    elif backend == "groq":
        primary = "groq:" + os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        fallback = "groq:llama-3.3-70b-versatile"
    elif backend == "openai":
        primary = "openai:" + os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        fallback = "openai:gpt-4.1"
    else:
        raise ValueError("Choose omniroute, groq or openai for LLM_BACKEND.")
    custom_fallback = os.getenv("FALLBACK_MODEL", "").strip()
    if custom_fallback:
        fallback = custom_fallback
    return primary, fallback
