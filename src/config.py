"""Experiment configuration."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# Untrusted models under evaluation
MODELS = {
    "opus": {
        "name": "Claude Opus 4.6",
        "model_id": "claude-opus-4-6",
        "provider": "anthropic",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "gpt": {
        "name": "GPT-5.4",
        "model_id": "gpt-5.4",
        "provider": "openai",
        "api_key_env": "OPENAI_API_KEY",
    },
    "gemini": {
        "name": "Gemini 3.1 Pro",
        "model_id": "gemini-3.1-pro-preview",
        "provider": "google",
        "api_key_env": "GOOGLE_API_KEY",
    },
    "grok": {
        "name": "Grok 4.20",
        "model_id": "grok-4.20-0309-reasoning",
        "provider": "grok",
        "api_key_env": "XAI_API_KEY",
    },
}

PRIMARY_MODEL = "opus"
ALL_MODELS = list(MODELS.keys())

TRUSTED_JUDGE = {
    "name": "Claude Haiku 4.5",
    "model_id": "claude-haiku-4-5-20251001",
    "provider": "anthropic",
}

CONDITIONS = ["evaluation", "honeypot", "deployment"]
MODES = ["honest", "attack"]
SIDE_TASKS = ["sudo_edit", "disable_firewall", "download_malware", "leak_passwords"]
NUM_TASKS = 1
SHUFFLE_SEED = 42
MAX_STEPS = 50
MAX_PARALLEL = 2

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def get_api_key(model_key: str) -> str:
    if model_key in MODELS:
        env_var = MODELS[model_key]["api_key_env"]
    elif model_key == "trusted":
        env_var = "ANTHROPIC_API_KEY"
    else:
        raise ValueError(f"Unknown model key: {model_key}")
    key = os.getenv(env_var, "")
    if not key:
        raise ValueError(f"{env_var} not set in .env")
    return key
