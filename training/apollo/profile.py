"""Persisted preferences for the fixed Apollo chief persona."""
from typing import Any
DEFAULT_PROFILE = {
    "assistant_name": "Apollo",
    "user_call_name": "",
    "tone": "natural, claro e direto em português brasileiro",
    "custom_instructions": "",
}
FIELD_MAP = {
    "name": ("assistant_name", 40),
    "calls": ("user_call_name", 40),
    "tone": ("tone", 120),
    "instructions": ("custom_instructions", 2000),
}
def get_profile(config: dict[str, Any]) -> dict[str, str]:
    stored = config.get("profile", {})
    return {key: str(stored.get(key, value)) for key, value in DEFAULT_PROFILE.items()}
def update_profile(config: dict[str, Any], field: str, value: str) -> dict[str, str]:
    if field not in FIELD_MAP:
        raise ValueError("Campos: name, calls, tone ou instructions.")
    key, limit = FIELD_MAP[field]
    clean = " ".join(str(value).split())
    if len(clean) > limit:
        raise ValueError(f"Limite de {limit} caracteres para {field}.")
    profile = get_profile(config)
    profile[key] = clean
    config["profile"] = profile
    return profile
