"""Load a versioned prompt template from src/prompts/*.yaml."""
import yaml

import config


def load_prompt(path: str = None) -> dict:
    path = path or config.PROMPT_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
