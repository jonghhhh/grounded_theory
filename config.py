"""
Grounded Theory Framework - Configuration
"""
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Auto-load .env if present (search current dir and parent dirs)
def _load_dotenv():
    for d in [Path.cwd(), Path.cwd().parent, Path(__file__).parent, Path(__file__).parent.parent]:
        env_file = d / ".env"
        if env_file.exists():
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break

_load_dotenv()


@dataclass
class GTConfig:
    # --- Input ---
    input_file: str = ""
    text_fields: list[str] = field(default_factory=lambda: ["text"])
    id_field: str = "id"
    metadata_fields: list[str] = field(default_factory=list)
    group_field: str | None = None

    # --- LLM API (Gemini default, OpenAI-compatible also supported) ---
    api_base_url: str = "https://generativelanguage.googleapis.com"
    api_key: str = ""
    model: str = "gemini-2.5-flash"
    temperature: float = 0.2
    max_tokens: int = 4096

    # --- Output ---
    output_dir: str = "./gt_output"

    # --- Open Coding ---
    categories: list[str] = field(default_factory=list)
    open_coding_prompt: str | None = None
    min_text_length: int = 50
    batch_sleep: float = 0.5

    # --- Axial Coding ---
    min_frequency: int = 2
    max_evidences_per_code: int = 5

    # --- Selective Coding ---
    selective_coding_prompt: str | None = None
    max_prompt_chars: int = 100_000

    def __post_init__(self):
        if not self.api_key:
            self.api_key = os.getenv("GEMINI_API_KEY", os.getenv("GT_API_KEY", os.getenv("OPENAI_API_KEY", "")))

    def validate(self, stage: str = "all"):
        errors = []
        if stage in ("open", "all") and not self.input_file:
            errors.append("input_file is required")
        if stage in ("open", "selective", "all") and not self.api_key:
            errors.append("api_key is required (set GT_API_KEY or OPENAI_API_KEY env var)")
        if errors:
            raise ValueError("Config errors:\n  " + "\n  ".join(errors))

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "GTConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_args(cls, args) -> "GTConfig":
        """Build config from argparse namespace, optionally loading a config file first."""
        if hasattr(args, "config") and args.config:
            cfg = cls.load(args.config)
        else:
            cfg = cls()
        # CLI overrides
        for key in cls.__dataclass_fields__:
            val = getattr(args, key, None)
            if val is not None:
                if key == "text_fields" and isinstance(val, str):
                    val = [v.strip() for v in val.split(",")]
                if key == "metadata_fields" and isinstance(val, str):
                    val = [v.strip() for v in val.split(",")]
                if key == "categories" and isinstance(val, str):
                    val = [v.strip() for v in val.split(",")]
                setattr(cfg, key, val)
        return cfg
