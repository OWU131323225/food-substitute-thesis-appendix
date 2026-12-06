from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    embedding_model: str
    data_source: str
    sheet_csv_url: tuple[str, ...]
    local_csv_path: str | None
    top_k: int
    data_dir: Path
    food_all_dictionary_path: Path


def get_settings() -> Settings:
    load_dotenv()
    data_dir = Path("data")
    sheet_csv_url = tuple(
        url.strip()
        for url in (os.getenv("SHEET_CSV_URL") or "").replace("\n", ",").split(",")
        if url.strip()
    )
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        data_source=os.getenv("DATA_SOURCE", "excel_dictionary"),
        sheet_csv_url=sheet_csv_url,
        local_csv_path=os.getenv("LOCAL_CSV_PATH") or None,
        top_k=int(os.getenv("TOP_K", "3")),
        data_dir=data_dir,
        food_all_dictionary_path=Path(os.getenv("FOOD_ALL_DICTIONARY_PATH", "data/food_dictionary_tagged_all.xlsx")),
    )
