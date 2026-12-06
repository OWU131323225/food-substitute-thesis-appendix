from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .models import FoodRecord
from .openai_client import OpenAIClient


def build_profile_text(record: FoodRecord) -> str:
    return " | ".join(
        [
            f"食品名:{record.name}",
            f"味:{record.taste}",
            f"食感:{record.texture}",
            f"役割:{record.role}",
            f"香り:{record.aroma}",
            f"成分:{record.components}",
        ]
    )


def _save_jsonl(path: Path, records: list[FoodRecord]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    {
                        "row_id": record.row_id,
                        "name": record.name,
                        "taste": record.taste,
                        "texture": record.texture,
                        "role": record.role,
                        "aroma": record.aroma,
                        "components": record.components,
                        "raw": record.raw,
                    },
                    ensure_ascii=False,
                )
            )
            handle.write("\n")


def _embed_field(client: OpenAIClient, records: list[FoodRecord], field_name: str) -> np.ndarray:
    if field_name == "aroma":
        # Empty aroma must never be represented by an embedding of the food name.
        valid = [i for i, record in enumerate(records) if record.aroma.strip().lower()
                 not in {"", "不明", "unknown", "未評価", "未記載", "n/a", "null"}]
        if not valid:
            return np.zeros((len(records), 1), dtype=float)
        vectors = client.embed_texts([records[i].aroma for i in valid], label=field_name)
        result = np.zeros((len(records), vectors.shape[1]), dtype=vectors.dtype)
        result[valid] = vectors
        return result
    values = [getattr(record, field_name) or record.name for record in records]
    return client.embed_texts(values, label=field_name)


def _save_embeddings(path: Path, embeddings: np.ndarray) -> None:
    np.save(path, embeddings)
    print(f"saved {path}", file=sys.stderr, flush=True)


def build_index(records: list[FoodRecord], client: OpenAIClient, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"building index for {len(records)} foods", file=sys.stderr, flush=True)
    _save_jsonl(output_dir / "records.jsonl", records)
    print(f"saved {output_dir / 'records.jsonl'}", file=sys.stderr, flush=True)

    texture_embeddings = _embed_field(client, records, "texture")
    _save_embeddings(output_dir / "embeddings_texture.npy", texture_embeddings)
    taste_embeddings = _embed_field(client, records, "taste")
    _save_embeddings(output_dir / "embeddings_taste.npy", taste_embeddings)
    role_embeddings = _embed_field(client, records, "role")
    _save_embeddings(output_dir / "embeddings_role.npy", role_embeddings)
    components_embeddings = _embed_field(client, records, "components")
    _save_embeddings(output_dir / "embeddings_components.npy", components_embeddings)
    aroma_embeddings = _embed_field(client, records, "aroma")
    _save_embeddings(output_dir / "embeddings_aroma.npy", aroma_embeddings)
    profile_embeddings = client.embed_texts([build_profile_text(record) for record in records], label="profile")
    _save_embeddings(output_dir / "embeddings_profile.npy", profile_embeddings)

    manifest = {
        "count": len(records),
        "files": [
            "records.jsonl",
            "embeddings_texture.npy",
            "embeddings_taste.npy",
            "embeddings_role.npy",
            "embeddings_components.npy",
            "embeddings_aroma.npy",
            "embeddings_profile.npy",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {output_dir / 'manifest.json'}", file=sys.stderr, flush=True)


def load_index(index_dir: Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    records: list[dict] = []
    with (index_dir / "records.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            records.append(record)

    aroma_path = index_dir / "embeddings_aroma.npy"

    embeddings = {
        "texture": np.load(index_dir / "embeddings_texture.npy"),
        "taste": np.load(index_dir / "embeddings_taste.npy"),
        "role": np.load(index_dir / "embeddings_role.npy"),
        "components": np.load(index_dir / "embeddings_components.npy"),
        "profile": np.load(index_dir / "embeddings_profile.npy"),
    }
    if aroma_path.exists():
        embeddings["aroma"] = np.load(aroma_path)
    return records, embeddings
