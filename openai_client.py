from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
from openai import OpenAI


class OpenAIClient:
    def __init__(self, api_key: str, model: str, embedding_model: str):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        self.client = OpenAI(api_key=api_key, timeout=60.0)
        self.model = model
        self.embedding_model = embedding_model
        self.usage_events: list[dict[str, Any]] = []

    def embed_texts(self, texts: list[str], batch_size: int = 128, label: str = "texts") -> np.ndarray:
        vectors: list[list[float]] = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        for start in range(0, len(texts), batch_size):
            batch_number = start // batch_size + 1
            print(f"embedding {label}: batch {batch_number}/{total_batches}", file=sys.stderr, flush=True)
            batch = [text if text.strip() else "情報なし" for text in texts[start : start + batch_size]]
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch,
            )
            vectors.extend(item.embedding for item in response.data)
            usage = getattr(response, "usage", None)
            self.usage_events.append({
                "kind": "embedding",
                "label": label,
                "model": self.embedding_model,
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": 0,
                "total_tokens": getattr(usage, "total_tokens", None),
            })
        return np.asarray(vectors, dtype=np.float32)

    def structured_json(self, system_prompt: str, user_prompt: str, schema_name: str, schema: dict[str, Any]) -> dict[str, Any]:
        print(f"calling LLM: {schema_name}", file=sys.stderr, flush=True)
        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        usage = getattr(response, "usage", None)
        self.usage_events.append({
            "kind": "structured_output",
            "schema": schema_name,
            "model": self.model,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        })
        print(f"finished LLM: {schema_name}", file=sys.stderr, flush=True)
        return json.loads(response.output_text)
