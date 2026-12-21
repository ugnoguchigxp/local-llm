"""Local Ruri 310M embeddings. Use the checkpoint's masked mean and L2 normalization."""

import base64
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from local_models.catalog import EMBEDDINGS, RURI, RURI_PATH

Text = Annotated[str, StringConstraints(min_length=1, max_length=32768)]


class Embeddings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    input: Text | Annotated[list[Text], Field(min_length=1, max_length=128)]
    encoding_format: Literal["float", "base64"] = "float"
    user: str | None = None


def create_app() -> FastAPI:
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(RURI_PATH, local_files_only=True)
    model = AutoModel.from_pretrained(RURI_PATH, local_files_only=True).eval()
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ready": True}

    @torch.inference_mode()
    def infer(texts: list[str]):
        results = []
        tokens = 0
        for start in range(0, len(texts), 8):
            inputs = tokenizer(
                texts[start : start + 8],
                padding=True,
                max_length=512,
                truncation=True,
                return_tensors="pt",
            )
            mask = inputs["attention_mask"]
            tokens += int(mask.sum())
            output = model(**inputs)
            summed = (output.last_hidden_state * mask.unsqueeze(-1)).sum(dim=1)
            results.extend(torch.nn.functional.normalize(summed, dim=1))
        return results, tokens

    @app.post(EMBEDDINGS)
    def embeddings(request: Embeddings):
        if request.model != RURI:
            raise HTTPException(400, "Wrong embedding model")
        texts = [request.input] if isinstance(request.input, str) else request.input
        vectors, count = infer(texts)
        data = []
        for index, vector in enumerate(vectors):
            if request.encoding_format == "base64":
                value = base64.b64encode(vector.numpy().astype("<f4").tobytes()).decode("ascii")
            else:
                value = vector.tolist()
            data.append({"object": "embedding", "index": index, "embedding": value})
        return {
            "object": "list",
            "model": RURI,
            "data": data,
            "usage": {"prompt_tokens": count, "total_tokens": count},
        }

    return app
