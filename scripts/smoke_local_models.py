"""Exercise installed models using the gateway's OpenAPI examples and synthetic files."""

import argparse
import base64
import io
import math
import os
import time

import httpx
from PIL import Image, ImageDraw, ImageFont


def fixture() -> bytes:
    image = Image.new("RGB", (512, 152), "white")
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 76)
    ImageDraw.Draw(image).text((26, 22), "TEST 1234", font=font, fill="black")
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def check(client):
    paths = client.get("/openapi.json").raise_for_status().json()["paths"]
    models = client.get("/v1/models").raise_for_status().json()["data"]
    image = fixture()
    seen = set()
    wav = None
    # Synthesize first so that the ASR test uses a fresh local WAV.
    for row in sorted(models, key=lambda m: "/v1/audio/speech" not in m["endpoints"]):
        name = row["id"]
        for endpoint in row["endpoints"]:
            started = time.monotonic()
            if endpoint == "/v1/audio/voices":
                assert client.get(endpoint).raise_for_status().json()["voices"]
                continue
            if endpoint == "/v1/ocr":
                response = client.post(
                    endpoint, data={"model": name}, files={"file": ("test.png", image)}
                )
                assert "1234" in response.raise_for_status().json()["text"]
            elif endpoint == "/v1/audio/transcriptions":
                if wav is None:
                    raise RuntimeError("The ASR smoke check requires an installed TTS model")
                response = client.post(
                    endpoint,
                    files={"file": ("test.wav", wav)},
                    data={
                        "model": name,
                        "language": "ja",
                        "response_format": "verbose_json",
                        "timestamp_granularities[]": "word",
                    },
                )
                assert response.raise_for_status().json()["words"]
            else:
                content = paths[endpoint]["post"]["requestBody"]["content"]["application/json"]
                body = content["examples"][name]["value"]
                if endpoint == "/v1/chat/completions" and name.startswith("qwen3-vl"):
                    url = "data:image/png;base64," + base64.b64encode(image).decode()
                    body["messages"][0]["content"] = [
                        {"type": "text", "text": "Read the text in the image."},
                        {"type": "image_url", "image_url": {"url": url}},
                    ]
                response = client.post(endpoint, json=body).raise_for_status()
                if endpoint == "/v1/audio/speech":
                    assert response.content.startswith(b"RIFF") and len(response.content) > 44
                    wav = wav or response.content
                else:
                    result = response.json()
                    assert result["model"] == name
                    if endpoint == "/v1/chat/completions":
                        message = result["choices"][0]["message"]
                        assert message.get("content") or message.get("tool_calls")
                        if name.startswith("qwen3-vl"):
                            assert "1234" in message["content"]
                    elif endpoint == "/v1/responses":
                        assert result["output_text"]
                    elif endpoint == "/v1/embeddings":
                        vectors = [entry["embedding"] for entry in result["data"]]
                        assert len(vectors) == len(body["input"])
                        assert all(abs(math.hypot(*v) - 1) < 1e-4 for v in vectors)
                        assert all(len(v) == 768 for v in vectors)
            seen.add(name)
            print(f"OK {name} {endpoint} ({time.monotonic() - started:.1f}s)", flush=True)
    assert models and len(seen) == len(models)
    print(f"Passed for {len(seen)} models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=44600)
    args = parser.parse_args()
    token = os.getenv("LOCAL_LLM_ACCESS_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", headers=headers, timeout=600, trust_env=False
    ) as client:
        check(client)
