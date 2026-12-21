"""Runnable OpenAPI examples for the models available on this machine."""

from local_models.catalog import (
    CHAT,
    EMBEDDINGS,
    OCR,
    RESPONSES,
    SPEECH,
    TRANSCRIBE,
    VOICES,
)

SUMMARIES = {
    CHAT: "チャット・画像認識",
    RESPONSES: "テキスト生成（Responses）",
    TRANSCRIBE: "文字起こし",
    SPEECH: "音声合成",
    VOICES: "Miyabi の声一覧",
    EMBEDDINGS: "埋め込みベクトルの生成",
    OCR: "画像内の文字と位置の抽出",
}


def example(path: str, name: str) -> dict:
    text = "日本の首都を一言で答えてください。"
    if path == CHAT:
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": 128}
    elif path == RESPONSES:
        body = {"input": text, "max_output_tokens": 512}
    elif path == SPEECH:
        body = {
            "input": "こんにちは。",
            "voice": "lady",
            "response_format": "wav",
        }
    elif path == EMBEDDINGS:
        body = {"input": ["日本の首都", "東京"]}
    return {"model": name, **body}


def request_schema(path: str, names: list[str]) -> dict:
    if path == VOICES:
        return {}
    model = {"type": "string", "enum": names, "default": names[0]}
    if path in (OCR, TRANSCRIBE):
        fields = {"model": model, "file": {"type": "string", "format": "binary"}}
        if path == TRANSCRIBE:
            fields["language"] = {"type": "string", "default": "ja"}
            fields["response_format"] = {
                "type": "string",
                "default": "json",
                "enum": ["json", "verbose_json", "text", "srt", "vtt"],
            }
        schema = {"type": "object", "required": ["model", "file"], "properties": fields}
        content = {"multipart/form-data": {"schema": schema}}
    else:
        content = {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": {"model": model},
                    "additionalProperties": True,
                },
                "examples": {name: {"value": example(path, name)} for name in names},
            }
        }
    return {"requestBody": {"required": True, "content": content}}
