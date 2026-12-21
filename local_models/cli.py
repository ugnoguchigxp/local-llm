"""Start the loopback API or use its handlers directly from the CLI."""

import argparse
import asyncio
import base64
import mimetypes
import sys
from contextlib import redirect_stdout
from pathlib import Path

import httpx

from local_models import DEFAULT_PORT, MODEL_IDS
from local_models.app import create_app
from shared.auth import access_token


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-model", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    api = commands.add_parser("serve", help="Preload ASR, Miyabi TTS and Qwen3-VL in the foreground")
    api.add_argument("--only", nargs="+", choices=MODEL_IDS, help="Load only the listed model types")
    api.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Loopback port (default {DEFAULT_PORT})")

    gateway = commands.add_parser("api", help="Serve all installed models on demand")
    gateway.add_argument("--port", type=int, default=DEFAULT_PORT)
    gateway.add_argument("--idle-seconds", type=int, default=120, help="Unload unused models after this interval")
    commands.add_parser("start", help="Start the background API for this login session")
    commands.add_parser("status", help="Check whether the background API is running")
    commands.add_parser("stop", help="Stop the background API and release its models")

    asr = commands.add_parser("asr", help="Transcribe an audio file")
    asr.add_argument("audio", type=Path)
    asr.add_argument("--language", default="ja")
    asr.add_argument("--format", choices=("text", "json", "verbose_json", "srt", "vtt"), default="text")

    tts = commands.add_parser("tts", help="Write speech to a new WAV file")
    tts.add_argument("text")
    tts.add_argument("--voice", choices=("lady", "dandy", "maid"), default="lady")
    tts.add_argument("--output", "-o", required=True, type=Path)

    vlm = commands.add_parser("vlm", help="Generate a text answer with optional local images")
    vlm.add_argument("prompt")
    vlm.add_argument("--image", action="append", default=[], type=Path)
    vlm.add_argument("--max-tokens", type=int, default=512)
    return parser


def _image_part(path: Path) -> dict:
    mime = mimetypes.guess_type(path)[0]
    if mime not in {"image/png", "image/jpeg", "image/webp"}:
        raise ValueError(f"Use a PNG, JPEG or WebP image: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


async def _request(args: argparse.Namespace) -> httpx.Response:
    command = args.command
    app = create_app([command])
    model = MODEL_IDS[command]
    token = access_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", headers=headers,
    ) as client:
        if command == "asr":
            data: dict[str, str | list[str]] = {
                "model": model, "language": args.language, "response_format": args.format,
            }
            if args.format == "verbose_json":
                data["timestamp_granularities[]"] = ["segment", "word"]
            with args.audio.open("rb") as audio:
                return await client.post("/v1/audio/transcriptions", data=data, files={"file": audio})
        if command == "tts":
            return await client.post("/v1/audio/speech", json={
                "model": model, "input": args.text, "voice": args.voice, "response_format": "wav",
            })
        content = [{"type": "text", "text": args.prompt}, *map(_image_part, args.image)]
        return await client.post("/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": args.max_tokens, "temperature": 0,
        })


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command in {"start", "status", "stop"}:
            from local_models.service import manage

            manage(args.command)
            return 0
        if args.command in {"serve", "api"}:
            if not 1 <= args.port <= 65535:
                parser.error("--port must be between 1 and 65535")
            import uvicorn

            if args.command == "api":
                from local_models.gateway import create_gateway

                if args.idle_seconds < 1:
                    parser.error("--idle-seconds must be positive")
                app = create_gateway(args.idle_seconds)
            else:
                app = create_app(args.only)
            uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)
            return 0

        if args.command == "tts" and args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        with redirect_stdout(sys.stderr):
            result = asyncio.run(_request(args))
        if result.is_error:
            raise RuntimeError(f"{result.status_code} {result.text}")
        if args.command == "tts":
            with args.output.open("xb") as output:
                output.write(result.content)
            print(args.output)
        elif args.command == "vlm":
            print(result.json()["choices"][0]["message"]["content"])
        else:
            print(result.text)
        return 0
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
