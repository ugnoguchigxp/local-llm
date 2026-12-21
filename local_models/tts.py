"""Run the bundled Miyabi Provider with the native speech.cpp worker."""

import asyncio
import os
import sys

from local_models import LARM_BUNDLE, RUNTIME_ROOT


def create_tts_app():
    root = LARM_BUNDLE / "TTS"
    executable = RUNTIME_ROOT / "speech-0.20.0/speech"
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(f"Miyabi's Mac worker is missing at {executable}")

    provider_dir = str(root / "provider/apps/miyabi-tts")
    sys.path.insert(0, provider_dir)
    try:
        from miyabi_provider import create_app
        from miyabi_worker import (
            GGUF_NAME, MODEL_SHA256, NATIVE_RATE, VOICES, Worker, WorkerError, checked, load_readings,
        )
    finally:
        sys.path.remove(provider_dir)

    def arguments():
        model = checked(root / "models/miyabi-full-q8_0.gguf", MODEL_SHA256)
        args = [str(executable), "worker", model, "--device", "MTL0", "--threads", "8"]
        for name, preset in VOICES.items():
            voice = checked(root / "avatars/references" / preset["reference"], preset["sha256"])
            args.extend(("--add-voice", f"{name}={voice}"))
        return args

    class MacWorker(Worker):
        async def start(self):
            await self.stop()
            self.readings = load_readings(root)
            args = await asyncio.to_thread(arguments)
            self.process = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                limit=2 * 1024**2,
                env={**os.environ, "SPEECH_NO_UPDATE_CHECK": "1", "IRODORI_MF_FUSE": "1",
                     "IRODORI_MF_FIRST": "8", "IRODORI_MF_BLOCK": "0", "IRODORI_MF_DEBUG_MASK": "0"},
            )
            ready = await asyncio.wait_for(self.read(), 60)
            model = ready.get("model", {})
            if (ready.get("type") != "ready" or ready.get("protocol") != 4
                    or model.get("name") != GGUF_NAME or model.get("sample_rate") != NATIVE_RATE
                    or model.get("weight_type") != "Q8_0"
                    or {voice["name"] for voice in model.get("voices", [])} != {"none", *VOICES}):
                raise WorkerError("Unexpected Miyabi worker protocol, model, or voices")
            self.ready = True

    return create_app(MacWorker)
