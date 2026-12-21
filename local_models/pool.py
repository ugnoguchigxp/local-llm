"""Start isolated, local-only inference workers on first use and reclaim idle memory."""

import asyncio
import logging
import os
import tempfile
import time
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path

import httpx
from fastapi import HTTPException

from local_models.catalog import CATALOG, PROJECT

logger = logging.getLogger("uvicorn.error")


async def _stop(process):
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 8)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()


@asynccontextmanager
async def start_worker(name: str):
    env = dict(
        os.environ,
        LOCAL_LLM_REQUIRE_AUTH="false",
        DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    env.pop("LOCAL_LLM_ACCESS_TOKEN", None)
    async with AsyncExitStack() as stack:
        # Short socket paths are required on macOS. The directory is mode 0700.
        directory = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp", prefix="llm-"))
        uds = str(Path(directory) / "api.sock")
        command = [CATALOG[name].executable, "-m", "local_models.worker", name, uds]

        logger.info("Loading %s", name)
        client = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=uds),
                trust_env=False,
                base_url="http://localhost",
                timeout=httpx.Timeout(600, connect=5),
            )
        )
        process = await asyncio.create_subprocess_exec(*command, cwd=PROJECT, env=env)
        stack.push_async_callback(_stop, process)
        deadline = time.monotonic() + 180
        while process.returncode is None and time.monotonic() < deadline:
            try:
                ready = await client.get("/health", timeout=2)
                if ready.is_success and process.returncode is None:
                    break
                logger.error("%s failed readiness check: %s", name, ready.text[:500])
                raise HTTPException(503, f"{name} failed to load")
            except httpx.TransportError:
                await asyncio.sleep(0.2)
        else:
            raise HTTPException(503, f"{name} failed to start. See the model API log.")
        yield process, client
    logger.info("Released %s", name)


class Slot:
    """Keep the lock through the last streaming chunk, including on model switches."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.stack = AsyncExitStack()
        self.name = None
        self.process = None
        self.last_used = 0.0

    @property
    def loaded(self):
        if self.process is not None and self.process.returncode is None:
            return self.name
        return None

    async def close(self):
        self.name = self.process = None
        await self.stack.aclose()

    @asynccontextmanager
    async def use(self, name: str):
        async with self.lock:
            if self.loaded != name:
                await self.close()
                self.process, self.client = await self.stack.enter_async_context(start_worker(name))
                self.name = name
            try:
                yield self.client
            finally:
                self.last_used = time.monotonic()


class WorkerPool:
    def __init__(self, idle_seconds: int):
        self.idle_seconds = idle_seconds
        self.slots: dict[str, Slot] = {}

    def use(self, name: str):
        key = CATALOG[name].group or name
        if key not in self.slots:
            self.slots[key] = Slot()
        return self.slots[key].use(name)

    @property
    def loaded(self):
        return [slot.loaded for slot in self.slots.values() if slot.loaded]

    async def reap(self):
        while True:
            await asyncio.sleep(min(5, self.idle_seconds))
            for slot in list(self.slots.values()):
                if slot.lock.locked() or not slot.name:
                    continue
                async with slot.lock:
                    if time.monotonic() - slot.last_used >= self.idle_seconds:
                        await slot.close()

    @asynccontextmanager
    async def lifespan(self, app):
        task = asyncio.create_task(self.reap())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await asyncio.gather(*(slot.close() for slot in self.slots.values()))
