"""One model per worker, using its own virtual environment and a private Unix socket."""

import os
import sys

import uvicorn

from local_models import MODEL_IDS
from local_models.catalog import OCR_MODELS, RURI


def create_worker(name: str):
    if name in OCR_MODELS:
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        from local_models.ocr import create_app

        return create_app(name)
    if name == RURI:
        from local_models.search import create_app

        return create_app()
    from local_models.app import create_app

    kind = next(key for key, value in MODEL_IDS.items() if value == name)
    return create_app([kind])


if __name__ == "__main__":
    uvicorn.run(create_worker(sys.argv[1]), uds=sys.argv[2], access_log=False)
