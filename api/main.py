"""
FastAPI entry-point.

Endpoints:
  POST /run          — start a pipeline run (background task)
  GET  /status/{id}  — poll run status
  GET  /dataset/{person} — download generated dataset
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config.settings import get_settings
from pipeline.orchestrator import Pipeline
from utils.helpers import slugify
from utils.logger import get_logger, setup_logging

logger = get_logger(__name__)
settings = get_settings()

# In-memory run registry (swap for Redis/DB in production)
_runs: dict[str, dict[str, Any]] = {}


class RunRequest(BaseModel):
    person_name: str


class RunResponse(BaseModel):
    run_id: str
    person_name: str
    status: str
    message: str


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agentic Dataset Generation API",
        description="Generate persona fine-tuning datasets from public information.",
        version="0.1.0",
    )

    @app.on_event("startup")
    async def startup():
        setup_logging(log_level=settings.log_level, log_dir=settings.logs_dir)
        settings.ensure_dirs()
        logger.info("API started")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/run", response_model=RunResponse)
    async def start_run(req: RunRequest, background_tasks: BackgroundTasks):
        run_id = str(uuid.uuid4())[:8]
        _runs[run_id] = {"status": "queued", "person_name": req.person_name}

        async def _execute():
            _runs[run_id]["status"] = "running"
            try:
                pipeline = Pipeline()
                result = await pipeline.run(req.person_name)
                _runs[run_id]["status"] = "done"
                _runs[run_id]["stats"] = result.get("stats", {})
            except Exception as e:
                logger.exception(f"Pipeline failed for run {run_id}: {e}")
                _runs[run_id]["status"] = "error"
                _runs[run_id]["error"] = str(e)

        background_tasks.add_task(_execute)

        return RunResponse(
            run_id=run_id,
            person_name=req.person_name,
            status="queued",
            message=f"Pipeline queued. Poll /status/{run_id} for progress.",
        )

    @app.get("/status/{run_id}")
    async def get_status(run_id: str):
        if run_id not in _runs:
            raise HTTPException(status_code=404, detail="Run not found")
        return _runs[run_id]

    @app.get("/dataset/{person_name}")
    async def get_dataset(person_name: str):
        slug = slugify(person_name)
        path = settings.datasets_dir / f"{slug}_qa_dataset.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Dataset not found — run the pipeline first")
        return FileResponse(path, media_type="application/json", filename=path.name)

    @app.get("/sft/{person_name}")
    async def get_sft_dataset(person_name: str):
        slug = slugify(person_name)
        path = settings.datasets_dir / f"{slug}_sft_dataset.jsonl"
        if not path.exists():
            raise HTTPException(status_code=404, detail="SFT dataset not found")
        return FileResponse(path, media_type="application/json", filename=path.name)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
