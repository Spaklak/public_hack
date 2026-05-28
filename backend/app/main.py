from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import actions as actions_api
from app.api import agent as agent_api
from app.api import ai as ai_api
from app.api import datasets as datasets_api
from app.api import health as health_api


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(title="DataForge AI — Mode B Demo", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_api.router, prefix="/api/v1")
    app.include_router(datasets_api.upload_router, prefix="/api/v1")
    app.include_router(datasets_api.router, prefix="/api/v1")
    app.include_router(actions_api.router, prefix="/api/v1")
    app.include_router(ai_api.router, prefix="/api/v1")
    app.include_router(agent_api.router, prefix="/api/v1")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
