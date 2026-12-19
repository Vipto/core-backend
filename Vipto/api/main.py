"""FastAPI entrypoint for the Vipto AI product image enhancement backend."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.routes.generation import router as generation_router
from config.settings import get_settings
from models.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Vipto AI Product Image Enhancement API",
        version="0.1.0",
        description=(
            "Transforms messy seller product photos into compliant studio/lifestyle ad shots "
            "using Cloudflare Workers AI with OCR text-fidelity gating and composite fallback."
        ),
        lifespan=lifespan,
    )
    app.include_router(generation_router)

    storage_dir = Path(get_settings().local_storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/storage", StaticFiles(directory=str(storage_dir)), name="storage")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

