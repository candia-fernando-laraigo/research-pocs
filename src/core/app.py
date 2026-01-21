from fastapi import FastAPI
from ..api import router as api_router


def create_app() -> FastAPI:
    app = FastAPI(title="Semantic Clustering API")
    app.include_router(api_router.router, prefix="/api")
    return app


app = create_app()
