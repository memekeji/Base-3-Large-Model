"""
FastAPI server factory - OpenAI compatible video generation API
"""
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time, logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("video_model")

def create_app():
    app = FastAPI(title="Video Generation API", description="Ternary video foundation model - OpenAI API", version="1.0.0", docs_url="/docs", redoc_url="/redoc")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(round(process_time, 3))
        return response

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Error: {exc}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": {"message": str(exc), "type": "internal_error", "code": 500}})

    from .routes import router
    app.include_router(router)

    @app.on_event("startup")
    async def startup_event():
        logger.info("Video generation API starting...")

    @app.on_event("shutdown")
    async def shutdown_event():
        logger.info("Video generation API shutting down")

    return app
