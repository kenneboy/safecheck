"""SafeCheck CUNY API.  Run from repo root:  uvicorn backend.main:app --port 8000
No message text is logged or stored. No CORS is enabled: the page is served by this same app."""
import os

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import engine
from .ml_module import MLModule

app = FastAPI(title="SafeCheck CUNY", version="0.2.0", docs_url="/api/docs")
ML = MLModule()
STATIC = os.path.join(os.path.dirname(__file__), "static", "index.html")


class AnalyzeIn(BaseModel):
    message: str = Field("", max_length=20000)
    sender: str = Field("", max_length=320)
    url: str = Field("", max_length=2048)
    call_mode: bool = False


class MLIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=20000)


@app.get("/api/v1/health")
def health():
    return dict(service="safecheck", status="ok", policy_version=engine.POLICY, ml_model="available" if ML.available else "unavailable")


@app.post("/api/v1/analyze")
def analyze(body: AnalyzeIn):
    if not (body.message.strip() or body.url.strip() or body.sender.strip()):
        return JSONResponse(status_code=422, content=dict(error="Provide a message, a link, or a sender."))
    return engine.analyze(body.message, body.sender, body.url, body.call_mode, ml=ML)


@app.post("/api/v1/ml-signal")
def ml_signal(body: MLIn):
    return ML.score(body.message)


@app.get("/api/v1/model-info")
def model_info():
    return ML.info()


@app.get("/")
def index():
    return FileResponse(STATIC, headers={"Cache-Control": "no-store"})
