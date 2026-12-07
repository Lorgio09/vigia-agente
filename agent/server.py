"""Servicio web del agente: lo que usa la pestana "Asistente" del frontend.

Corre aparte de la API de Vigia y la llama por HTTP, como cualquier otro
cliente. Asi el agente sigue respondiendo cuando la API se cae (caso de
prueba 5) y el codigo del proyecto base queda sin cambios.

Levantar con (la API de Vigia en el 8000 y Ollama encendidos):
    uvicorn agent.server:app --port 8001

Endpoints:
    GET  /health                          estado del servicio del agente
    POST /agent                           mensaje + video opcional -> respuesta
    GET  /agent/runs/{run_id}             registro completo de una ejecucion
    POST /agent/runs/{run_id}/decision    aprobar, corregir o rechazar
"""

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agent.agent import ReviewAgent, approve_run
from agent.llm import OllamaChat
from agent.run_log import load_run
from agent.tools import DEFAULT_API_URL, MAX_UPLOAD_BYTES, ToolError

UPLOAD_CHUNK = 1024 * 1024

app = FastAPI(
    title="Asistente de Vigía",
    description="Agente que revisa grabaciones usando la API de Vigía como herramienta.",
)

# El frontend (Vite) corre en el 5173: sin CORS el navegador bloquea las llamadas.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Responde 400 en vez de 422, igual que la API de Vigia."""
    detail = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                       for err in exc.errors())
    return JSONResponse(status_code=400, content={"detail": detail})


@lru_cache
def get_agent() -> ReviewAgent:
    """Crea el agente una sola vez. Los tests lo reemplazan por uno con un LLM falso."""
    return ReviewAgent(OllamaChat())


class DecisionRequest(BaseModel):
    """Decision humana sobre un incidente propuesto.

    `decision` es texto libre a proposito: si no es valida la rechaza
    approve_run, y asi el intento queda en el registro de la ejecucion.
    """

    decision: str = Field(..., max_length=20)
    tramos: list[dict] | None = Field(None, max_length=50)
    nota: str = Field("", max_length=500)


def _safe_name(filename: str) -> str:
    """Nombre del archivo subido sin carpetas ni caracteres raros.

    Se conserva el nombre (y su extension) porque el agente lo valida y lo
    anota en el registro; se limpia para que no pueda escribir fuera de la
    carpeta temporal.
    """
    name = re.sub(r"[^\w.\-]", "_", Path(filename).name)[-100:]
    return name or "video"


def _save_upload(file: UploadFile, folder: Path) -> str:
    """Copia el video subido a una carpeta temporal y devuelve su ruta.

    Raises:
        HTTPException: 413 si pasa de 100 MB (se corta sin terminar de copiar).
    """
    path = folder / _safe_name(file.filename or "")
    size = 0
    with path.open("wb") as out:
        while chunk := file.file.read(UPLOAD_CHUNK):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "El video pesa más de 100 MB.")
            out.write(chunk)
    return str(path)


def _public(record: dict) -> dict:
    """Lo que ve la web: todo menos los eventos, que se piden aparte."""
    return {key: value for key, value in record.items() if key != "eventos"}


@app.get("/health")
def health(agent: ReviewAgent = Depends(get_agent)) -> dict:
    """Indica que el servicio del agente responde y con que piezas trabaja."""
    return {"status": "ok", "llm": getattr(agent.llm, "model", None),
            "api_vigia": DEFAULT_API_URL}


@app.post("/agent")
def ask(mensaje: str = Form("", description="Pedido del usuario (máx. 500 caracteres)."),
        file: UploadFile | None = File(None, description="Video .mp4, .avi o .mov (opcional)."),
        agent: ReviewAgent = Depends(get_agent)) -> dict:
    """Atiende una solicitud: router, especialista y, si hace falta, pausa.

    Es una funcion sincrona: FastAPI la corre en un hilo aparte, asi los
    segundos que tarda el LLM no bloquean otras solicitudes. El mensaje
    vacio o el video con extension no valida no se rechazan aca sino en el
    agente, para que tambien queden en el registro.
    """
    with tempfile.TemporaryDirectory() as tmp:
        video_path = _save_upload(file, Path(tmp)) if file and file.filename else None
        result = agent.run(mensaje, video_path)
    # El video temporal ya se borro: en el registro solo queda su nombre y hash.
    return _public(result.to_dict())


@app.get("/agent/runs/{run_id}")
def get_run(run_id: str, agent: ReviewAgent = Depends(get_agent)) -> dict:
    """Registro completo de una ejecucion, con cada paso del agente."""
    try:
        return load_run(run_id, agent.runs_dir)
    except ToolError as exc:
        raise HTTPException(404 if exc.kind == "no_encontrado" else 400, exc.user_message)


@app.post("/agent/runs/{run_id}/decision")
def decide(run_id: str, body: DecisionRequest,
           agent: ReviewAgent = Depends(get_agent)) -> dict:
    """Aplica la decision humana: aprobar, corregir o rechazar (patron 9)."""
    try:
        return approve_run(run_id, body.decision.strip().lower(), agent.tools_factory(),
                           body.tramos, body.nota, agent.runs_dir)
    except ToolError as exc:
        raise HTTPException(404 if exc.kind == "no_encontrado" else 400, exc.user_message)
