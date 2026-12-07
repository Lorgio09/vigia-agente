"""Cliente minimo del LLM local (Ollama) que devuelve JSON validable.

El agente no le pide al LLM texto libre: le pide un objeto JSON que cumpla
un esquema (parametro `format` de Ollama). Asi el codigo puede comprobar la
decision del LLM antes de ejecutarla, en vez de interpretar frases.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# La primera llamada carga el modelo en memoria (unos segundos); 120 s cubre
# ese arranque en la laptop sin dejar la solicitud colgada para siempre.
LLM_TIMEOUT_S = 120.0


class LLMError(Exception):
    """El LLM no respondio o su respuesta no es JSON.

    Attributes:
        raw: texto que devolvio el LLM; vacio si ni siquiera respondio. El
            agente lo usa para decidir si vale la pena reintentar.
    """

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


class ChatModel(Protocol):
    """Lo unico que el agente necesita de un LLM.

    Los tests usan un LLM falso con este mismo metodo, asi se prueba el
    flujo del agente sin depender de Ollama ni de lo que el modelo conteste.
    """

    def chat_json(self, messages: list[dict], schema: dict) -> tuple[str, Any]:
        """Envia la conversacion y devuelve (texto crudo, JSON decodificado)."""
        ...


class OllamaChat:
    """Llama a /api/chat de Ollama pidiendo una salida con esquema JSON."""

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_URL,
                 client: httpx.Client | None = None) -> None:
        """Prepara el cliente HTTP.

        Args:
            model: nombre del modelo en Ollama.
            base_url: URL del servidor de Ollama.
            client: cliente httpx ya creado (para tests).
        """
        self.model = model
        self.client = client or httpx.Client(base_url=base_url, timeout=LLM_TIMEOUT_S)

    def chat_json(self, messages: list[dict], schema: dict) -> tuple[str, Any]:
        """Pide al LLM una respuesta que cumpla `schema`.

        Temperatura 0 y semilla fija: la misma entrada da la misma salida, lo
        que hace reproducibles los casos de prueba del informe.

        Args:
            messages: conversacion en formato de Ollama (role, content).
            schema: JSON Schema que debe cumplir la respuesta.

        Returns:
            El texto crudo del LLM (va al registro) y el JSON decodificado.

        Raises:
            LLMError: si Ollama no responde o el texto no es JSON.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "options": {"temperature": 0, "seed": 42},
        }
        try:
            response = self.client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"No pude comunicarme con el LLM local (Ollama): {exc}") from exc
        raw = response.json().get("message", {}).get("content", "")
        try:
            return raw, json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"El LLM no devolvio JSON valido: {raw[:200]}", raw=raw) from exc
