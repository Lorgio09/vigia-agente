"""Herramientas del agente: envuelven la API de Vigia con argumentos definidos.

El agente nunca llama a la API directamente: lo hace a traves de estas
funciones, que validan los argumentos antes de llamar, traducen los errores
HTTP a mensajes claros para el usuario y devuelven un resumen compacto que el
LLM puede leer sin perderse en el JSON completo.

Herramientas (ver docs/agente/diseno.md, seccion 3):
    analizar_video       -> POST /predict o /predict/clip
    consultar_metricas   -> GET /metrics
    listar_modos         -> GET /modes
    estado_servicio      -> GET /health
    registrar_incidente  -> logs/incidentes.jsonl, solo con aprobacion humana
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

# URL de la API de Vigia. Se cambia con la variable de entorno VIGIA_API_URL,
# por ejemplo si la API corre en otra maquina durante la demo.
DEFAULT_API_URL = os.environ.get("VIGIA_API_URL", "http://127.0.0.1:8000")

# Mismos limites que valida la API (api/main.py). Se repiten aca para
# rechazar la entrada antes de subir 100 MB y esperar el error del servidor.
ALLOWED_EXTENSIONS = (".mp4", ".avi", ".mov")
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
VALID_MODES = ("peleas", "interior", "exterior")

# Analizar un video de 2 minutos en CPU puede tardar; 120 s deja margen sin
# dejar al usuario esperando para siempre si la API se cuelga.
REQUEST_TIMEOUT_S = 120.0

# Limite de llamadas a herramientas por solicitud (diseno, seccion 4): evita
# que el LLM entre en un bucle de llamadas.
MAX_TOOL_CALLS = 3

INCIDENTS_PATH = Path("logs") / "incidentes.jsonl"


class ToolError(Exception):
    """Error de una herramienta, con un mensaje que se le puede mostrar al usuario.

    Attributes:
        kind: categoria del error, para el registro y las pruebas
            ("entrada_invalida", "servicio_no_disponible", "limite", ...).
        user_message: texto en espanol, sin detalles tecnicos.
    """

    def __init__(self, kind: str, user_message: str) -> None:
        super().__init__(user_message)
        self.kind = kind
        self.user_message = user_message


def _validate_mode(mode: str) -> str:
    """Normaliza y valida el modo de analisis.

    Raises:
        ToolError: si el modo no es peleas, interior ni exterior.
    """
    mode = (mode or "").strip().lower()
    if mode not in VALID_MODES:
        raise ToolError("entrada_invalida",
                        f"Modo no valido: '{mode}'. Opciones: {', '.join(VALID_MODES)}.")
    return mode


def _validate_threshold(threshold: float) -> float:
    """Valida que el umbral sea un numero entre 0 y 1.

    Raises:
        ToolError: si no es un numero o esta fuera de [0, 1].
    """
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        raise ToolError("entrada_invalida", "El umbral debe ser un numero entre 0 y 1.")
    if not 0.0 <= value <= 1.0:
        raise ToolError("entrada_invalida", "El umbral debe estar entre 0 y 1.")
    return value


def _validate_video(video_path: str) -> Path:
    """Comprueba que el video exista, tenga extension permitida y no pese de mas.

    Raises:
        ToolError: si falta el archivo, la extension no es valida o pesa mas de 100 MB.
    """
    path = Path(video_path or "")
    if not video_path or not path.is_file():
        raise ToolError("falta_video", "No recibi ningun video. Sube un archivo .mp4, .avi o .mov.")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ToolError("entrada_invalida", "Formato no soportado: usa .mp4, .avi o .mov.")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ToolError("entrada_invalida", "El video pesa mas de 100 MB.")
    return path


def _api_error(response: httpx.Response) -> ToolError:
    """Traduce una respuesta HTTP de error de la API a un ToolError legible.

    El 503 es el caso de "fallo del servicio de prediccion" del enunciado:
    la API esta encendida pero no tiene el modelo cargado.
    """
    try:
        detail = response.json().get("detail", "")
    except ValueError:
        detail = response.text[:200]
    if response.status_code == 503:
        return ToolError("servicio_no_disponible",
                         "El servicio de prediccion no esta disponible en este momento "
                         f"({detail}). Intenta mas tarde.")
    if response.status_code in (400, 413, 415):
        return ToolError("entrada_invalida", f"La API rechazo el video: {detail}")
    return ToolError("error_api", f"La API respondio con un error {response.status_code}: {detail}")


class VigiaTools:
    """Conjunto de herramientas del agente con su limite de llamadas.

    Se crea una instancia por solicitud del usuario: el contador de llamadas
    empieza en cero y no puede pasar de max_calls.

    Attributes:
        calls: cantidad de llamadas hechas en esta solicitud.
        max_calls: limite de llamadas.
    """

    def __init__(self, base_url: str = DEFAULT_API_URL,
                 client: httpx.Client | None = None,
                 max_calls: int = MAX_TOOL_CALLS,
                 incidents_path: Path = INCIDENTS_PATH) -> None:
        """Prepara el cliente HTTP.

        Args:
            base_url: URL de la API de Vigia.
            client: cliente httpx ya creado; los tests pasan uno con un
                transporte simulado para no depender de la API real.
            max_calls: limite de llamadas a herramientas por solicitud.
            incidents_path: archivo donde se registran los incidentes aprobados.
        """
        self.client = client or httpx.Client(base_url=base_url, timeout=REQUEST_TIMEOUT_S)
        self.max_calls = max_calls
        self.calls = 0
        self.incidents_path = Path(incidents_path)

    def _count_call(self) -> None:
        """Suma una llamada y corta si se paso el limite.

        Raises:
            ToolError: si ya se hicieron max_calls llamadas.
        """
        if self.calls >= self.max_calls:
            raise ToolError("limite", f"Se alcanzo el limite de {self.max_calls} "
                                      "llamadas a herramientas para esta solicitud.")
        self.calls += 1

    def _request(self, method: str, url: str, **kwargs: Any) -> dict | list:
        """Hace la llamada HTTP y convierte cualquier falla en ToolError.

        Raises:
            ToolError: si la API no responde, tarda demasiado o devuelve error.
        """
        try:
            response = self.client.request(method, url, **kwargs)
        except httpx.TimeoutException:
            raise ToolError("servicio_no_disponible",
                            "El servicio de prediccion tardo demasiado en responder.")
        except httpx.TransportError:
            raise ToolError("servicio_no_disponible",
                            "No pude conectarme con el servicio de prediccion. "
                            "Verifica que la API de Vigia este encendida.")
        if response.status_code >= 400:
            raise _api_error(response)
        return response.json()

    def analizar_video(self, video_path: str, modo: str, umbral: float = 0.5,
                       inicio_s: float | None = None,
                       fin_s: float | None = None) -> dict:
        """Analiza un video con el clasificador de Vigia.

        Args:
            video_path: ruta local del video subido por el usuario.
            modo: peleas, interior o exterior.
            umbral: probabilidad desde la que un tramo cuenta como sospechoso.
            inicio_s: inicio del tramo a analizar; None = todo el video.
            fin_s: fin del tramo; se usa junto con inicio_s.

        Returns:
            Resumen con veredicto, modo, modelo, umbral, duracion y los tramos
            sospechosos (inicio, fin y probabilidad).

        Raises:
            ToolError: si la entrada no es valida o la API falla.
        """
        # Se valida todo antes de contar la llamada: una entrada invalida no
        # gasta el cupo de herramientas.
        mode = _validate_mode(modo)
        threshold = _validate_threshold(umbral)
        path = _validate_video(video_path)
        clip = inicio_s is not None or fin_s is not None
        if clip and (inicio_s is None or fin_s is None or not 0 <= inicio_s < fin_s):
            raise ToolError("entrada_invalida",
                            "El tramo debe tener inicio y fin, con 0 <= inicio < fin.")
        self._count_call()

        data: dict[str, Any] = {"mode": mode, "threshold": str(threshold)}
        if clip:
            data.update(start_sec=str(inicio_s), end_sec=str(fin_s))
        with path.open("rb") as video:
            result = self._request("POST", "/predict/clip" if clip else "/predict",
                                   data=data, files={"file": (path.name, video)})
        return summarize_prediction(result)

    def consultar_metricas(self, modo: str) -> dict:
        """Devuelve las metricas de prueba del modelo de un modo.

        Args:
            modo: peleas, interior o exterior.

        Returns:
            Exactitud, F1 macro, clips de prueba y metricas por clase.

        Raises:
            ToolError: si el modo no es valido, no hay metricas o la API falla.
        """
        mode = _validate_mode(modo)
        self._count_call()
        report = self._request("GET", "/metrics", params={"model": mode})
        final = report.get("final", {})
        return {
            "modo": mode,
            "modelo": report.get("model"),
            "clips_de_prueba": report.get("n_test"),
            "exactitud": final.get("accuracy"),
            "f1_macro": final.get("f1_macro"),
            "recall_por_clase": final.get("recall_per_class"),
            "precision_por_clase": final.get("precision_per_class"),
        }

    def listar_modos(self) -> list[dict]:
        """Lista los modos de analisis y si tienen modelo disponible.

        Returns:
            Una entrada por modo con id, nombre, disponible y detalle.
        """
        self._count_call()
        modes = self._request("GET", "/modes")
        return [{"id": m["id"], "nombre": m["label"], "disponible": m["available"],
                 "detalle": m["detail"]} for m in modes]

    def estado_servicio(self) -> dict:
        """Indica si la API responde y si tiene un modelo cargado.

        Returns:
            Estado, si hay modelo cargado, nombre del modelo y dispositivo.
        """
        self._count_call()
        health = self._request("GET", "/health")
        return {"api": health.get("status"), "modelo_cargado": health.get("model_loaded"),
                "modelo": health.get("model"), "dispositivo": health.get("device")}

    def registrar_incidente(self, run_id: str, tramos: list[dict], nota: str,
                            aprobado: bool) -> dict:
        """Guarda un incidente en logs/incidentes.jsonl.

        Es la unica accion con efecto fuera de la conversacion, por eso exige
        aprobacion humana explicita (patron Human in the loop). El agente no
        puede llamarla por su cuenta: la llama el flujo despues de que la
        persona aprueba en la web.

        Args:
            run_id: identificador de la ejecucion que detecto los tramos.
            tramos: tramos aprobados (inicio, fin y probabilidad).
            nota: comentario de la persona que aprobo.
            aprobado: debe ser True; si no, no se registra nada.

        Returns:
            El incidente tal como se guardo.

        Raises:
            ToolError: si no hay aprobacion o no hay tramos.
        """
        if not aprobado:
            raise ToolError("sin_aprobacion",
                            "No se registro el incidente: falta la aprobacion de una persona.")
        if not tramos:
            raise ToolError("entrada_invalida", "No hay tramos para registrar.")
        incident = {
            "registrado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": run_id,
            "tramos": tramos,
            "nota": nota.strip()[:500],
        }
        self.incidents_path.parent.mkdir(parents=True, exist_ok=True)
        with self.incidents_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(incident, ensure_ascii=False) + "\n")
        return incident


def summarize_prediction(result: dict) -> dict:
    """Reduce la respuesta de /predict a lo que el agente necesita.

    El JSON completo trae el timeline entero y campos del frontend; al LLM
    solo le pasamos los tramos que superan el umbral, para que no tenga que
    calcularlos (un LLM puede equivocarse comparando numeros).

    Args:
        result: respuesta de /predict o /predict/clip.

    Returns:
        Veredicto, modo, modelo, umbral, duracion, tramos analizados y
        tramos sospechosos ordenados por tiempo.
    """
    threshold = result["threshold"]
    suspicious = [
        {"inicio_s": seg["start"], "fin_s": seg["end"], "probabilidad": round(seg["score"], 3)}
        for seg in result["timeline"] if seg["score"] >= threshold
    ]
    return {
        "veredicto": "sospechoso" if result["verdict"] == "suspicious" else "normal",
        "confianza": round(result["confidence"], 3),
        "modo": result["mode"],
        "modelo": result["model"],
        "umbral": threshold,
        "duracion_s": result["video_duration"],
        "tramos_analizados": len(result["timeline"]),
        "tramos_sospechosos": suspicious,
        "video_id": result["video_id"],
    }


# Descripcion de las herramientas en el formato de tool calling de Ollama
# (JSON Schema). registrar_incidente no esta: el LLM no puede pedirla, la
# ejecuta el flujo tras la aprobacion humana.
TOOL_SPECS: list[dict] = [
    {"type": "function", "function": {
        "name": "analizar_video",
        "description": "Analiza el video que subio el usuario con el clasificador de "
                       "Vigia y devuelve los tramos sospechosos.",
        "parameters": {"type": "object", "properties": {
            "modo": {"type": "string", "enum": list(VALID_MODES),
                     "description": "peleas (riñas), interior (robo o asalto dentro de un "
                                    "local) o exterior (en la calle)."},
            "umbral": {"type": "number", "description": "Entre 0 y 1. Por defecto 0.5."},
            "inicio_s": {"type": "number", "description": "Inicio del tramo en segundos (opcional)."},
            "fin_s": {"type": "number", "description": "Fin del tramo en segundos (opcional)."},
        }, "required": ["modo"]}}},
    {"type": "function", "function": {
        "name": "consultar_metricas",
        "description": "Devuelve la exactitud y otras metricas medidas del modelo de un modo.",
        "parameters": {"type": "object", "properties": {
            "modo": {"type": "string", "enum": list(VALID_MODES)},
        }, "required": ["modo"]}}},
    {"type": "function", "function": {
        "name": "listar_modos",
        "description": "Lista los modos de analisis y si tienen modelo disponible.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "estado_servicio",
        "description": "Indica si el servicio de prediccion esta encendido y con modelo.",
        "parameters": {"type": "object", "properties": {}}}},
]


def dispatch(tools: VigiaTools, name: str, args: dict, video_path: str | None) -> Any:
    """Ejecuta una herramienta pedida por el LLM, solo si esta permitida.

    El video no lo elige el LLM: se inyecta desde la solicitud del usuario,
    asi el modelo no puede inventar ni cambiar la ruta del archivo.

    Args:
        tools: herramientas de esta solicitud.
        name: nombre de la herramienta que pidio el LLM.
        args: argumentos que propuso el LLM.
        video_path: video subido por el usuario, o None.

    Returns:
        El resultado de la herramienta.

    Raises:
        ToolError: si la herramienta no existe o sus argumentos no son validos.
    """
    allowed: dict[str, Callable[..., Any]] = {
        "analizar_video": lambda **a: tools.analizar_video(video_path or "", **a),
        "consultar_metricas": tools.consultar_metricas,
        "listar_modos": tools.listar_modos,
        "estado_servicio": tools.estado_servicio,
    }
    if name not in allowed:
        raise ToolError("herramienta_no_permitida", f"Herramienta no permitida: {name}.")
    try:
        return allowed[name](**(args or {}))
    except TypeError:
        raise ToolError("entrada_invalida", f"Argumentos no validos para {name}: {args}.")
