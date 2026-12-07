"""Agente de revision de grabaciones: router, especialistas y aprobacion humana.

Flujo de una solicitud (ver docs/agente/diseno.md, seccion 2):

1. Validar la entrada (mensaje y video) sin llamar al LLM.
2. Patron 7, Router: el LLM clasifica la intencion en una de tres rutas.
3. El especialista de esa ruta decide en cada paso entre pedir_info,
   ejecutar una herramienta o responder. El codigo valida cada decision.
4. Patron 9, Human in the loop: si el analisis encontro tramos sospechosos,
   la ejecucion termina en "esperando_aprobacion" y el incidente solo se
   registra cuando una persona llama a resolve_approval.

Cada paso queda en `eventos` y la ejecucion completa se guarda en
logs/runs/<run_id>.json (agent/run_log.py).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agent.llm import ChatModel, LLMError
from agent.run_log import RUNS_DIR, load_run, save_run
from agent.tools import (MAX_TOOL_CALLS, ToolError, VigiaTools, _validate_video,
                         dispatch)

MAX_MESSAGE_CHARS = 500
MAX_ANSWER_CHARS = 1500

# Pasos del especialista: una decision por cada herramienta permitida mas
# una para responder. Junto con el limite de VigiaTools evita bucles.
MAX_STEPS = MAX_TOOL_CALLS + 1

ROUTES = ("analizar_video", "consulta_sistema", "fuera_de_alcance")
ACTIONS = ("pedir_info", "ejecutar", "responder")

# Cada especialista solo ve y solo puede ejecutar sus herramientas: una
# consulta de metricas nunca puede disparar un analisis de video.
ROUTE_TOOLS: dict[str, tuple[str, ...]] = {
    "analizar_video": ("analizar_video",),
    "consulta_sistema": ("consultar_metricas", "listar_modos", "estado_servicio"),
}

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "ruta": {"type": "string", "enum": list(ROUTES)},
        "motivo": {"type": "string"},
    },
    "required": ["ruta", "motivo"],
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "accion": {"type": "string", "enum": list(ACTIONS)},
        "herramienta": {"type": "string"},
        "argumentos": {"type": "object"},
        "mensaje": {"type": "string"},
    },
    "required": ["accion", "mensaje"],
}

OUT_OF_SCOPE_MESSAGE = (
    "Eso está fuera de lo que puedo hacer. Puedo revisar una grabación (.mp4, .avi "
    "o .mov) y marcar los tramos con una posible pelea, robo o asalto, o responder "
    "preguntas sobre Vigía: sus modos, su precisión y el estado del servicio. "
    "No identifico personas, no predigo delitos ni aviso a la policía."
)

APPROVAL_QUESTION = ("¿Registro este incidente? Puedes aprobarlo, corregir los tramos "
                     "o rechazarlo.")

ROUTER_PROMPT = """Eres el router de Vigía, un asistente que revisa grabaciones de cámaras de seguridad.
Clasifica la solicitud del usuario en UNA ruta:
- analizar_video: pide revisar o analizar una grabación, o buscar en ella una pelea, robo, asalto o forcejeo. Aunque no haya adjuntado el video.
- consulta_sistema: pregunta sobre Vigía: qué tan preciso es, qué modos tiene, si el servicio funciona.
- fuera_de_alcance: identificar personas, predecir delitos, avisar a la policía, cámaras en vivo o cualquier tema que no sea sobre las grabaciones o sobre Vigía.
Responde solo con JSON: {"ruta": "...", "motivo": "una frase"}."""

DECISION_FORMAT = """En cada paso responde solo con JSON:
{"accion": "pedir_info" | "ejecutar" | "responder", "herramienta": "...", "argumentos": {...}, "mensaje": "..."}
- ejecutar: indica herramienta y argumentos; mensaje puede ir vacío.
- pedir_info: en mensaje, la pregunta para el usuario.
- responder: en mensaje, la respuesta final en español, de 2 a 4 frases."""

SPECIALIST_PROMPTS: dict[str, str] = {
    "analizar_video": """Eres el especialista de análisis de Vigía.
Herramienta: analizar_video(modo, umbral, inicio_s, fin_s). El sistema adjunta el video; tú no indicas ninguna ruta de archivo.
Modos:
- peleas: riñas o golpes entre personas.
- interior: robo o asalto dentro de un local (tienda, joyería, banco).
- exterior: robo o asalto en la calle.
Reglas:
- Si no hay video adjunto, usa pedir_info y pide que lo suba.
- Si menciona un robo o asalto sin decir si fue dentro de un local o en la calle, usa pedir_info para preguntarlo.
- Si no menciona el tipo de hecho, usa el modo peleas.
- Usa umbral 0.5 salvo que el usuario pida otro. Usa inicio_s y fin_s solo si pide un tramo.
- Con el resultado, responde: veredicto y tramos sospechosos. Usa solo cifras del resultado, sin inventar.
- Aclara que es una sugerencia para revisar la grabación, no una prueba de un delito. No describas ni identifiques personas.
""" + DECISION_FORMAT,
    "consulta_sistema": """Eres el especialista de consultas de Vigía.
Herramientas: consultar_metricas(modo), listar_modos(), estado_servicio().
Modos: peleas, interior, exterior.
Contexto medido por el equipo:
- En peleas, una regla que solo mira la resolución del video acierta 75 % en los mismos clips de prueba; ningún modelo la supera. Menciónalo si hablas de la exactitud de peleas.
- Exterior se probó con 13 clips de 4 videos: su cifra no es concluyente.
Reglas:
- Usa las herramientas para obtener las cifras; no las inventes. Expresa la exactitud en porcentaje.
- Si la pregunta no deja claro el modo, consulta peleas.
""" + DECISION_FORMAT,
}


@dataclass
class AgentResult:
    """Resultado de una ejecucion del agente.

    Attributes:
        run_id: identificador de la ejecucion (nombre del archivo de registro).
        llm: modelo de lenguaje usado, para reproducir la ejecucion.
        estado: respondido, pedir_info, esperando_aprobacion o error; despues
            de la decision humana, registrado o rechazado.
        ruta: ruta elegida por el router, o None si no se llego a elegir.
        mensaje: texto para el usuario.
        datos: resultados de las herramientas, tal como los devolvieron.
        propuesta: incidente que espera aprobacion humana, o None.
        eventos: cada paso de la ejecucion, para el registro.
    """

    run_id: str
    llm: str = ""
    estado: str = "error"
    ruta: str | None = None
    mensaje: str = ""
    datos: list[dict] = field(default_factory=list)
    propuesta: dict | None = None
    eventos: list[dict] = field(default_factory=list)

    def log(self, tipo: str, **data: Any) -> None:
        """Agrega un evento con la hora (ver make_event)."""
        self.eventos.append(make_event(tipo, **data))

    def to_dict(self) -> dict:
        """Convierte el resultado a dict serializable en JSON."""
        return asdict(self)


def make_event(tipo: str, **data: Any) -> dict:
    """Crea un evento del registro, con la hora en UTC para comparar registros."""
    return {"t": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "tipo": tipo, **data}


def new_run_id() -> str:
    """Genera un id con fecha y un sufijo aleatorio: ordenable y sin colisiones."""
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def describe_video(video_path: str | None) -> dict | None:
    """Identifica el video para el registro sin guardar su ruta completa.

    La ruta puede incluir el nombre de usuario de la maquina; el nombre del
    archivo y su SHA-256 bastan para saber que video se analizo y para
    comprobar que una nueva prueba usa exactamente el mismo.
    """
    if not video_path:
        return None
    path = Path(video_path)
    if not path.is_file():
        return {"nombre": path.name, "existe": False}
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return {"nombre": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def validate_route(data: Any) -> dict:
    """Comprueba la salida del router.

    Raises:
        ValueError: si no es un objeto o la ruta no es una de las tres.
    """
    if not isinstance(data, dict) or data.get("ruta") not in ROUTES:
        raise ValueError(f"La ruta debe ser una de {', '.join(ROUTES)}.")
    return {"ruta": data["ruta"], "motivo": str(data.get("motivo", ""))[:300]}


def validate_decision(data: Any, route: str) -> dict:
    """Comprueba una decision del especialista antes de ejecutarla.

    El esquema de Ollama ya restringe la forma, pero no sabe que herramientas
    puede usar cada ruta ni que los mensajes no pueden ir vacios: eso se
    controla aca.

    Args:
        data: JSON decodificado de la respuesta del LLM.
        route: ruta del especialista que decide.

    Returns:
        La decision normalizada.

    Raises:
        ValueError: si la accion, la herramienta o el mensaje no son validos.
    """
    if not isinstance(data, dict) or data.get("accion") not in ACTIONS:
        raise ValueError(f"La accion debe ser una de {', '.join(ACTIONS)}.")
    action = data["accion"]
    message = str(data.get("mensaje") or "").strip()
    if action == "ejecutar":
        tool = data.get("herramienta")
        if tool not in ROUTE_TOOLS[route]:
            raise ValueError(f"Herramienta no permitida en esta ruta: {tool}. "
                             f"Permitidas: {', '.join(ROUTE_TOOLS[route])}.")
        args = data.get("argumentos") or {}
        if not isinstance(args, dict):
            raise ValueError("argumentos debe ser un objeto JSON.")
        return {"accion": action, "herramienta": tool, "argumentos": args, "mensaje": message}
    if not message:
        raise ValueError(f"Con la accion {action} el mensaje no puede ir vacio.")
    return {"accion": action, "mensaje": message[:MAX_ANSWER_CHARS]}


def format_analysis(result: dict) -> str:
    """Escribe el resultado de analizar_video a partir de los datos, sin el LLM.

    Se agrega a la respuesta para que el resultado verificable no dependa de
    que el LLM copie bien los numeros.
    """
    segments = result["tramos_sospechosos"]
    head = (f"Resultado de Vigía (modo {result['modo']}, modelo {result['modelo']}, "
            f"umbral {result['umbral']}): {result['veredicto']}, "
            f"{len(segments)} de {result['tramos_analizados']} tramos sobre el umbral.")
    lines = [f"- {s['inicio_s']:g}–{s['fin_s']:g} s: probabilidad {s['probabilidad']:.2f}"
             for s in segments]
    return "\n".join([head, *lines])


class ReviewAgent:
    """Agente con un router y dos especialistas sobre la API de Vigia."""

    def __init__(self, llm: ChatModel,
                 tools_factory: Callable[[], VigiaTools] = VigiaTools,
                 runs_dir: Path = RUNS_DIR) -> None:
        """Guarda el LLM, la forma de crear las herramientas y donde registrar.

        Args:
            llm: modelo que decide (OllamaChat o uno falso en los tests).
            tools_factory: crea un VigiaTools nuevo por solicitud, asi el
                contador de llamadas empieza en cero cada vez.
            runs_dir: carpeta de los registros de ejecucion.
        """
        self.llm = llm
        self.tools_factory = tools_factory
        self.runs_dir = runs_dir

    def run(self, message: str, video_path: str | None = None) -> AgentResult:
        """Atiende una solicitud del usuario y guarda su registro.

        Args:
            message: texto del usuario.
            video_path: ruta local del video subido, o None.

        Returns:
            El resultado con estado, mensaje, datos y eventos.
        """
        result = AgentResult(run_id=new_run_id(),
                             llm=getattr(self.llm, "model", type(self.llm).__name__))
        # Se guarda pase lo que pase, tambien si termino en error: los
        # errores son justamente lo que hay que poder revisar despues.
        self._run(result, message, video_path)
        save_run(result.to_dict(), self.runs_dir)
        return result

    def _run(self, result: AgentResult, message: str,
             video_path: str | None) -> AgentResult:
        """Valida, enruta y delega en el especialista (ver docstring del modulo)."""
        message = (message or "").strip()
        result.log("entrada", mensaje=message, video=describe_video(video_path))

        # 1. Validacion: lo que no cumple no llega ni al LLM ni a la API.
        error = self._validate_input(message, video_path)
        if error:
            return self._finish(result, "error", error, tipo_error="entrada_invalida")

        # 2. Router (patron 7).
        try:
            route = self._ask([
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": message},
            ], ROUTER_SCHEMA, validate_route, result, "router")
        except LLMError as exc:
            return self._llm_failure(result, exc)
        result.ruta = route["ruta"]

        if result.ruta == "fuera_de_alcance":
            return self._finish(result, "respondido", OUT_OF_SCOPE_MESSAGE)

        # 3. Especialista de la ruta.
        return self._specialist(result, message, video_path)

    def _validate_input(self, message: str, video_path: str | None) -> str | None:
        """Devuelve un mensaje de error si la entrada no es valida, o None."""
        if not message:
            return "Escribe qué necesitas, por ejemplo: «revisa este video»."
        if len(message) > MAX_MESSAGE_CHARS:
            return f"El mensaje es muy largo: máximo {MAX_MESSAGE_CHARS} caracteres."
        if video_path:
            try:
                _validate_video(video_path)
            except ToolError as exc:
                return exc.user_message
        return None

    def _ask(self, messages: list[dict], schema: dict,
             validator: Callable[[Any], dict], result: AgentResult, tipo: str) -> dict:
        """Pide una salida JSON al LLM y la valida; si no cumple, reintenta una vez.

        Un solo reintento: suficiente para errores de formato ocasionales y
        acotado para no gastar tiempo en un modelo que no entiende la tarea.

        Raises:
            LLMError: si Ollama falla o la salida no es valida dos veces.
        """
        for attempt in (1, 2):
            raw, data = "", None
            try:
                raw, data = self.llm.chat_json(messages, schema)
                valid = validator(data)
            except (LLMError, ValueError) as exc:
                raw = getattr(exc, "raw", raw)
                result.log(tipo, intento=attempt, crudo=raw, error=str(exc))
                if isinstance(exc, LLMError) and not raw:
                    raise  # Ollama no respondio: reintentar no ayuda
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Tu respuesta no es valida: {exc} Corrigela."},
                ]
                continue
            result.log(tipo, intento=attempt, crudo=raw, validado=valid)
            return valid
        raise LLMError("La respuesta del LLM no cumplió el formato después de reintentar.")

    def _specialist(self, result: AgentResult, message: str,
                    video_path: str | None) -> AgentResult:
        """Ciclo de decisiones del especialista: pedir_info, ejecutar o responder."""
        route = result.ruta
        tools = self.tools_factory()
        context = f"Video adjunto: {'sí' if video_path else 'no'}." if route == "analizar_video" else ""
        messages = [
            {"role": "system", "content": SPECIALIST_PROMPTS[route]},
            {"role": "user", "content": f"{message}\n{context}".strip()},
        ]

        for _ in range(MAX_STEPS):
            try:
                decision = self._ask(messages, DECISION_SCHEMA,
                                     lambda d: validate_decision(d, route), result, "decision")
            except LLMError as exc:
                return self._llm_failure(result, exc)

            if decision["accion"] == "pedir_info":
                return self._finish(result, "pedir_info", decision["mensaje"])
            if decision["accion"] == "responder":
                return self._answer(result, decision["mensaje"])

            name, args = decision["herramienta"], decision["argumentos"]
            try:
                output = dispatch(tools, name, args, video_path)
            except ToolError as exc:
                result.log("herramienta", nombre=name, argumentos=args,
                           error=exc.kind, detalle=exc.user_message)
                if exc.kind == "falta_video":
                    # Sin video no hay analisis posible: se le pide al usuario.
                    return self._finish(result, "pedir_info", exc.user_message)
                if exc.kind != "entrada_invalida":
                    # Servicio caido, limite alcanzado o error de la API:
                    # se informa sin reintentar.
                    return self._finish(result, "error", exc.user_message, tipo_error=exc.kind)
                # Argumentos invalidos: el LLM puede corregirlos en el paso siguiente.
                feedback = f"La herramienta {name} rechazó los argumentos: {exc.user_message}"
            else:
                result.log("herramienta", nombre=name, argumentos=args, resultado=output)
                result.datos.append({"herramienta": name, "argumentos": args, "resultado": output})
                feedback = f"Resultado de {name}: {json.dumps(output, ensure_ascii=False)}"
            messages = messages + [
                {"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
                {"role": "user", "content": feedback},
            ]

        return self._finish(result, "error",
                            "No llegué a una respuesta dentro del límite de pasos.",
                            tipo_error="limite")

    def _answer(self, result: AgentResult, text: str) -> AgentResult:
        """Arma la respuesta final y, si hay tramos sospechosos, pausa para aprobar."""
        analyses = [d["resultado"] for d in result.datos if d["herramienta"] == "analizar_video"]
        if not analyses:
            return self._finish(result, "respondido", text)

        last = analyses[-1]
        text = f"{text}\n\n{format_analysis(last)}"
        if not last["tramos_sospechosos"]:
            return self._finish(result, "respondido", text)

        # Patron 9: el agente propone, una persona decide.
        result.propuesta = {
            "run_id": result.run_id,
            "modo": last["modo"],
            "umbral": last["umbral"],
            "duracion_s": last["duracion_s"],
            "tramos": last["tramos_sospechosos"],
        }
        return self._finish(result, "esperando_aprobacion", f"{text}\n\n{APPROVAL_QUESTION}")

    def _llm_failure(self, result: AgentResult, exc: LLMError) -> AgentResult:
        """Termina con un mensaje claro cuando el LLM local no responde bien."""
        result.log("error", tipo_error="llm", detalle=str(exc))
        return self._finish(result, "error",
                            "El asistente no pudo procesar la solicitud: el modelo de lenguaje "
                            "local no respondió correctamente. Intenta de nuevo.",
                            tipo_error="llm")

    @staticmethod
    def _finish(result: AgentResult, estado: str, mensaje: str,
                tipo_error: str | None = None) -> AgentResult:
        """Cierra la ejecucion con su estado y registra la respuesta final."""
        result.estado = estado
        result.mensaje = mensaje
        result.log("respuesta", estado=estado, mensaje=mensaje,
                   **({"tipo_error": tipo_error} if tipo_error else {}))
        return result


def validate_segments(segments: Any, duration: float) -> list[dict]:
    """Valida los tramos que corrige una persona.

    Raises:
        ToolError: si la lista esta vacia o algun tramo no cumple 0 <= inicio < fin <= duracion.
    """
    if not isinstance(segments, list) or not segments:
        raise ToolError("entrada_invalida", "Indica al menos un tramo.")
    clean = []
    for seg in segments:
        try:
            start, end = float(seg["inicio_s"]), float(seg["fin_s"])
        except (TypeError, KeyError, ValueError):
            raise ToolError("entrada_invalida", "Cada tramo necesita inicio_s y fin_s numéricos.")
        if not 0 <= start < end <= duration:
            raise ToolError("entrada_invalida",
                            f"Tramo no válido: {start:g}–{end:g} s (el video dura {duration:g} s).")
        clean.append({"inicio_s": start, "fin_s": end,
                      "probabilidad": seg.get("probabilidad")})
    return clean


def resolve_approval(proposal: dict, decision: str, tools: VigiaTools,
                     segments: list[dict] | None = None, note: str = "") -> dict:
    """Aplica la decision humana sobre un incidente propuesto (patron 9).

    Args:
        proposal: la `propuesta` de un AgentResult en esperando_aprobacion.
        decision: aprobar, corregir o rechazar.
        tools: herramientas con las que se registra el incidente.
        segments: tramos corregidos (solo con corregir).
        note: comentario de la persona.

    Returns:
        Estado resultante: registrado (con el incidente), rechazado, o
        esperando_aprobacion con la propuesta corregida para volver a mostrarla.

    Raises:
        ToolError: si la decision o los tramos corregidos no son validos.
    """
    if decision == "rechazar":
        return {"estado": "rechazado", "mensaje": "No se registró el incidente."}
    if decision == "corregir":
        fixed = dict(proposal, tramos=validate_segments(segments, proposal["duracion_s"]),
                     corregido=True)
        return {"estado": "esperando_aprobacion", "propuesta": fixed,
                "mensaje": f"Tramos corregidos. {APPROVAL_QUESTION}"}
    if decision == "aprobar":
        incident = tools.registrar_incidente(proposal["run_id"], proposal["tramos"],
                                             note, aprobado=True)
        return {"estado": "registrado", "incidente": incident,
                "mensaje": "Incidente registrado."}
    raise ToolError("entrada_invalida", "La decisión debe ser aprobar, corregir o rechazar.")


def approve_run(run_id: str, decision: str, tools: VigiaTools,
                segments: list[dict] | None = None, note: str = "",
                runs_dir: Path = RUNS_DIR) -> dict:
    """Aplica la decision humana a una ejecucion guardada y actualiza su registro.

    La propuesta se lee del registro, no la envia el cliente: asi nadie puede
    registrar tramos distintos a los que detecto el agente o corrigio la
    persona. Una ejecucion ya aprobada o rechazada no se puede decidir de nuevo.

    Args:
        run_id: ejecucion que quedo en esperando_aprobacion.
        decision: aprobar, corregir o rechazar.
        tools: herramientas con las que se registra el incidente.
        segments: tramos corregidos (solo con corregir).
        note: comentario de la persona.
        runs_dir: carpeta de los registros.

    Returns:
        El resultado de resolve_approval.

    Raises:
        ToolError: si la ejecucion no existe, no espera aprobacion o la
            decision no es valida (el intento fallido tambien se registra).
    """
    record = load_run(run_id, runs_dir)
    if record.get("estado") != "esperando_aprobacion":
        raise ToolError("entrada_invalida",
                        "Esta ejecución no tiene un incidente pendiente de aprobación.")
    event = {"decision": decision, "nota": note, "tramos_corregidos": segments}
    try:
        outcome = resolve_approval(record["propuesta"], decision, tools, segments, note)
    except ToolError as exc:
        record["eventos"].append(make_event("decision_humana", **event, error=exc.kind,
                                            detalle=exc.user_message))
        save_run(record, runs_dir)
        raise
    record["eventos"].append(make_event("decision_humana", **event, estado=outcome["estado"]))
    record["estado"] = outcome["estado"]
    record["propuesta"] = outcome.get("propuesta", record["propuesta"])
    if "incidente" in outcome:
        record["incidente"] = outcome["incidente"]
    save_run(record, runs_dir)
    return outcome
