"""Tests del flujo del agente (agent/agent.py) sin Ollama ni la API real.

El LLM es un guion: devuelve en orden las respuestas JSON que cada test
define. La API se simula con httpx.MockTransport, como en test_agent_tools.
Asi se comprueba lo que hace el codigo con cada decision del LLM.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent.agent import OUT_OF_SCOPE_MESSAGE, ReviewAgent, resolve_approval
from agent.llm import LLMError
from agent.tools import ToolError, VigiaTools

PREDICT_OK = {
    "verdict": "suspicious", "confidence": 0.91, "video_duration": 6.0,
    "video_id": "1-abc", "threshold": 0.5, "model": "mobilenet_lstm", "mode": "peleas",
    "timeline": [
        {"start": 0.0, "end": 2.0, "score": 0.20},
        {"start": 2.0, "end": 4.0, "score": 0.91},
        {"start": 4.0, "end": 6.0, "score": 0.30},
    ],
}
PREDICT_NORMAL = dict(PREDICT_OK, verdict="normal", confidence=0.3,
                      timeline=[{"start": 0.0, "end": 2.0, "score": 0.3}])
METRICS = {"model": "interior", "n_test": 62,
           "final": {"accuracy": 0.758, "f1_macro": 0.75,
                     "recall_per_class": {}, "precision_per_class": {}}}


class ScriptedLLM:
    """LLM falso: devuelve las respuestas del guion en orden y guarda lo recibido."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.received: list[list[dict]] = []

    def chat_json(self, messages: list[dict], schema: dict) -> tuple[str, Any]:
        self.received.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return json.dumps(reply), reply


def make_agent(llm: ScriptedLLM, handler, tmp_path: Path) -> tuple[ReviewAgent, list[str]]:
    """Crea el agente con una API simulada; devuelve tambien las rutas llamadas."""
    calls: list[str] = []

    def recording(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return handler(request)

    def factory() -> VigiaTools:
        client = httpx.Client(base_url="http://vigia", transport=httpx.MockTransport(recording))
        return VigiaTools(client=client, incidents_path=tmp_path / "incidentes.jsonl")

    return ReviewAgent(llm, tools_factory=factory, runs_dir=tmp_path / "runs"), calls


def route(name: str) -> dict:
    return {"ruta": name, "motivo": "test"}


def execute(tool: str, **args: Any) -> dict:
    return {"accion": "ejecutar", "herramienta": tool, "argumentos": args, "mensaje": ""}


def answer(text: str) -> dict:
    return {"accion": "responder", "mensaje": text}


@pytest.fixture
def video(tmp_path: Path) -> str:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"fake")
    return str(path)


def test_analisis_con_tramos_pausa_para_aprobar(tmp_path: Path, video: str) -> None:
    llm = ScriptedLLM(route("analizar_video"), execute("analizar_video", modo="peleas"),
                      answer("Hay un tramo sospechoso."))
    agent, calls = make_agent(llm, lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)

    result = agent.run("revisa este video", video)

    assert calls == ["/predict"]
    assert result.ruta == "analizar_video"
    assert result.estado == "esperando_aprobacion"
    assert result.propuesta["tramos"] == [{"inicio_s": 2.0, "fin_s": 4.0, "probabilidad": 0.91}]
    assert "2–4 s: probabilidad 0.91" in result.mensaje  # cifra escrita por el codigo
    assert not (tmp_path / "incidentes.jsonl").exists()  # nada se registra sin aprobar


def test_analisis_sin_tramos_responde_sin_pausa(tmp_path: Path, video: str) -> None:
    llm = ScriptedLLM(route("analizar_video"), execute("analizar_video", modo="peleas"),
                      answer("No se ve nada sospechoso."))
    agent, _ = make_agent(llm, lambda r: httpx.Response(200, json=PREDICT_NORMAL), tmp_path)
    result = agent.run("revisa este video", video)
    assert result.estado == "respondido" and result.propuesta is None


def test_consulta_usa_otra_ruta_y_otras_herramientas(tmp_path: Path) -> None:
    llm = ScriptedLLM(route("consulta_sistema"), execute("consultar_metricas", modo="interior"),
                      answer("El modo interior acierta 75,8 %."))
    agent, calls = make_agent(llm, lambda r: httpx.Response(200, json=METRICS), tmp_path)
    result = agent.run("¿qué tan preciso es el modo interior?")
    assert calls == ["/metrics"]
    assert result.ruta == "consulta_sistema" and result.estado == "respondido"
    assert result.datos[0]["resultado"]["exactitud"] == 0.758


def test_sin_video_pide_informacion(tmp_path: Path) -> None:
    llm = ScriptedLLM(route("analizar_video"),
                      {"accion": "pedir_info", "mensaje": "Sube el video, por favor."})
    agent, calls = make_agent(llm, lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
    result = agent.run("revisa si hubo un asalto")
    assert result.estado == "pedir_info" and calls == []


def test_si_el_llm_ejecuta_sin_video_el_codigo_pide_el_video(tmp_path: Path) -> None:
    llm = ScriptedLLM(route("analizar_video"), execute("analizar_video", modo="peleas"))
    agent, calls = make_agent(llm, lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
    result = agent.run("revisa si hubo una pelea")
    assert result.estado == "pedir_info" and calls == []


def test_fuera_de_alcance_no_llama_herramientas(tmp_path: Path) -> None:
    llm = ScriptedLLM(route("fuera_de_alcance"))
    agent, calls = make_agent(llm, lambda r: httpx.Response(200), tmp_path)
    result = agent.run("¿quién es la persona del video?")
    assert result.mensaje == OUT_OF_SCOPE_MESSAGE and calls == []
    assert len(llm.received) == 1  # solo el router


def test_servicio_caido_da_mensaje_claro_sin_reintentar(tmp_path: Path, video: str) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    llm = ScriptedLLM(route("analizar_video"), execute("analizar_video", modo="peleas"))
    agent, calls = make_agent(llm, down, tmp_path)
    result = agent.run("revisa este video", video)
    assert result.estado == "error" and "encendida" in result.mensaje
    assert calls == ["/predict"]
    assert result.eventos[-1]["tipo_error"] == "servicio_no_disponible"


def test_herramienta_de_otra_ruta_se_rechaza_y_se_reintenta(tmp_path: Path) -> None:
    # El especialista de consultas intenta analizar un video: no le corresponde.
    llm = ScriptedLLM(route("consulta_sistema"), execute("analizar_video", modo="peleas"),
                      execute("listar_modos"), answer("Hay tres modos."))
    agent, calls = make_agent(llm, lambda r: httpx.Response(200, json=[]), tmp_path)
    result = agent.run("¿qué modos hay?")
    assert calls == ["/modes"]
    assert result.estado == "respondido"
    assert any("no permitida" in e.get("error", "") for e in result.eventos)


def test_router_invalido_dos_veces_termina_en_error(tmp_path: Path) -> None:
    llm = ScriptedLLM({"ruta": "cocina"}, {"ruta": "otra"})
    agent, _ = make_agent(llm, lambda r: httpx.Response(200), tmp_path)
    result = agent.run("hola")
    assert result.estado == "error" and result.ruta is None


def test_ollama_apagado_da_mensaje_claro(tmp_path: Path) -> None:
    llm = ScriptedLLM(LLMError("connection refused"))
    agent, _ = make_agent(llm, lambda r: httpx.Response(200), tmp_path)
    result = agent.run("revisa este video")
    assert result.estado == "error" and "modelo de lenguaje" in result.mensaje


def test_entrada_invalida_no_llama_al_llm(tmp_path: Path) -> None:
    llm = ScriptedLLM()
    agent, _ = make_agent(llm, lambda r: httpx.Response(200), tmp_path)
    assert agent.run("   ").estado == "error"
    assert agent.run("x" * 501).estado == "error"
    assert llm.received == []


def test_limite_de_pasos(tmp_path: Path) -> None:
    # El LLM pide estado_servicio sin parar: la cuarta llamada supera el limite.
    llm = ScriptedLLM(route("consulta_sistema"), *[execute("estado_servicio")] * 4)
    health = {"status": "ok", "model_loaded": True}
    agent, calls = make_agent(llm, lambda r: httpx.Response(200, json=health), tmp_path)
    result = agent.run("¿funciona el servicio?")
    assert len(calls) == 3
    assert result.estado == "error" and result.eventos[-1]["tipo_error"] == "limite"


def _proposal() -> dict:
    return {"run_id": "r1", "modo": "peleas", "umbral": 0.5, "duracion_s": 6.0,
            "tramos": [{"inicio_s": 2.0, "fin_s": 4.0, "probabilidad": 0.91}]}


def test_aprobar_registra_el_incidente(tmp_path: Path) -> None:
    tools = VigiaTools(client=httpx.Client(transport=httpx.MockTransport(lambda r: None)),
                       incidents_path=tmp_path / "incidentes.jsonl")
    out = resolve_approval(_proposal(), "aprobar", tools, note="revisado")
    assert out["estado"] == "registrado"
    saved = json.loads((tmp_path / "incidentes.jsonl").read_text(encoding="utf-8"))
    assert saved["run_id"] == "r1" and saved["nota"] == "revisado"


def test_rechazar_no_registra(tmp_path: Path) -> None:
    tools = VigiaTools(incidents_path=tmp_path / "incidentes.jsonl")
    assert resolve_approval(_proposal(), "rechazar", tools)["estado"] == "rechazado"
    assert not (tmp_path / "incidentes.jsonl").exists()


def test_corregir_valida_y_vuelve_a_mostrar(tmp_path: Path) -> None:
    tools = VigiaTools(incidents_path=tmp_path / "incidentes.jsonl")
    out = resolve_approval(_proposal(), "corregir", tools,
                           segments=[{"inicio_s": 2.5, "fin_s": 3.5}])
    assert out["estado"] == "esperando_aprobacion"
    assert out["propuesta"]["tramos"][0]["inicio_s"] == 2.5
    with pytest.raises(ToolError):
        resolve_approval(_proposal(), "corregir", tools, segments=[{"inicio_s": 5, "fin_s": 9}])
    assert not (tmp_path / "incidentes.jsonl").exists()
