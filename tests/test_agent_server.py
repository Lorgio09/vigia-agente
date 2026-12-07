"""Tests de los endpoints del agente (agent/server.py).

Se reemplaza get_agent por un agente con LLM guionado y API simulada, asi se
prueba el contrato HTTP que usa la web sin Ollama ni la API de Vigia.
"""

from pathlib import Path
from typing import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.server import app, get_agent
from tests.test_agent import (PREDICT_OK, ScriptedLLM, answer, execute, make_agent,
                              route)


@pytest.fixture
def use_agent(tmp_path: Path) -> Iterator:
    """Devuelve una funcion que instala un agente con el guion dado."""
    def install(*replies) -> None:
        agent, _ = make_agent(ScriptedLLM(*replies),
                              lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
        app.dependency_overrides[get_agent] = lambda: agent

    yield install
    app.dependency_overrides.clear()


client = TestClient(app)
ANALYSIS = (route("analizar_video"), execute("analizar_video", modo="peleas"),
            answer("Hay un tramo sospechoso."))


def _ask_with_video(name: str = "clip.avi") -> httpx.Response:
    return client.post("/agent", data={"mensaje": "revisa este video"},
                       files={"file": (name, b"fake", "video/x-msvideo")})


def test_analisis_devuelve_propuesta_sin_eventos(use_agent) -> None:
    use_agent(*ANALYSIS)
    body = _ask_with_video().json()
    assert body["estado"] == "esperando_aprobacion"
    assert body["propuesta"]["tramos"][0]["inicio_s"] == 2.0
    assert "eventos" not in body  # se piden aparte con GET /agent/runs/{id}


def test_el_registro_se_consulta_por_run_id(use_agent) -> None:
    use_agent(*ANALYSIS)
    run_id = _ask_with_video().json()["run_id"]
    record = client.get(f"/agent/runs/{run_id}").json()
    assert record["eventos"][0]["video"]["nombre"] == "clip.avi"


def test_aprobar_por_http(use_agent) -> None:
    use_agent(*ANALYSIS)
    run_id = _ask_with_video().json()["run_id"]
    out = client.post(f"/agent/runs/{run_id}/decision",
                      json={"decision": "aprobar", "nota": "ok"})
    assert out.status_code == 200 and out.json()["estado"] == "registrado"
    again = client.post(f"/agent/runs/{run_id}/decision", json={"decision": "aprobar"})
    assert again.status_code == 400


def test_decision_invalida_da_400(use_agent) -> None:
    use_agent(*ANALYSIS)
    run_id = _ask_with_video().json()["run_id"]
    out = client.post(f"/agent/runs/{run_id}/decision", json={"decision": "borrar"})
    assert out.status_code == 400


def test_run_id_inexistente_o_malformado(use_agent) -> None:
    use_agent()
    assert client.get("/agent/runs/20261207-000000-abcdef").status_code == 404
    assert client.get("/agent/runs/..%2F..%2Fsecreto").status_code in (400, 404)


def test_extension_invalida_queda_registrada_como_error(use_agent) -> None:
    use_agent()
    body = _ask_with_video("notas.txt").json()
    assert body["estado"] == "error" and "Formato" in body["mensaje"]


def test_sin_video_ni_mensaje(use_agent) -> None:
    use_agent()
    body = client.post("/agent", data={}).json()
    assert body["estado"] == "error"


def test_nombre_de_archivo_con_carpetas_se_limpia(use_agent) -> None:
    use_agent(*ANALYSIS)
    run_id = _ask_with_video("../../otro/clip.avi").json()["run_id"]
    record = client.get(f"/agent/runs/{run_id}").json()
    assert record["eventos"][0]["video"]["nombre"] == "clip.avi"
