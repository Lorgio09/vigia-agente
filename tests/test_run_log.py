"""Tests del registro de ejecuciones (agent/run_log.py y approve_run).

Comprueban que cada ejecucion queda en logs/runs/<run_id>.json con lo que
pide el diseno (seccion 5) y que la aprobacion humana se aplica sobre ese
registro, no sobre datos que mande el cliente.
"""

import json
from pathlib import Path

import httpx
import pytest

from agent.agent import approve_run
from agent.run_log import load_run, run_path
from agent.tools import ToolError, VigiaTools
from tests.test_agent import (PREDICT_OK, ScriptedLLM, answer, execute, make_agent,
                              route)


@pytest.fixture
def video(tmp_path: Path) -> str:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"fake")
    return str(path)


def _pending_run(tmp_path: Path, video: str) -> str:
    """Ejecuta un analisis que termina esperando aprobacion y devuelve su run_id."""
    llm = ScriptedLLM(route("analizar_video"), execute("analizar_video", modo="peleas"),
                      answer("Hay un tramo sospechoso."))
    agent, _ = make_agent(llm, lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
    return agent.run("revisa este video", video).run_id


def _tools(tmp_path: Path) -> VigiaTools:
    return VigiaTools(incidents_path=tmp_path / "incidentes.jsonl")


def test_cada_ejecucion_queda_registrada(tmp_path: Path, video: str) -> None:
    run_id = _pending_run(tmp_path, video)
    record = load_run(run_id, tmp_path / "runs")

    assert record["estado"] == "esperando_aprobacion"
    assert record["ruta"] == "analizar_video"
    assert record["llm"] == "ScriptedLLM"
    types = [e["tipo"] for e in record["eventos"]]
    assert types == ["entrada", "router", "decision", "herramienta", "decision", "respuesta"]

    router = record["eventos"][1]
    assert router["crudo"] and router["validado"]["ruta"] == "analizar_video"
    tool = record["eventos"][3]
    assert tool["argumentos"] == {"modo": "peleas"} and tool["resultado"]["veredicto"]


def test_el_registro_identifica_el_video_sin_guardar_la_ruta(tmp_path: Path, video: str) -> None:
    record = load_run(_pending_run(tmp_path, video), tmp_path / "runs")
    entry = record["eventos"][0]["video"]
    assert entry["nombre"] == "clip.mp4" and len(entry["sha256"]) == 64
    assert str(tmp_path) not in json.dumps(record)


def test_los_errores_tambien_se_registran(tmp_path: Path) -> None:
    llm = ScriptedLLM()
    agent, _ = make_agent(llm, lambda r: httpx.Response(200), tmp_path)
    result = agent.run("")
    record = load_run(result.run_id, tmp_path / "runs")
    assert record["estado"] == "error"
    assert record["eventos"][-1]["tipo_error"] == "entrada_invalida"


def test_aprobar_desde_el_registro(tmp_path: Path, video: str) -> None:
    run_id = _pending_run(tmp_path, video)
    out = approve_run(run_id, "aprobar", _tools(tmp_path), note="revisado",
                      runs_dir=tmp_path / "runs")
    assert out["estado"] == "registrado"

    record = load_run(run_id, tmp_path / "runs")
    assert record["estado"] == "registrado"
    assert record["incidente"]["tramos"] == record["propuesta"]["tramos"]
    assert record["eventos"][-1]["tipo"] == "decision_humana"

    # Una ejecucion ya decidida no se puede aprobar otra vez.
    with pytest.raises(ToolError):
        approve_run(run_id, "aprobar", _tools(tmp_path), runs_dir=tmp_path / "runs")
    lines = (tmp_path / "incidentes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_corregir_y_luego_aprobar_registra_los_tramos_corregidos(tmp_path: Path,
                                                                 video: str) -> None:
    run_id = _pending_run(tmp_path, video)
    runs = tmp_path / "runs"
    approve_run(run_id, "corregir", _tools(tmp_path),
                segments=[{"inicio_s": 2.5, "fin_s": 3.5}], runs_dir=runs)
    approve_run(run_id, "aprobar", _tools(tmp_path), runs_dir=runs)
    saved = json.loads((tmp_path / "incidentes.jsonl").read_text(encoding="utf-8"))
    assert saved["tramos"][0]["inicio_s"] == 2.5
    decisions = [e["decision"] for e in load_run(run_id, runs)["eventos"]
                 if e["tipo"] == "decision_humana"]
    assert decisions == ["corregir", "aprobar"]


def test_decision_invalida_queda_en_el_registro(tmp_path: Path, video: str) -> None:
    run_id = _pending_run(tmp_path, video)
    with pytest.raises(ToolError):
        approve_run(run_id, "borrar", _tools(tmp_path), runs_dir=tmp_path / "runs")
    record = load_run(run_id, tmp_path / "runs")
    assert record["estado"] == "esperando_aprobacion"
    assert record["eventos"][-1]["error"] == "entrada_invalida"


def test_run_id_con_ruta_se_rechaza(tmp_path: Path) -> None:
    with pytest.raises(ToolError):
        run_path("../../secreto", tmp_path)
    with pytest.raises(ToolError) as err:
        load_run("20261207-095729-abcdef", tmp_path)
    assert err.value.kind == "no_encontrado"
