"""Tests de agent/tools.py sin depender de la API real.

Se usa httpx.MockTransport: cada test define que responde la "API", asi se
prueban el exito, el 503 sin modelo y la API apagada en milisegundos.
"""

import json
from pathlib import Path

import httpx
import pytest

from agent.tools import ToolError, VigiaTools, dispatch, summarize_prediction

PREDICT_OK = {
    "verdict": "suspicious", "confidence": 0.91, "video_duration": 8.0,
    "video_id": "1-abc", "threshold": 0.5, "model": "mobilenet_lstm", "mode": "peleas",
    "timeline": [
        {"start": 0.0, "end": 2.0, "score": 0.20},
        {"start": 2.0, "end": 4.0, "score": 0.80},
        {"start": 4.0, "end": 6.0, "score": 0.91},
        {"start": 6.0, "end": 8.0, "score": 0.30},
    ],
}


def _tools(handler, tmp_path: Path, max_calls: int = 3) -> VigiaTools:
    """Crea las herramientas con una API simulada por `handler`."""
    client = httpx.Client(base_url="http://vigia", transport=httpx.MockTransport(handler))
    return VigiaTools(client=client, max_calls=max_calls,
                      incidents_path=tmp_path / "incidentes.jsonl")


@pytest.fixture
def video(tmp_path: Path) -> str:
    """Un archivo .mp4 cualquiera: la API simulada no lo decodifica."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"fake")
    return str(path)


def test_summarize_prediction_filtra_tramos_sobre_el_umbral() -> None:
    summary = summarize_prediction(PREDICT_OK)
    assert summary["veredicto"] == "sospechoso"
    assert [t["inicio_s"] for t in summary["tramos_sospechosos"]] == [2.0, 4.0]
    assert summary["tramos_analizados"] == 4


def test_analizar_video_envia_modo_y_umbral(tmp_path: Path, video: str) -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.content
        return httpx.Response(200, json=PREDICT_OK)

    result = _tools(handler, tmp_path).analizar_video(video, "Peleas", 0.5)
    assert seen["path"] == "/predict"
    assert b'name="mode"' in seen["body"] and b"peleas" in seen["body"]
    assert result["modo"] == "peleas"


def test_analizar_video_con_tramo_usa_predict_clip(tmp_path: Path, video: str) -> None:
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json=PREDICT_OK)

    _tools(handler, tmp_path).analizar_video(video, "interior", 0.5, inicio_s=0, fin_s=4)
    assert paths == ["/predict/clip"]


@pytest.mark.parametrize("kwargs, kind", [
    ({"modo": "cocina"}, "entrada_invalida"),
    ({"modo": "peleas", "umbral": 1.5}, "entrada_invalida"),
    ({"modo": "peleas", "inicio_s": 5, "fin_s": 2}, "entrada_invalida"),
])
def test_entradas_invalidas_no_llaman_a_la_api(tmp_path: Path, video: str,
                                                kwargs: dict, kind: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no deberia llamar a la API")

    tools = _tools(handler, tmp_path)
    with pytest.raises(ToolError) as err:
        tools.analizar_video(video, **kwargs)
    assert err.value.kind == kind
    assert tools.calls == 0  # una entrada invalida no gasta el cupo


def test_sin_video_pide_el_archivo(tmp_path: Path) -> None:
    tools = _tools(lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
    with pytest.raises(ToolError) as err:
        tools.analizar_video("", "peleas")
    assert err.value.kind == "falta_video"


def test_extension_no_permitida(tmp_path: Path) -> None:
    doc = tmp_path / "notas.txt"
    doc.write_text("x")
    tools = _tools(lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
    with pytest.raises(ToolError) as err:
        tools.analizar_video(str(doc), "peleas")
    assert err.value.kind == "entrada_invalida"


def test_api_sin_modelo_da_mensaje_claro(tmp_path: Path, video: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Modelo no disponible: Peleas."})

    with pytest.raises(ToolError) as err:
        _tools(handler, tmp_path).analizar_video(video, "peleas")
    assert err.value.kind == "servicio_no_disponible"
    assert "no esta disponible" in err.value.user_message


def test_api_apagada_da_mensaje_claro(tmp_path: Path, video: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ToolError) as err:
        _tools(handler, tmp_path).analizar_video(video, "peleas")
    assert err.value.kind == "servicio_no_disponible"
    assert "encendida" in err.value.user_message


def test_limite_de_llamadas(tmp_path: Path) -> None:
    health = {"status": "ok", "model_loaded": True, "device": "cpu", "model": "mobilenet_lstm"}
    tools = _tools(lambda r: httpx.Response(200, json=health), tmp_path, max_calls=2)
    tools.estado_servicio()
    tools.estado_servicio()
    with pytest.raises(ToolError) as err:
        tools.estado_servicio()
    assert err.value.kind == "limite"


def test_consultar_metricas_resume_el_reporte(tmp_path: Path) -> None:
    report = {"model": "mobilenet_lstm", "n_test": 400,
              "final": {"accuracy": 0.73, "f1_macro": 0.727,
                        "recall_per_class": {}, "precision_per_class": {}}}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["model"] == "interior"
        return httpx.Response(200, json=report)

    result = _tools(handler, tmp_path).consultar_metricas("interior")
    assert result["exactitud"] == 0.73 and result["clips_de_prueba"] == 400


def test_registrar_incidente_exige_aprobacion(tmp_path: Path) -> None:
    tools = _tools(lambda r: httpx.Response(200), tmp_path)
    tramos = [{"inicio_s": 2.0, "fin_s": 4.0, "probabilidad": 0.8}]
    with pytest.raises(ToolError) as err:
        tools.registrar_incidente("run-1", tramos, "", aprobado=False)
    assert err.value.kind == "sin_aprobacion"
    assert not (tmp_path / "incidentes.jsonl").exists()

    tools.registrar_incidente("run-1", tramos, "revisado", aprobado=True)
    saved = json.loads((tmp_path / "incidentes.jsonl").read_text(encoding="utf-8"))
    assert saved["run_id"] == "run-1" and saved["tramos"] == tramos


def test_dispatch_rechaza_herramientas_no_permitidas(tmp_path: Path) -> None:
    tools = _tools(lambda r: httpx.Response(200), tmp_path)
    with pytest.raises(ToolError) as err:
        dispatch(tools, "registrar_incidente", {}, None)
    assert err.value.kind == "herramienta_no_permitida"


def test_dispatch_inyecta_el_video_del_usuario(tmp_path: Path, video: str) -> None:
    tools = _tools(lambda r: httpx.Response(200, json=PREDICT_OK), tmp_path)
    result = dispatch(tools, "analizar_video", {"modo": "peleas"}, video)
    assert result["veredicto"] == "sospechoso"
