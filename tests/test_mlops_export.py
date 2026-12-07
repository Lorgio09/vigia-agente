"""Tests de mlops/export_model.py y del endpoint GET /model_info."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api import main as api_main
from api import model_loader
from mlops.export_model import build_metrics_report

REPORT = {"classes": ["NonFight", "Fight"], "best_epoch": 2,
          "test": {"accuracy": 0.64, "f1_macro": 0.638,
                   "confusion_matrix": [[28, 22], [14, 36]],
                   "recall_per_class": {"NonFight": 0.56, "Fight": 0.72},
                   "precision_per_class": {"NonFight": 0.67, "Fight": 0.62}}}
PROVENANCE = {"modelo": "vigia-peleas", "version": "1", "run_id": "abc123"}


def test_reporte_con_el_formato_que_valida_la_api() -> None:
    metrics = build_metrics_report(REPORT, {"test_clips": "100", "device": "cpu"}, PROVENANCE)
    # api/modes.py exige final.confusion_matrix como lista para dar el modo por disponible.
    assert isinstance(metrics["final"]["confusion_matrix"], list)
    assert metrics["model"] == "mobilenet_lstm" and metrics["n_test"] == 100
    assert metrics["mlflow"]["run_id"] == "abc123" and "abc123" in metrics["evaluated_on"]


def test_model_info_devuelve_la_procedencia(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(model_loader, "ARTIFACTS_DIR", tmp_path)
    (tmp_path / "modelo_desplegado.json").write_text(json.dumps(PROVENANCE), encoding="utf-8")
    response = TestClient(api_main.app).get("/model_info")
    assert response.status_code == 200 and response.json()["version"] == "1"


def test_model_info_sin_exportar_da_404(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(model_loader, "ARTIFACTS_DIR", tmp_path)
    assert TestClient(api_main.app).get("/model_info").status_code == 404
