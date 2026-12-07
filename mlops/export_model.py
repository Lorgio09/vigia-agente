"""Exporta una version del Model Registry de MLflow para la imagen de Docker.

La API de Vigia lee de artifacts/ un checkpoint y sus metricas de prueba. Este
script los saca de MLflow (no de una carpeta suelta) y agrega
`modelo_desplegado.json`, con la version, la corrida y el commit de git del
entrenamiento. La API lo expone en GET /model_info: asi, con el sistema
desplegado, se puede saber exactamente que modelo esta respondiendo.

Uso (desde la raiz del repo):
    python -m mlops.export_model --version 1
    docker build -f deploy/api.Dockerfile -t vigia-api:v1 .
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch

from mlops.registry import download_checkpoint
from mlops.train import TRACKING_URI

DEST = Path("deploy") / "model"
# La API carga el modo peleas desde este nombre fijo (api/modes.py).
API_MODEL_NAME = "mobilenet_lstm"


def build_metrics_report(report: dict, params: dict, provenance: dict) -> dict:
    """Arma metrics_<modelo>.json en el formato que valida la API.

    La API exige `final.confusion_matrix` para anunciar el modo como
    disponible (api/modes.py); `final` son las metricas de test de la corrida.
    """
    return {
        "model": API_MODEL_NAME,
        "device": params.get("device", "cpu"),
        "evaluated_on": (f"test: {params.get('test_clips')} clips de val/ "
                         f"(subset en CPU, corrida MLflow {provenance['run_id']})"),
        "n_test": int(params.get("test_clips", 0)),
        "class_names": report["classes"],
        "best_epoch": report["best_epoch"],
        "final": report["test"],
        "mlflow": provenance,
    }


def main() -> int:
    """Descarga checkpoint y reporte de una version y los deja en deploy/model/."""
    parser = argparse.ArgumentParser(description="Exporta un modelo registrado para Docker")
    parser.add_argument("--version", default="latest", help="Version de vigia-peleas.")
    parser.add_argument("--dest", default=str(DEST))
    args = parser.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint, provenance = download_checkpoint(Path(tmp), version=args.version)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("model_name") != API_MODEL_NAME:
            raise SystemExit(f"La version {provenance['version']} es {saved.get('model_name')}; "
                             f"la API sirve el modo peleas con {API_MODEL_NAME}.")
        shutil.copy(checkpoint, dest / f"model_{API_MODEL_NAME}.pt")

        mlflow.set_tracking_uri(TRACKING_URI)
        run = mlflow.MlflowClient().get_run(provenance["run_id"])
        report_path = mlflow.artifacts.download_artifacts(
            run_id=provenance["run_id"], artifact_path="reporte.json", dst_path=tmp)
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))

    metrics = build_metrics_report(report, run.data.params, provenance)
    (dest / f"metrics_{API_MODEL_NAME}.json").write_text(json.dumps(metrics, indent=2),
                                                        encoding="utf-8")
    deployed = {**provenance, "corrida": run.info.run_name,
                "exportado_en": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (dest / "modelo_desplegado.json").write_text(json.dumps(deployed, indent=2),
                                                 encoding="utf-8")
    print(f"Exportada la version {provenance['version']} (corrida {run.info.run_name}) "
          f"en {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
