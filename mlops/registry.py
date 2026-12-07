"""Acceso al Model Registry de MLflow: de un modelo registrado a su checkpoint.

El despliegue y los ejemplos de drift no eligen un archivo .pt a mano: piden
una version del modelo `vigia-peleas` y de ahi sale el checkpoint exacto de
esa corrida. Asi cada prediccion se puede rastrear hasta su entrenamiento.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow import MlflowClient

from mlops.train import REGISTERED_MODEL, TRACKING_URI


def resolve_version(client: MlflowClient, name: str, version: str) -> str:
    """Convierte "latest" en el numero de la ultima version registrada.

    Raises:
        ValueError: si el modelo no tiene versiones.
    """
    if version != "latest":
        return version
    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        raise ValueError(f"El modelo {name} no tiene versiones: entrenar con mlops.train.")
    return str(max(int(v.version) for v in versions))


def download_checkpoint(dest: Path, name: str = REGISTERED_MODEL, version: str = "latest",
                        tracking_uri: str = TRACKING_URI) -> tuple[Path, dict]:
    """Descarga el checkpoint de una version registrada.

    Args:
        dest: carpeta donde dejar el archivo.
        name: nombre del modelo en el registro.
        version: numero de version o "latest".
        tracking_uri: servidor o base de MLflow.

    Returns:
        La ruta del checkpoint y los datos de procedencia (version, run_id,
        commit de git, metricas de test) para anotarlos donde se use.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    number = resolve_version(client, name, version)
    model_version = client.get_model_version(name, number)
    run = client.get_run(model_version.run_id)
    # El checkpoint se guardo en la carpeta "checkpoint" de la corrida.
    folder = mlflow.artifacts.download_artifacts(run_id=run.info.run_id,
                                                 artifact_path="checkpoint",
                                                 dst_path=str(dest))
    checkpoint = next(Path(folder).glob("*.pt"))
    provenance = {
        "modelo": name,
        "version": number,
        "run_id": run.info.run_id,
        "git_commit": run.data.tags.get("git_commit"),
        "test_accuracy": run.data.metrics.get("test_accuracy"),
        "test_f1_macro": run.data.metrics.get("test_f1_macro"),
    }
    return checkpoint, provenance
