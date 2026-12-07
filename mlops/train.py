"""Entrenamiento en CPU con trazabilidad completa en MLflow.

Reutiliza las piezas del entrenamiento del grupo (scripts/train_local_cpu.py y
src/models/train.py): mismo modelo, mismo preprocesamiento, mismo split por
video fuente. Lo nuevo es que cada corrida queda en MLflow con:

- parametros (hiperparametros, tamanos del subset, semilla, frames, version
  de torch) y etiquetas (commit de git, copia del dataset);
- metricas por epoca (loss y F1 del val interno) y metricas finales de test;
- artefactos: matriz de confusion, curva de entrenamiento, log, reporte JSON
  y la lista exacta de clips de cada particion con su hash (linaje de datos);
- el modelo, registrado en el Model Registry como `vigia-peleas`.

Uso (desde la raiz del repo):
    python -m mlops.train --dataset-path ../Security/data/raw/rwf2000_ariany
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # http://localhost:5000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: los graficos solo se guardan como PNG
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, TensorSpec
from torch import nn
from torch.utils.data import DataLoader, Subset

from scripts.train_local_cpu import _train_epoch
from src.models.dataset import VideoDataset, split_by_source
from src.models.metrics import compute_metrics
from src.models.model import MODEL_NAMES, build_model, load_checkpoint, save_checkpoint
from src.models.train import INTERNAL_VAL_FRACTION, _run_epoch, _stratified_subset, set_seed
from src.preprocessing import IMAGE_SIZE, N_FRAMES, VideoPreprocessor

logger = logging.getLogger("mlops.train")

# SQLite y no la carpeta mlruns/ sola: el Model Registry de MLflow necesita
# una base de datos. Se cambia con la variable MLFLOW_TRACKING_URI.
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "vigia-peleas"
REGISTERED_MODEL = "vigia-peleas"

# Contrato del modelo registrado: entra un lote de clips de 16 frames RGB de
# 224x224 ya normalizados y salen 2 logits (NonFight, Fight). Se declara a
# mano porque un ejemplo de entrada real pesaria megas dentro de MLflow.
MODEL_SIGNATURE = ModelSignature(
    inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, N_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE))]),
    outputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 2))]),
)


def parse_args() -> argparse.Namespace:
    """Mismos valores por defecto que la corrida en CPU del grupo."""
    parser = argparse.ArgumentParser(description="Entrena en CPU y registra en MLflow.")
    parser.add_argument("--model", default="mobilenet_lstm", choices=MODEL_NAMES)
    parser.add_argument("--dataset-path", default="data/raw/rwf2000",
                        help="Raiz de RWF-2000 (train/ y val/ adentro).")
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None, help="Nombre de la corrida en MLflow.")
    parser.add_argument("--no-register", action="store_true",
                        help="No registrar el modelo (para corridas de prueba).")
    return parser.parse_args()


def git_state() -> dict[str, str]:
    """Commit actual y si habia cambios sin commitear al entrenar.

    El commit solo describe el codigo real si el arbol estaba limpio; si no,
    `git_sucio` lo avisa en MLflow en vez de dar una trazabilidad falsa.
    """
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "desconocido", "git_sucio": "desconocido"}
    return {"git_commit": commit, "git_sucio": str(bool(dirty)).lower()}


def write_split_manifest(splits: dict[str, list[tuple[Path, int]]], classes: list[str],
                         path: Path) -> str:
    """Guarda que clips cayeron en cada particion y devuelve el hash de la lista.

    Es el linaje de los datos: con este CSV se sabe exactamente con que clips
    se entreno y se evaluo. Se guarda el nombre del archivo, no la ruta
    completa (la ruta incluye el usuario de la maquina). El hash permite
    comprobar de un vistazo si dos corridas usaron los mismos clips.
    """
    rows = sorted((split, Path(p).name, classes[label])
                  for split, samples in splits.items() for p, label in samples)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["particion", "clip", "clase"])
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot_confusion(matrix: list[list[int]], classes: list[str], path: Path) -> None:
    """Matriz de confusion del test como imagen (filas: real, columnas: predicho)."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Greens")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=14)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(history: list[dict], path: Path) -> None:
    """Loss de entrenamiento y validacion, y F1 del val interno, por epoca."""
    epochs = [h["epoch"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    left.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    left.plot(epochs, [h["val_loss"] for h in history], marker="o", label="val interno")
    left.set_title("Loss")
    left.set_xlabel("Época")
    left.legend()
    right.plot(epochs, [h["f1_macro"] for h in history], marker="o", color="tab:green")
    right.set_title("F1 macro (val interno)")
    right.set_xlabel("Época")
    right.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    """Entrena con early stopping, evalua en test y registra todo en MLflow."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    set_seed(args.seed)
    device = torch.device("cpu")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # Particiones: igual que train_local_cpu.py (subset balanceado de train/,
    # val interno separado por video fuente, test de val/).
    train_dataset = VideoDataset(args.dataset_path, split="train")
    internal_dataset = VideoDataset(args.dataset_path, split="train",
                                    preprocessor=VideoPreprocessor(train=False))
    test_dataset = VideoDataset(args.dataset_path, split="val")
    subset_idx = _stratified_subset(train_dataset, args.train_size, args.seed).indices
    subset_samples = [train_dataset.samples[i] for i in subset_idx]
    train_pos, val_pos = split_by_source(subset_samples, INTERNAL_VAL_FRACTION, args.seed)
    train_idx = [subset_idx[i] for i in train_pos]
    val_idx = [subset_idx[i] for i in val_pos]
    test_subset = _stratified_subset(test_dataset, args.test_size, args.seed)
    classes = train_dataset.classes

    train_loader = DataLoader(Subset(train_dataset, train_idx),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(internal_dataset, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(test_subset, batch_size=args.batch_size)

    model = build_model(args.model, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                           factor=0.5, patience=1)

    with mlflow.start_run(run_name=args.run_name) as run, \
            tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        # El log de la corrida tambien va como artefacto.
        log_path = tmp / "train.log"
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(handler)

        splits = {
            "train": [train_dataset.samples[i] for i in train_idx],
            "val_interno": [train_dataset.samples[i] for i in val_idx],
            "test": [test_dataset.samples[i] for i in test_subset.indices],
        }
        manifest_hash = write_split_manifest(splits, classes, tmp / "particiones.csv")

        mlflow.log_params({
            "model": args.model, "train_clips": len(train_idx), "val_clips": len(val_idx),
            "test_clips": len(test_subset), "batch_size": args.batch_size,
            "epochs_max": args.epochs, "lr": args.lr, "patience": args.patience,
            "seed": args.seed, "n_frames": N_FRAMES, "image_size": IMAGE_SIZE,
            "optimizer": "Adam", "scheduler": "ReduceLROnPlateau(max, 0.5, 1)",
            "torch": torch.__version__, "device": str(device),
        })
        mlflow.set_tags({
            **git_state(),
            "dataset": Path(args.dataset_path).name,
            "dataset_manifest_sha256": manifest_hash,
            "autor": "Lorgio",
        })
        logger.info("Corrida MLflow %s: %d train, %d val interno, %d test",
                    run.info.run_id, len(train_idx), len(val_idx), len(test_subset))

        checkpoint = tmp / f"model_{args.model}.pt"
        best_f1, best_epoch, history = -1.0, 0, []
        t_start = time.time()
        for epoch in range(1, args.epochs + 1):
            t_epoch = time.time()
            train_loss = _train_epoch(model, train_loader, criterion, optimizer, epoch)
            val_loss, y_true, y_pred, _ = _run_epoch(model, val_loader, criterion, None,
                                                     device, desc=f"Epoch {epoch} val")
            metrics = compute_metrics(y_true, y_pred, class_names=classes)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "f1_macro": metrics["f1_macro"]})
            # step=epoch: MLflow dibuja la curva de cada metrica por epoca.
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss,
                                "val_accuracy": metrics["accuracy"],
                                "val_f1_macro": metrics["f1_macro"],
                                "lr_actual": optimizer.param_groups[0]["lr"],
                                "epoch_seconds": time.time() - t_epoch}, step=epoch)
            scheduler.step(metrics["f1_macro"])
            if metrics["f1_macro"] > best_f1:
                best_f1, best_epoch = metrics["f1_macro"], epoch
                save_checkpoint(model, args.model, checkpoint)
            if epoch - best_epoch >= args.patience:
                logger.info("Early stopping en la epoca %d (mejor: %d)", epoch, best_epoch)
                break
        train_seconds = time.time() - t_start

        # Test una sola vez, con el mejor checkpoint (no con el ultimo).
        best_model = load_checkpoint(checkpoint, device="cpu")
        t_test = time.time()
        test_loss, y_true, y_pred, _ = _run_epoch(best_model, test_loader, criterion, None,
                                                  device, desc="Test")
        test_seconds = time.time() - t_test
        test = compute_metrics(y_true, y_pred, class_names=classes)
        suspicious = classes[1]
        mlflow.log_metrics({
            "test_accuracy": test["accuracy"], "test_f1_macro": test["f1_macro"],
            "test_recall_fight": test["recall_per_class"][suspicious],
            "test_precision_fight": test["precision_per_class"][suspicious],
            "test_loss": test_loss, "best_epoch": best_epoch, "best_val_f1": best_f1,
            "train_seconds": train_seconds,
            "inference_ms_por_clip": 1000 * test_seconds / max(len(y_true), 1),
        })

        report = {"model": args.model, "run_id": run.info.run_id, "classes": classes,
                  "best_epoch": best_epoch, "history": history, "test": test}
        (tmp / "reporte.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        plot_confusion(test["confusion_matrix"], classes, tmp / "matriz_confusion.png")
        plot_history(history, tmp / "curva_entrenamiento.png")
        logging.getLogger().removeHandler(handler)
        handler.close()
        for name in ("reporte.json", "matriz_confusion.png", "curva_entrenamiento.png",
                     "particiones.csv", "train.log"):
            mlflow.log_artifact(str(tmp / name))
        # El checkpoint en el formato que carga la API (load_checkpoint): es
        # el que se exporta para la imagen de Docker.
        mlflow.log_artifact(str(checkpoint), artifact_path="checkpoint")

        # Ademas, el modelo como objeto PyTorch con el codigo de src/ adentro,
        # registrado en el Model Registry con una version nueva por corrida.
        mlflow.pytorch.log_model(
            best_model, artifact_path="model", code_paths=["src"],
            signature=MODEL_SIGNATURE,
            registered_model_name=None if args.no_register else REGISTERED_MODEL,
        )
        logger.info("TEST acc=%.3f f1=%.3f recall_fight=%.3f | corrida %s",
                    test["accuracy"], test["f1_macro"],
                    test["recall_per_class"][suspicious], run.info.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
