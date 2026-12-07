"""Ejemplo de data drift: ¿los videos nuevos se parecen a los de entrenamiento?

Data drift es un cambio en la distribucion de las ENTRADAS, P(X), sin mirar
las etiquetas. Se detecta comparando caracteristicas de un conjunto de
referencia (clips de entrenamiento) con las del conjunto actual.

Escenarios (los dos ultimos son SIMULADOS sobre los mismos clips de val/):
    control          clips de val/ sin cambios: no deberia haber drift
    camara_nocturna  imagen oscurecida y con ruido (camara de noche)
    baja_resolucion  frames reducidos a 160x120 (camara barata o de lejos)

Por cada caracteristica se aplican dos pruebas:
    KS   prueba de Kolmogorov-Smirnov de dos muestras (scipy): ¿salen las dos
         muestras de la misma distribucion? Drift si p < 0,01 (0,05 / 5
         caracteristicas, correccion de Bonferroni).
    PSI  Population Stability Index: cuanto se movio la masa entre deciles de
         la referencia. Regla usual: < 0,1 estable, 0,1-0,2 moderado, > 0,2
         cambio importante.

Ademas se pasa el modelo registrado en MLflow por cada escenario: el drift
importa si cambia las predicciones o la exactitud.

Uso (desde la raiz del repo):
    python -m mlops.data_drift --dataset-path ../Security/data/raw/rwf2000_ariany
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Callable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

from mlops.registry import download_checkpoint
from mlops.train import TRACKING_URI
from src.models.dataset import VideoDataset
from src.models.model import load_checkpoint
from src.models.train import _stratified_subset
from src.preprocessing import extract_frames, normalize_frames, resize_and_convert, to_tensor

logger = logging.getLogger("mlops.data_drift")

EXPERIMENT = "vigia-drift"
FEATURES = ("brillo", "contraste", "nitidez", "movimiento", "alto_px")
KS_ALPHA = 0.05 / len(FEATURES)  # Bonferroni: 5 pruebas a la vez
PSI_ALERT = 0.2
OUTPUT_DIR = Path("docs") / "mlops" / "data_drift"


# --- Escenarios: transformaciones sobre los frames BGR de un clip ----------

def night_camera(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simula una camara nocturna: 30 % del brillo y ruido gaussiano."""
    dark = frames.astype(np.float32) * 0.3 + rng.normal(0, 8, frames.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def low_resolution(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simula una camara de 160x120: el modelo luego la agranda a 224 y pierde detalle."""
    return np.stack([cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA) for f in frames])


SCENARIOS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "control": lambda frames, rng: frames,
    "camara_nocturna": night_camera,
    "baja_resolucion": low_resolution,
}


# --- Caracteristicas y pruebas ---------------------------------------------

def clip_features(frames: np.ndarray) -> dict[str, float]:
    """Cinco numeros que resumen un clip, sin usar el modelo.

    La nitidez y el movimiento se miden sobre frames llevados a 224x224 (lo
    que ve el modelo), para que no dependan del tamano original.

    Args:
        frames: arreglo (T, alto, ancho, 3) BGR uint8.
    """
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    small = np.stack([cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA) for g in gray])
    return {
        "brillo": float(gray.mean()),
        "contraste": float(gray.std()),
        # Varianza del laplaciano: alta con bordes definidos, baja si borroso.
        "nitidez": float(np.mean([cv2.Laplacian(s, cv2.CV_32F).var() for s in small])),
        # Diferencia media entre frames consecutivos: cuanto se mueve la escena.
        "movimiento": float(np.abs(np.diff(small, axis=0)).mean()),
        "alto_px": float(frames.shape[1]),
    }


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index con deciles de la referencia.

    PSI = suma de (actual% - ref%) * ln(actual% / ref%) por intervalo. Los
    bordes son los deciles de la referencia, mas un intervalo abierto por
    debajo del minimo y otro por encima: asi un valor actual fuera del rango
    de la referencia (un clip de 120 px si la referencia empieza en 240) cae
    en un intervalo propio y se nota. np.unique quita bordes repetidos cuando
    la caracteristica toma pocos valores, como la altura en pixeles.
    """
    quantiles = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges = np.concatenate([[-np.inf], quantiles, [np.inf]])
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    # Un intervalo vacio daria log(0): se le asigna una fraccion minima.
    ref_pct, cur_pct = np.clip(ref_pct, 1e-4, None), np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """KS y PSI por caracteristica; drift si KS rechaza con p < KS_ALPHA.

    Returns:
        Una fila por caracteristica: medias, estadistico y p de KS, PSI y drift.
    """
    rows = []
    for feature in FEATURES:
        ref, cur = reference[feature].to_numpy(), current[feature].to_numpy()
        test = ks_2samp(ref, cur)
        rows.append({
            "caracteristica": feature,
            "media_ref": ref.mean(), "media_actual": cur.mean(),
            "ks": test.statistic, "p_valor": test.pvalue, "psi": psi(ref, cur),
            "drift": bool(test.pvalue < KS_ALPHA),
        })
    return pd.DataFrame(rows)


# --- Modelo ----------------------------------------------------------------

def predict_fight(model: torch.nn.Module, frames: np.ndarray) -> float:
    """Probabilidad de Fight con el mismo pipeline que la API (pasos 3.2-3.5)."""
    tensor = to_tensor(normalize_frames(resize_and_convert(frames))).unsqueeze(0)
    with torch.no_grad():
        return float(model(tensor).softmax(dim=1)[0, 1])


def plot_scenario(reference: pd.DataFrame, current: pd.DataFrame, table: pd.DataFrame,
                  title: str, path: Path) -> None:
    """Histogramas superpuestos (referencia vs actual) de cada caracteristica."""
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(16, 3))
    for ax, feature in zip(axes, FEATURES):
        row = table.set_index("caracteristica").loc[feature]
        ax.hist(reference[feature], bins=20, alpha=.55, label="referencia (train)")
        ax.hist(current[feature], bins=20, alpha=.55, label="actual")
        ax.set_title(f"{feature}\nKS p={row.p_valor:.1g} · PSI={row.psi:.2f}"
                     + (" · DRIFT" if row.drift else ""), fontsize=9,
                     color="tab:red" if row.drift else "black")
    axes[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    """Calcula caracteristicas, prueba drift por escenario y lo registra en MLflow."""
    parser = argparse.ArgumentParser(description="Ejemplo de data drift")
    parser.add_argument("--dataset-path", default="data/raw/rwf2000")
    parser.add_argument("--n-clips", type=int, default=100)
    parser.add_argument("--model-version", default="latest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = np.random.default_rng(args.seed)

    train = VideoDataset(args.dataset_path, split="train")
    val = VideoDataset(args.dataset_path, split="val")
    reference_clips = [train.samples[i] for i in
                       _stratified_subset(train, args.n_clips, args.seed).indices]
    current_clips = [val.samples[i] for i in
                     _stratified_subset(val, args.n_clips, args.seed).indices]

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint, provenance = download_checkpoint(Path(tmp), version=args.model_version)
        model = load_checkpoint(checkpoint, device="cpu").eval()

    logger.info("Referencia: %d clips de train/", len(reference_clips))
    reference = pd.DataFrame([clip_features(extract_frames(str(p))) for p, _ in reference_clips])

    # Cada clip actual se decodifica una vez y se transforma para cada escenario.
    rows: dict[str, list[dict]] = {name: [] for name in SCENARIOS}
    for n, (path, label) in enumerate(current_clips, start=1):
        frames = extract_frames(str(path))
        for name, transform in SCENARIOS.items():
            altered = transform(frames, rng)
            rows[name].append({**clip_features(altered), "label": label,
                               "p_fight": predict_fight(model, altered)})
        if n % 20 == 0:
            logger.info("Clips actuales procesados: %d/%d", n, len(current_clips))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    summary = []
    with mlflow.start_run(run_name="data-drift") as parent:
        mlflow.log_params({"n_referencia": len(reference), "n_actual": len(current_clips),
                           "ks_alpha": KS_ALPHA, "psi_alerta": PSI_ALERT, "seed": args.seed,
                           **{f"modelo_{k}": v for k, v in provenance.items()}})
        for name in SCENARIOS:
            current = pd.DataFrame(rows[name])
            table = detect_drift(reference, current)
            accuracy = float(((current.p_fight >= 0.5).astype(int) == current.label).mean())
            plot_path = OUTPUT_DIR / f"{name}.png"
            plot_scenario(reference, current, table, f"Escenario: {name}", plot_path)
            table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_param("escenario", name)
                for _, r in table.iterrows():
                    mlflow.log_metrics({f"ks_p_{r.caracteristica}": r.p_valor,
                                        f"psi_{r.caracteristica}": r.psi})
                mlflow.log_metrics({"caracteristicas_con_drift": int(table.drift.sum()),
                                    "exactitud_modelo": accuracy,
                                    "p_fight_media": float(current.p_fight.mean())})
                mlflow.log_artifact(str(plot_path))
                mlflow.log_artifact(str(OUTPUT_DIR / f"{name}.csv"))
            summary.append({"escenario": name, "con_drift": ", ".join(
                table.loc[table.drift, "caracteristica"]) or "ninguna",
                "exactitud": accuracy, "p_fight_media": float(current.p_fight.mean())})
            logger.info("%s: drift en %s | exactitud %.3f", name, summary[-1]["con_drift"],
                        accuracy)
        pd.DataFrame(summary).to_csv(OUTPUT_DIR / "resumen.csv", index=False)
        mlflow.log_artifact(str(OUTPUT_DIR / "resumen.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
