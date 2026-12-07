"""Ejemplo de concept drift: los videos no cambian, cambia lo que es correcto.

Concept drift es un cambio en P(y|x): la misma entrada pasa a tener otra
etiqueta correcta. Las pruebas de data drift (que solo miran las entradas)
no lo ven; hay que vigilar los ERRORES del modelo con etiquetas que llegan
despues, por ejemplo las que confirma un operador.

Escenario SIMULADO: Vigia vigila un gimnasio de artes marciales. Hasta el
clip `--cambio`, el cliente quiere alertas de pelea. Desde ahi decide que las
peleas de sparring son normales: los clips Fight pasan a ser NonFight. Los
videos siguen siendo de la misma poblacion (clips de val/ de RWF-2000).

Detector: DDM (Drift Detection Method, Gama et al. 2004). Sigue la tasa de
error p y su desvio s = sqrt(p(1-p)/n); guarda el minimo de p + s. Avisa
(warning) si p + s >= p_min + 2 s_min y declara drift si p + s >= p_min + 3 s_min.

Para contrastar, sobre el mismo flujo se corre la prueba KS de data drift
(antes vs despues del cambio): no deberia detectar nada.

Uso (desde la raiz del repo):
    python -m mlops.concept_drift --dataset-path ../Security/data/raw/rwf2000_ariany
"""

from __future__ import annotations

import argparse
import logging
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from mlops.data_drift import EXPERIMENT, clip_features, detect_drift, predict_fight
from mlops.registry import download_checkpoint
from mlops.train import TRACKING_URI
from src.models.dataset import VideoDataset
from src.models.model import load_checkpoint
from src.preprocessing import extract_frames

logger = logging.getLogger("mlops.concept_drift")
OUTPUT_DIR = Path("docs") / "mlops" / "concept_drift"
WINDOW = 30  # clips por ventana para la exactitud movil del grafico


@dataclass
class DDM:
    """Drift Detection Method sobre un flujo de aciertos y errores.

    Attributes:
        min_samples: errores que hay que ver antes de poder avisar; con
            pocos datos p y s son muy inestables (el articulo usa 30).
        warning_level: cuantos desvios por encima del minimo es "warning".
        drift_level: cuantos desvios por encima del minimo es "drift".
    """

    min_samples: int = 30
    warning_level: float = 2.0
    drift_level: float = 3.0
    n: int = 0
    errors: int = 0
    p_min: float = math.inf
    s_min: float = math.inf
    history: list[str] = field(default_factory=list)

    def update(self, error: bool) -> str:
        """Agrega un resultado (True = el modelo se equivoco) y devuelve el estado.

        Returns:
            "estable", "warning" o "drift".
        """
        self.n += 1
        self.errors += int(error)
        p = self.errors / self.n
        s = math.sqrt(p * (1 - p) / self.n)
        state = "estable"
        if self.n >= self.min_samples:
            # El minimo se actualiza solo mientras el modelo mejora o se
            # mantiene: es la "mejor epoca" contra la que se compara.
            if p + s < self.p_min + self.s_min:
                self.p_min, self.s_min = p, s
            if p + s >= self.p_min + self.drift_level * self.s_min:
                state = "drift"
            elif p + s >= self.p_min + self.warning_level * self.s_min:
                state = "warning"
        self.history.append(state)
        return state


def relabel(labels: np.ndarray, change_at: int, fight: int = 1, normal: int = 0) -> np.ndarray:
    """Aplica el cambio de concepto: desde `change_at`, Fight pasa a NonFight."""
    new = labels.copy()
    new[change_at:][new[change_at:] == fight] = normal
    return new


def first_index(states: list[str], target: str, start: int = 0) -> int | None:
    """Primer indice desde `start` con el estado buscado, o None."""
    return next((i for i in range(start, len(states)) if states[i] == target), None)


def plot_stream(correct: np.ndarray, change_at: int, warning_at: int | None,
                drift_at: int | None, path: Path) -> None:
    """Exactitud movil del flujo, con el cambio real y el detectado."""
    rolling = pd.Series(correct.astype(float)).rolling(WINDOW, min_periods=WINDOW).mean()
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(rolling.index, rolling, label=f"exactitud (ventana de {WINDOW} clips)")
    ax.axvline(change_at, color="black", linestyle="--", label=f"cambio de concepto (clip {change_at})")
    if warning_at is not None:
        ax.axvline(warning_at, color="tab:orange", label=f"DDM warning (clip {warning_at})")
    if drift_at is not None:
        ax.axvline(drift_at, color="tab:red", label=f"DDM drift (clip {drift_at})")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Clip del flujo")
    ax.set_ylabel("Exactitud")
    ax.set_title("Concept drift: misma población de videos, otro criterio de etiqueta")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    """Arma el flujo, aplica el cambio de concepto, corre DDM y lo registra."""
    parser = argparse.ArgumentParser(description="Ejemplo de concept drift")
    parser.add_argument("--dataset-path", default="data/raw/rwf2000")
    # 50: deja 50 clips antes (DDM necesita 30 para estabilizarse) y 50 despues.
    parser.add_argument("--cambio", type=int, default=50, help="Clip donde cambia el concepto.")
    parser.add_argument("--model-version", default="latest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    val = VideoDataset(args.dataset_path, split="val")
    order = np.random.default_rng(args.seed).permutation(len(val.samples))
    # Archivos de 0 bytes: la copia local solo descargo los clips del subset
    # (los demas quedaron vacios para conservar la lista de nombres).
    stream = [val.samples[i] for i in order if Path(val.samples[i][0]).stat().st_size > 0]

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint, provenance = download_checkpoint(Path(tmp), version=args.model_version)
        model = load_checkpoint(checkpoint, device="cpu").eval()

    rows, skipped = [], []
    for n, (path, label) in enumerate(stream, start=1):
        # La copia local tiene algun clip danado: se salta y se anota, en vez
        # de cortar todo el flujo por un archivo.
        try:
            frames = extract_frames(str(path))
        except ValueError:
            skipped.append(Path(path).name)
            logger.warning("Clip ilegible, se salta: %s", Path(path).name)
            continue
        rows.append({**clip_features(frames), "label": label,
                     "p_fight": predict_fight(model, frames)})
        if n % 50 == 0:
            logger.info("Flujo: %d/%d clips", n, len(stream))
    data = pd.DataFrame(rows)
    # Se valida aca, con los clips que de verdad se pudieron leer.
    if not WINDOW <= args.cambio <= len(data) - WINDOW:
        raise SystemExit(f"Con {len(data)} clips legibles, --cambio debe estar entre "
                         f"{WINDOW} y {len(data) - WINDOW}.")

    predicted = (data.p_fight >= 0.5).astype(int).to_numpy()
    labels = relabel(data.label.to_numpy(), args.cambio)
    correct = predicted == labels
    detector = DDM()
    for ok in correct:
        detector.update(not ok)
    warning_at = first_index(detector.history, "warning", args.cambio)
    drift_at = first_index(detector.history, "drift", args.cambio)
    false_alarm = first_index(detector.history[:args.cambio], "drift")

    # Contraste: las entradas antes y despues del cambio son de la misma
    # poblacion, asi que la prueba de data drift no deberia encontrar nada.
    inputs_test = detect_drift(data.iloc[:args.cambio], data.iloc[args.cambio:])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = OUTPUT_DIR / "flujo.png"
    plot_stream(correct, args.cambio, warning_at, drift_at, plot_path)
    inputs_test.to_csv(OUTPUT_DIR / "data_drift_antes_despues.csv", index=False)
    pd.DataFrame({"clip": range(len(data)), "label_original": data.label,
                  "label_nueva": labels, "p_fight": data.p_fight.round(4),
                  "acierto": correct, "ddm": detector.history}).to_csv(
        OUTPUT_DIR / "flujo.csv", index=False)

    before, after = correct[:args.cambio].mean(), correct[args.cambio:].mean()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="concept-drift"):
        mlflow.log_params({"clips": len(data), "cambio_en": args.cambio,
                           "clips_ilegibles": ", ".join(skipped) or "ninguno",
                           "regla": "desde el cambio, Fight pasa a NonFight (sparring)",
                           "detector": "DDM(min=30, warning=2s, drift=3s)", "seed": args.seed,
                           **{f"modelo_{k}": v for k, v in provenance.items()}})
        mlflow.log_metrics({
            "exactitud_antes": float(before), "exactitud_despues": float(after),
            "ddm_warning_en": -1 if warning_at is None else warning_at,
            "ddm_drift_en": -1 if drift_at is None else drift_at,
            "retraso_deteccion": -1 if drift_at is None else drift_at - args.cambio,
            "falsas_alarmas_antes": 0 if false_alarm is None else 1,
            "data_drift_caracteristicas": int(inputs_test.drift.sum()),
        })
        for name in ("flujo.png", "flujo.csv", "data_drift_antes_despues.csv"):
            mlflow.log_artifact(str(OUTPUT_DIR / name))
    logger.info("Exactitud antes %.3f, despues %.3f | warning en %s, drift en %s | "
                "data drift en las entradas: %d caracteristicas", before, after, warning_at,
                drift_at, int(inputs_test.drift.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
