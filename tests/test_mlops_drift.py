"""Tests del ejemplo de data drift (mlops/data_drift.py) con datos sinteticos."""

import numpy as np
import pandas as pd

from mlops.data_drift import (FEATURES, clip_features, detect_drift, low_resolution,
                              night_camera, psi)

RNG = np.random.default_rng(0)


def _frames(brightness: int = 120, h: int = 240, w: int = 320) -> np.ndarray:
    """Clip falso de 4 frames con textura aleatoria alrededor de un brillo."""
    noise = RNG.integers(-40, 40, size=(4, h, w, 3))
    return np.clip(brightness + noise, 0, 255).astype(np.uint8)


def test_psi_casi_cero_si_no_cambia_y_alto_si_se_desplaza() -> None:
    ref = RNG.normal(0, 1, 2000)
    assert psi(ref, RNG.normal(0, 1, 2000)) < 0.05
    assert psi(ref, RNG.normal(2, 1, 2000)) > 0.2


def test_psi_con_referencia_constante_no_falla() -> None:
    assert psi(np.full(50, 240.0), np.full(50, 120.0)) > 0.2


def test_detect_drift_solo_marca_la_caracteristica_que_cambio() -> None:
    ref = pd.DataFrame({f: RNG.normal(10, 1, 200) for f in FEATURES})
    cur = pd.DataFrame({f: RNG.normal(10, 1, 200) for f in FEATURES})
    cur["brillo"] = RNG.normal(4, 1, 200)
    table = detect_drift(ref, cur).set_index("caracteristica")
    assert table.loc["brillo", "drift"]
    assert not table.drop("brillo")["drift"].any()


def test_camara_nocturna_oscurece_y_conserva_la_forma() -> None:
    frames = _frames(150)
    dark = night_camera(frames, np.random.default_rng(1))
    assert dark.shape == frames.shape and dark.dtype == np.uint8
    assert clip_features(dark)["brillo"] < 0.5 * clip_features(frames)["brillo"]


def test_baja_resolucion_cambia_alto_y_nitidez() -> None:
    frames = _frames(120, h=720, w=1280)
    small = low_resolution(frames, np.random.default_rng(1))
    before, after = clip_features(frames), clip_features(small)
    assert small.shape[1:3] == (120, 160)
    assert after["alto_px"] == 120 and after["nitidez"] < before["nitidez"]


def test_clip_features_devuelve_las_cinco() -> None:
    assert set(clip_features(_frames())) == set(FEATURES)
