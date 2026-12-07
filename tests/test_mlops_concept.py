"""Tests del ejemplo de concept drift (mlops/concept_drift.py)."""

import numpy as np

from mlops.concept_drift import DDM, first_index, relabel


def _run(errors: list[bool]) -> DDM:
    detector = DDM()
    for error in errors:
        detector.update(error)
    return detector


def test_ddm_estable_si_la_tasa_de_error_no_cambia() -> None:
    rng = np.random.default_rng(0)
    detector = _run(list(rng.random(400) < 0.25))
    assert "drift" not in detector.history


def test_ddm_detecta_cuando_suben_los_errores() -> None:
    rng = np.random.default_rng(0)
    errors = list(rng.random(200) < 0.2) + list(rng.random(200) < 0.7)
    detector = _run(errors)
    drift_at = first_index(detector.history, "drift")
    assert drift_at is not None and 200 <= drift_at < 260
    warning_at = first_index(detector.history, "warning")
    assert warning_at is not None and warning_at <= drift_at


def test_ddm_no_avisa_antes_del_minimo_de_muestras() -> None:
    detector = _run([False] * 10 + [True] * 19)
    assert set(detector.history) == {"estable"}


def test_relabel_solo_cambia_fight_despues_del_cambio() -> None:
    labels = np.array([1, 0, 1, 1, 0, 1])
    assert relabel(labels, 3).tolist() == [1, 0, 1, 0, 0, 0]
    assert labels.tolist() == [1, 0, 1, 1, 0, 1]  # no modifica el original
