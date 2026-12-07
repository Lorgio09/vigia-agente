"""Tests de las funciones auxiliares de mlops/train.py (sin entrenar nada)."""

from pathlib import Path

from mlops.train import git_state, plot_confusion, plot_history, write_split_manifest

CLASSES = ["NonFight", "Fight"]


def _splits(root: Path) -> dict:
    return {
        "train": [(root / "train" / "Fight" / "a_0.avi", 1), (root / "train" / "NonFight" / "b_0.avi", 0)],
        "test": [(root / "val" / "Fight" / "c_0.avi", 1)],
    }


def test_manifiesto_sin_rutas_y_con_hash_estable(tmp_path: Path) -> None:
    first = write_split_manifest(_splits(Path("C:/Users/alguien/datos")), CLASSES, tmp_path / "a.csv")
    # Misma lista de clips en otra maquina: mismo hash, porque no guarda rutas.
    second = write_split_manifest(_splits(Path("/home/otro")), CLASSES, tmp_path / "b.csv")
    text = (tmp_path / "a.csv").read_text(encoding="utf-8")
    assert first == second and len(first) == 64
    assert "alguien" not in text
    assert "train,a_0.avi,Fight" in text


def test_manifiesto_cambia_si_cambian_los_clips(tmp_path: Path) -> None:
    splits = _splits(Path("/datos"))
    before = write_split_manifest(splits, CLASSES, tmp_path / "a.csv")
    splits["test"].append((Path("/datos/val/NonFight/d_0.avi"), 0))
    assert write_split_manifest(splits, CLASSES, tmp_path / "b.csv") != before


def test_graficos_se_guardan(tmp_path: Path) -> None:
    plot_confusion([[3, 1], [2, 4]], CLASSES, tmp_path / "cm.png")
    plot_history([{"epoch": 1, "train_loss": 0.7, "val_loss": 0.6, "f1_macro": 0.5},
                  {"epoch": 2, "train_loss": 0.5, "val_loss": 0.55, "f1_macro": 0.6}],
                 tmp_path / "h.png")
    assert (tmp_path / "cm.png").stat().st_size > 0 and (tmp_path / "h.png").stat().st_size > 0


def test_estado_de_git() -> None:
    state = git_state()
    assert set(state) == {"git_commit", "git_sucio"}
    assert state["git_sucio"] in {"true", "false", "desconocido"}
