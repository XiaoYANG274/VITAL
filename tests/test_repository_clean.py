from pathlib import Path

from vital.models.factorizephys import resolve_toolbox_root


ROOT = Path(__file__).resolve().parents[1]


def test_no_weights_logs_or_training_records_are_shipped():
    forbidden_suffixes = {".pt", ".pth", ".safetensors", ".ckpt", ".log", ".pid", ".csv"}
    offenders = [
        path.relative_to(ROOT)
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden_suffixes
    ]
    assert offenders == []


def test_no_current_hpc_absolute_paths():
    for directory in ("vital", "scripts", "configs"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".toml"}:
                assert "/hpc2hdd/" not in path.read_text(encoding="utf-8")


def test_missing_factorizephys_dependency_has_actionable_error(monkeypatch):
    monkeypatch.delenv("FACTORIZYPHYS_ROOT", raising=False)
    try:
        resolve_toolbox_root()
    except FileNotFoundError as error:
        assert "FACTORIZYPHYS_ROOT" in str(error)
        assert "README.md" in str(error)
    else:
        raise AssertionError("missing external dependency was accepted")
