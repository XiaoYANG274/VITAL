from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {"PURE", "UBFC", "BUAA", "VIPL"}


def test_four_leave_one_domain_out_configs():
    configs = sorted((ROOT / "configs" / "data").glob("target_*.yaml"))
    assert len(configs) == 4
    targets = set()
    for path in configs:
        config = yaml.safe_load(path.read_text())
        sources = {row["domain"] for row in config["sources"]}
        target = config["target"]["domain"]
        targets.add(target)
        assert len(sources) == 3
        assert target not in sources
        assert sources | {target} == DOMAINS
    assert targets == DOMAINS


def test_trainers_never_reference_target_split():
    for name in ("factorizephys.py", "projector.py", "stage1.py", "stage2.py"):
        text = (ROOT / "vital" / "trainers" / name).read_text()
        assert "data.target" not in text
        assert "[\"target\"]" not in text
