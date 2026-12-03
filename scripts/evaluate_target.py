import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
from omegaconf import DictConfig

from vital.evaluate import TargetEvaluator


@hydra.main(version_base=None, config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig):
    print(TargetEvaluator(cfg).run())


if __name__ == "__main__":
    main()
