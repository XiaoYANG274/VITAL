import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
from omegaconf import DictConfig

from vital.trainers import ProjectorPretrainer


@hydra.main(version_base=None, config_path="../configs", config_name="projector")
def main(cfg: DictConfig):
    ProjectorPretrainer(cfg).train()


if __name__ == "__main__":
    main()
