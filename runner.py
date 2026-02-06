import hydra
import lightning as L
from omegaconf import DictConfig

from biod.trainer import run_hyperopt, run_model
from dotenv import load_dotenv
load_dotenv()

@hydra.main(config_path="config", config_name="config", version_base="1.1")
def main(cfg: DictConfig):
    run_hyperopt(cfg)

if __name__ == "__main__":
    L.seed_everything(42)
    main()