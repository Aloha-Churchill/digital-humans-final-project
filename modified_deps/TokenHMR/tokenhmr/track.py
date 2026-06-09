import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig
# import argparse

from phalp.configs.base import FullConfig
from phalp.models.hmar.hmr import HMR2018Predictor
from phalp.trackers.PHALP import PHALP
from phalp.utils import get_pylogger

warnings.filterwarnings('ignore')

log = get_pylogger(__name__)

class TokenHMRPredictor(HMR2018Predictor):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        # Setup our new model
        from lib.models import load_tokenhmr

        # Load checkpoints
        model, _ = load_tokenhmr(checkpoint_path=cfg.checkpoint, \
                                 model_cfg=cfg.model_config, \
                                 is_train_state=False, is_demo=True)

        self.model = model
        self.model.eval()

    def forward(self, x):
        hmar_out = self.hmar_old(x)
        batch = {
            'img': x[:,:3,:,:],
            'mask': (x[:,3,:,:]).clip(0,1),
        }
        model_out = self.model(batch)

        # Overriding the SMPL params with the TokenHMR params
        out = hmar_out | {
            'pose_smpl': model_out['pred_smpl_params'],
            'pred_cam': model_out['pred_cam'],
        }
        return out

class PHALP_Prime_TokenHMR(PHALP):
    def __init__(self, cfg):
        super().__init__(cfg)

    def setup_hmr(self):
        self.HMAR = TokenHMRPredictor(self.cfg)

_TOKENHMR_DATA = Path(__file__).resolve().parent.parent / "data" / "checkpoints"

@dataclass
class Human4DConfig(FullConfig):
    checkpoint: str = str(_TOKENHMR_DATA / "tokenhmr_model_latest.ckpt")
    model_config: str = str(_TOKENHMR_DATA / "model_config.yaml")

cs = ConfigStore.instance()
cs.store(name="config", node=Human4DConfig)

@hydra.main(version_base="1.2", config_name="config")
def main(cfg: DictConfig) -> Optional[float]:

    """Main function for running the PHALP tracker."""

    # ViTDet-H is PHALP's default detector but requires ~3.5 GB VRAM on top of
    # TokenHMR, exceeding 6 GB GPUs.  Switch to the lighter maskrcnn detector
    # unless the user explicitly overrides via CLI (phalp.detector=vitdet).
    from omegaconf import OmegaConf
    OmegaConf.set_struct(cfg, False)
    if cfg.phalp.detector == "vitdet":
        cfg.phalp.detector = "maskrcnn"
        log.info("Detector overridden: vitdet → maskrcnn (fits 6 GB GPU). "
                 "Pass phalp.detector=vitdet to force ViTDet-H.")
    OmegaConf.set_struct(cfg, True)

    phalp_tracker = PHALP_Prime_TokenHMR(cfg)

    phalp_tracker.track()

if __name__ == "__main__":
    main()
