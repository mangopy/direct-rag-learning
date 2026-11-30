import os
from pathlib import Path
import sys

# Support the documented `python src/run.py` and torchrun entry points.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def set_seed(seed: int):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if using multiple gpus
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    procedure = os.environ.get("PROCEDURE")
    if procedure == "weight":
        # Weight construction is deterministic and does not need model libraries.
        from src.prepare import re_weighted

        re_weighted()
    elif procedure in ("prepare", "offpolicy", "train"):
        set_seed(42)
        if procedure == "train":
            from src.tuning import train

            train()
        elif procedure == "offpolicy":
            from src.prepare import offpolicy

            offpolicy()
        else:
            from src.prepare import run_data_prepare

            run_data_prepare()
    else:
        raise ValueError(
            f"Unknown PROCEDURE {procedure!r}; expected prepare, offpolicy, train, or weight."
        )


if __name__ == "__main__":
    main()
