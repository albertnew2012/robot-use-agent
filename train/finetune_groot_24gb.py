"""Fine-tune GR00T N1.7 on a 24 GB card. Run it with the Python of the Isaac-GR00T repo, from that repo's folder.

Isaac-GR00T's own gr00t/experiment/launch_finetune.py is used as it is; only two settings that it fixes are changed
before training starts, because with them the job needs about 32 GB:
  - the frozen backbone is loaded in bfloat16 instead of float32            (LOAD_BF16=0 switches this off)
  - the optimizer is Adafactor, which keeps almost no state, instead of AdamW (OPTIM=adamw_torch gives AdamW back)
All arguments are those of launch_finetune.py.
"""
import os
import pathlib
import runpy
import sys

GROOT = pathlib.Path(os.environ.get("GROOT_REPO", pathlib.Path.home() / "Desktop/Isaac-GR00T"))
sys.path.insert(0, str(GROOT))

import gr00t.experiment.experiment as experiment  # noqa: E402

_run = experiment.run


def run(config):
    config.model.load_bf16 = os.environ.get("LOAD_BF16", "1") == "1"
    config.training.optim = os.environ.get("OPTIM", "adafactor")
    print("24 GB settings: load_bf16=%s optim=%s" % (config.model.load_bf16, config.training.optim), flush=True)
    return _run(config)


experiment.run = run
runpy.run_path(str(GROOT / "gr00t/experiment/launch_finetune.py"), run_name="__main__")
