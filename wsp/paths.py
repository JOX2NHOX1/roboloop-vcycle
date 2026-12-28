"""Where the model, runs and edited copies are kept: one folder outside the code, named by the environment variable ROBOLOOP_STORE.

  STORE/vcycle/ckpt/latest.ckpt      public checkpoint          STORE/odd_runs/main1               test of the original policy
  STORE/wsp                          edited copies and their tests
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("ROBOLOOP_STORE") or ROOT / "store").resolve()
ONE = STORE / "wsp"
MAIN1, SUITE = STORE / "odd_runs/main1", ROOT / "scenarios/suite"
ORIGINAL = STORE / "vcycle/ckpt/latest.ckpt"
