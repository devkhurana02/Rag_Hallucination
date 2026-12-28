"""Run each new study stage from the workspace root in its own interpreter."""
import sys
from pathlib import Path
import quality_common as common

ROOT = Path("data/opening")
OUT = Path("reports/opening")
REPO = common.REPO
STUDY = OUT / "study.json"


def activate():
    if any(m in sys.modules for m in ("quality_generate","quality_infer","quality_compare","quality_review")):
        raise RuntimeError("Start a new process for each stage")
    common.ROOT, common.OUT, common.STUDY = ROOT, OUT, STUDY


if __name__ == "__main__":
    activate()
    stage = sys.argv[1]
    if stage == "setup":
        from opening_sources import main
        main()
    elif stage == "generate":
        from quality_generate import generate
        generate(sys.argv[2])
    elif stage == "detect":
        from quality_infer import run
        run(sys.argv[2], sys.argv[3] if len(sys.argv)>3 else "mps")
    elif stage == "baseline":
        from quality_compare import main
        main()
    else:
        raise ValueError(stage)
