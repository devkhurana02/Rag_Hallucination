"""Fresh claim verification study. Run each stage in a new process."""
from pathlib import Path
import sys
import quality_common as common

ROOT = Path("data/claim_verify")
OUT = Path("reports/claim_verify")
REPO = common.REPO
STUDY = OUT / "study.json"


def activate():
    # Scope the archived routines to this process without modifying their source.
    if any(x in sys.modules for x in ("quality_infer","quality_generate","quality_review","quality_compare")):
        raise RuntimeError("Start a clean process for this study")
    common.ROOT, common.OUT, common.STUDY = ROOT, OUT, STUDY


if __name__ == "__main__":
    activate()
    stage = sys.argv[1]
    if stage == "setup":
        import verify_sources
        verify_sources.main()
    elif stage == "generate":
        from quality_generate import generate
        generate(sys.argv[2])
    elif stage == "detect":
        from quality_infer import run
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "mps")
    elif stage == "baseline":
        from quality_compare import main
        main()
    else:
        raise ValueError(stage)
