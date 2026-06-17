"""Extract metrics.json from a SageMaker model.tar.gz for the ConditionStep."""
from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

MODEL_DIR = Path("/opt/ml/processing/model")
OUT_DIR   = Path("/opt/ml/processing/evaluation")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # SageMaker passes either model.tar.gz file or extracted folder
    tar = next(MODEL_DIR.glob("model.tar.gz"), None)
    workdir = MODEL_DIR
    if tar:
        workdir = MODEL_DIR / "_unpacked"
        workdir.mkdir(exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(workdir)

    src = next(workdir.rglob("metrics.json"), None)
    if src is None:
        # Write a default report so the ConditionStep evaluates safely (fails)
        (OUT_DIR / "metrics.json").write_text(json.dumps({"mAP50": 0.0}))
        return

    shutil.copy2(src, OUT_DIR / "metrics.json")
    print("Metrics:", (OUT_DIR / "metrics.json").read_text())


if __name__ == "__main__":
    main()
