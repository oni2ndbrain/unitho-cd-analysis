"""GitHub의 YMLIU-BOOP/Unitho_data 저장소를 data/raw 에 shallow clone.

이미 데이터가 있으면 아무것도 하지 않는다 (idempotent). data/raw는
.gitignore에 포함되어 있어 이 프로젝트 저장소에는 커밋되지 않는다.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/YMLIU-BOOP/Unitho_data.git"
DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    if DATA_ROOT.exists() and any(DATA_ROOT.iterdir()):
        print(f"[skip] 이미 데이터가 있습니다: {DATA_ROOT}")
        return

    DATA_ROOT.parent.mkdir(parents=True, exist_ok=True)
    print(f"[clone] {REPO_URL} -> {DATA_ROOT}")
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(DATA_ROOT)],
        check=True,
    )
    print("[done]")


if __name__ == "__main__":
    sys.exit(main())
