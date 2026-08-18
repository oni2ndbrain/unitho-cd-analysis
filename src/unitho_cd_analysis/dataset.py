"""Unitho_data 데이터셋 탐색 및 이미지 경로 열거.

폴더명 규칙: '{source_type}_{threshold}_focus{focus_nm}_dose{dose_x}'
예: Annular_0.09231251_focus0_dose1
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CONFIG_NAME_RE = re.compile(
    r"^(?P<source>[A-Za-z]+)_(?P<threshold>[0-9.]+)_focus(?P<focus>[0-9.]+)_dose(?P<dose>[0-9.]+)$"
)


@dataclass(frozen=True)
class ProcessConfig:
    name: str
    source_type: str
    threshold: float
    focus_nm: float
    dose_x: float
    dir_path: Path


def discover_configs(data_root: Path) -> list[ProcessConfig]:
    """data_root 아래에서 공정 config 폴더들을 파싱해 반환한다."""
    configs = []
    for child in sorted(Path(data_root).iterdir()):
        if not child.is_dir():
            continue
        m = CONFIG_NAME_RE.match(child.name)
        if not m:
            continue
        configs.append(
            ProcessConfig(
                name=child.name,
                source_type=m.group("source"),
                threshold=float(m.group("threshold")),
                focus_nm=float(m.group("focus")),
                dose_x=float(m.group("dose")),
                dir_path=child,
            )
        )
    return configs


def contour_images(config: ProcessConfig) -> list[Path]:
    return sorted((config.dir_path / "contour").glob("*.png"))


def layout_images(config: ProcessConfig) -> list[Path]:
    return sorted((config.dir_path / "layout").glob("*.png"))
