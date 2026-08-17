"""데이터셋 전체를 순회하며 이미지별 CD 통계를 DataFrame으로 집계.

각 layout 패턴에 대해 layout(설계 CD)과 contour(인쇄 CD)를 모두 측정해
'CD bias = contour CD - layout CD'를 계산한다. 이 데이터셋의 공개 서브셋은
focus/dose가 고정돼 있어 공정창(process window)은 측정할 수 없지만,
CD bias와 within-shape CD spread는 patterns 200개에 걸쳐 source 타입별로
비교 가능한 공정 충실도/균일성 지표가 된다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cd_extraction import PIXEL_SIZE_NM, CDMeasurement, load_binary_mask, measure_cd
from .dataset import contour_images, discover_configs

_EMPTY = CDMeasurement(widths_nm=np.array([]))


def build_cd_table(data_root: Path, pixel_size_nm: float = PIXEL_SIZE_NM) -> pd.DataFrame:
    configs = discover_configs(data_root)
    if not configs:
        raise FileNotFoundError(
            f"'{data_root}'에서 공정 config 폴더를 찾지 못했습니다. "
            "scripts/download_data.py를 먼저 실행했는지 확인하세요."
        )

    rows = []
    for config in configs:
        for contour_path in contour_images(config):
            layout_path = config.dir_path / "layout" / contour_path.name

            contour_m = measure_cd(load_binary_mask(str(contour_path)), pixel_size_nm)
            layout_m = (
                measure_cd(load_binary_mask(str(layout_path)), pixel_size_nm)
                if layout_path.exists()
                else _EMPTY
            )

            bias_nm = (
                contour_m.median_nm - layout_m.median_nm
                if contour_m.n and layout_m.n
                else float("nan")
            )

            rows.append(
                {
                    "source_type": config.source_type,
                    "config_name": config.name,
                    "layout_id": contour_path.stem,
                    "layout_cd_median_nm": layout_m.median_nm,
                    "contour_cd_median_nm": contour_m.median_nm,
                    "contour_cd_spread_nm": contour_m.within_shape_spread_nm,
                    "contour_cd_p10_nm": contour_m.p10_nm,
                    "contour_cd_p90_nm": contour_m.p90_nm,
                    "cd_bias_nm": bias_nm,
                    "n_points": contour_m.n,
                }
            )

    return pd.DataFrame(rows)


def summarize_by_source(cd_table: pd.DataFrame) -> pd.DataFrame:
    summary = (
        cd_table.groupby("source_type")
        .agg(
            n_layouts=("layout_id", "count"),
            cd_bias_mean_nm=("cd_bias_nm", "mean"),
            cd_bias_std_nm=("cd_bias_nm", "std"),
            cd_bias_abs_mean_nm=("cd_bias_nm", lambda s: s.abs().mean()),
            cd_spread_mean_nm=("contour_cd_spread_nm", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values("cd_bias_abs_mean_nm").reset_index(drop=True)
