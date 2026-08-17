"""build_cd_table가 layout/contour 쌍에서 CD bias를 올바르게 계산하는지 통합 검증."""

from pathlib import Path

import numpy as np
from PIL import Image

from unitho_cd_analysis.aggregate import build_cd_table, summarize_by_source


def _write_rect_png(path: Path, width_px: int, size: int = 100) -> None:
    arr = np.zeros((size, size), dtype=np.uint8)
    start = (size - width_px) // 2
    arr[10:90, start : start + width_px] = 255
    Image.fromarray(arr, mode="L").save(path)


def test_build_cd_table_computes_bias(tmp_path: Path):
    config_dir = tmp_path / "Annular_0.1_focus0_dose1"
    for stage in ("layout", "contour"):
        (config_dir / stage).mkdir(parents=True)

    _write_rect_png(config_dir / "layout" / "000001.png", width_px=20)
    _write_rect_png(config_dir / "contour" / "000001.png", width_px=24)  # 4px 넓게 인쇄됨

    table = build_cd_table(tmp_path, pixel_size_nm=1.0)

    assert len(table) == 1
    row = table.iloc[0]
    assert row["source_type"] == "Annular"
    assert abs(row["layout_cd_median_nm"] - 20.0) <= 1.0
    assert abs(row["contour_cd_median_nm"] - 24.0) <= 1.0
    assert abs(row["cd_bias_nm"] - 4.0) <= 1.5


def test_summarize_by_source_groups_correctly(tmp_path: Path):
    for name, width in [("Annular_0.1_focus0_dose1", 20), ("Circular_0.1_focus0_dose1", 30)]:
        config_dir = tmp_path / name
        for stage in ("layout", "contour"):
            (config_dir / stage).mkdir(parents=True)
        _write_rect_png(config_dir / "layout" / "000001.png", width_px=width)
        _write_rect_png(config_dir / "contour" / "000001.png", width_px=width)

    table = build_cd_table(tmp_path, pixel_size_nm=1.0)
    summary = summarize_by_source(table)

    assert set(summary["source_type"]) == {"Annular", "Circular"}
    assert (summary["n_layouts"] == 1).all()
