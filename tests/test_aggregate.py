"""build_cd_table가 layout/contour 쌍에서 CD bias를 올바르게 계산하는지 통합 검증."""

from pathlib import Path

import numpy as np
from PIL import Image

from unitho_cd_analysis.aggregate import (
    build_cd_table,
    build_comparison_table,
    summarize_by_source,
    summarize_comparison_by_source,
)


def _write_rect_png(path: Path, width_px: int, size: int = 100) -> None:
    arr = np.zeros((size, size), dtype=np.uint8)
    start = (size - width_px) // 2
    arr[10:90, start : start + width_px] = 255
    Image.fromarray(arr, mode="L").save(path)


def _write_comparison_fixture(root: Path, layout_id: str = "000001") -> None:
    """3개 OAI 각각에 layout/mask/contour 이미지를 1장씩 채운다.

    layout=20px, mask=24px(+2px씩 넓어짐), contour=22px(+1px씩 성장)로 고정해
    mask_bias/area_ratio/EPE가 모두 0이 아닌 값을 갖도록 한다.
    """
    for name in (
        "Annular_0.1_focus0_dose1",
        "Bulleye_0.1_focus0_dose1",
        "Circular_0.1_focus0_dose1",
    ):
        config_dir = root / name
        for stage, width in (("layout", 20), ("mask", 24), ("contour", 22)):
            stage_dir = config_dir / stage
            stage_dir.mkdir(parents=True, exist_ok=True)
            _write_rect_png(stage_dir / f"{layout_id}.png", width_px=width)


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


def test_build_comparison_table_includes_all_expected_columns(tmp_path: Path):
    _write_comparison_fixture(tmp_path)

    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)

    expected_columns = {
        "source_type",
        "config_name",
        "layout_id",
        "layout_cd_median_nm",
        "contour_cd_median_nm",
        "contour_cd_spread_nm",
        "contour_cd_p10_nm",
        "contour_cd_p90_nm",
        "cd_bias_nm",
        "n_points",
        "mask_cd_median_nm",
        "mask_bias_nm",
        "mask_layout_area_ratio",
        "corner_rounding_score",
        "epe_mean_nm",
        "epe_max_abs_nm",
        "epe_std_nm",
        "similar_group_id",
        "similarity_distance",
        "design_paired",
    }
    assert expected_columns <= set(table.columns)
    assert len(table) == 3
    assert (table["design_paired"] == False).all()  # noqa: E712


def test_build_comparison_table_mask_and_epe_metrics_are_sane(tmp_path: Path):
    _write_comparison_fixture(tmp_path)

    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)
    row = table.iloc[0]

    assert abs(row["mask_cd_median_nm"] - 24.0) <= 1.0
    assert abs(row["mask_bias_nm"] - 4.0) <= 1.5
    assert abs(row["mask_layout_area_ratio"] - 24.0 / 20.0) < 1e-6
    # top/bottom edges are unchanged (width_px doesn't affect the fixed y-range),
    # only left/right edges grow by 1px each -> weighted mean is 160/200 * 1.0 = 0.8,
    # not a uniform 1.0 across all edge-normal evaluation points.
    assert abs(row["epe_mean_nm"] - 0.8) <= 1e-6


def test_build_comparison_table_similar_group_matches_all_three_sources(tmp_path: Path):
    _write_comparison_fixture(tmp_path)

    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)

    assert table["similar_group_id"].notna().all()
    assert table["similar_group_id"].nunique() == 1
    assert (table["similarity_distance"].dropna() >= 0).all()


def test_build_comparison_table_with_no_layout_images_does_not_crash(tmp_path: Path):
    # contour(+mask)는 있지만 layout 폴더가 하나도 없는 경우: 모든 행에서
    # layout이 None이라 feature_rows가 비게 되고, 예전엔 match_similar_layouts로
    # 넘어가는 빈 feature_table에서 KeyError가 났다. 지금은 similar_group_id/
    # similarity_distance가 NaN인 채로 나머지 컬럼은 정상적으로 채워져야 한다.
    for name in ("Annular_0.1_focus0_dose1", "Bulleye_0.1_focus0_dose1"):
        config_dir = tmp_path / name
        (config_dir / "contour").mkdir(parents=True)
        _write_rect_png(config_dir / "contour" / "000001.png", width_px=22)

    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)

    assert len(table) == 2
    assert table["similar_group_id"].isna().all()
    assert table["similarity_distance"].isna().all()
    assert table["layout_cd_median_nm"].isna().all()


def test_summarize_comparison_by_source_includes_new_metric_columns(tmp_path: Path):
    _write_comparison_fixture(tmp_path)
    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)

    summary = summarize_comparison_by_source(table)

    assert set(summary["source_type"]) == {"Annular", "Bulleye", "Circular"}
    expected_columns = {
        "n_layouts",
        "epe_abs_mean_nm",
        "epe_max_abs_nm",
        "mask_bias_mean_nm",
        "mask_layout_area_ratio_mean",
        "corner_rounding_score_mean",
    }
    assert expected_columns <= set(summary.columns)
