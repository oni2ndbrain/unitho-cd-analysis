"""mask 형상 지표(CD bias, 면적비, 코너 라운딩) 측정 검증."""

from pathlib import Path

import numpy as np

from unitho_cd_analysis.opc_shape import (
    corner_rounding_score,
    find_corners,
    mask_layout_area_ratio,
    measure_mask_shape,
)

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"


def _rect(size: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    arr = np.zeros((size, size), dtype=bool)
    arr[y0:y1, x0:x1] = True
    return arr


def test_mask_layout_area_ratio_equal_shapes_is_one():
    layout = _rect(100, 10, 90, 40, 60)
    mask = layout.copy()

    assert mask_layout_area_ratio(layout, mask) == 1.0


def test_mask_layout_area_ratio_scales_with_mask_size():
    layout = _rect(100, 10, 90, 40, 60)  # 80 * 20 = 1600px
    mask = _rect(100, 10, 90, 30, 70)  # 80 * 40 = 3200px

    assert abs(mask_layout_area_ratio(layout, mask) - 2.0) < 1e-9


def test_mask_layout_area_ratio_empty_layout_returns_nan():
    layout = np.zeros((50, 50), dtype=bool)
    mask = _rect(50, 10, 40, 10, 40)

    assert np.isnan(mask_layout_area_ratio(layout, mask))


def test_find_corners_on_rectangle_returns_four_corners():
    layout = _rect(100, 10, 90, 20, 60)

    corners = find_corners(layout)

    assert len(corners) == 4


def test_find_corners_on_l_shape_merges_staircase_duplicates_at_concave_corner():
    # L자 모양(두 직사각형 합집합): 기하학적으로 정확한 코너는 6개.
    # concave 코너에서 OpenCV가 1px 대각선 계단을 그려 인접 점을 중복
    # 반환하는데, find_corners가 이를 하나로 합쳐야 한다.
    layout = np.zeros((100, 100), dtype=bool)
    layout[10:60, 10:30] = True
    layout[40:60, 10:60] = True

    corners = find_corners(layout)

    assert len(corners) == 6


def test_find_corners_on_narrow_rectangle_keeps_all_four_corners():
    # 폭이 _CORNER_MERGE_DIST_PX(2px) 이하인 좁은 직사각형: 좌우 코너가 2px밖에
    # 안 떨어져 있어도, 둘을 잇는 아래쪽 edge가 수평 직선(dy==0)이므로 서로 다른
    # 코너로 유지돼야 한다. 예전엔 좌표가 가깝다는 이유만으로 하나로 뭉개져
    # 4개가 아니라 2개만 반환했다.
    layout = _rect(100, 10, 30, 10, 13)  # 20 tall x 3 wide

    corners = find_corners(layout)

    assert len(corners) == 4


def test_find_corners_on_closely_pitched_lines_keeps_all_corners():
    # 1px 간격으로 붙어 있는 두 개의 평행선: 서로 다른 shape의 코너가 우연히
    # 좌표상 가깝다는 이유로 뭉개지면 안 된다.
    layout = np.zeros((100, 100), dtype=bool)
    layout[10:30, 10:15] = True
    layout[10:30, 16:21] = True

    corners = find_corners(layout)

    assert len(corners) == 8


def test_find_corners_on_empty_layout_returns_none():
    layout = np.zeros((50, 50), dtype=bool)

    assert find_corners(layout) == []


def test_corner_rounding_score_zero_when_mask_matches_layout():
    layout = _rect(100, 10, 90, 20, 60)
    mask = layout.copy()

    assert corner_rounding_score(layout, mask, radius=4) == 0.0


def test_corner_rounding_score_positive_when_corner_is_cut():
    layout = _rect(100, 10, 90, 20, 60)
    mask = layout.copy()
    # top-left corner (y=10, x=20) rounded off: carve a small triangle away
    mask[10:14, 20:24] = False

    score = corner_rounding_score(layout, mask, radius=4)

    assert score > 0.0


def test_corner_rounding_score_no_corners_returns_nan():
    layout = np.zeros((50, 50), dtype=bool)
    mask = np.zeros((50, 50), dtype=bool)

    assert np.isnan(corner_rounding_score(layout, mask))


def test_corner_rounding_score_same_defect_scores_equal_at_edge_and_interior():
    # 이미지 테두리에 닿은 코너와 내부 코너에 동일한 상대적 결함을 줘도
    # 윈도우가 잘리지 않고(배경 padding) 같은 점수가 나와야 한다.
    edge_layout = _rect(60, 0, 40, 0, 20)
    edge_mask = edge_layout.copy()
    edge_mask[0:4, 0:4] = False  # top-left corner, flush against the image edge

    interior_layout = _rect(60, 10, 50, 10, 30)
    interior_mask = interior_layout.copy()
    interior_mask[10:14, 10:14] = False  # same relative cut, away from any edge

    edge_score = corner_rounding_score(edge_layout, edge_mask, radius=4)
    interior_score = corner_rounding_score(interior_layout, interior_mask, radius=4)

    assert abs(edge_score - interior_score) < 1e-9


def test_measure_mask_shape_on_matching_synthetic_shapes():
    layout = _rect(100, 10, 90, 40, 60)
    mask = layout.copy()

    result = measure_mask_shape(layout, mask, pixel_size_nm=1.0)

    assert abs(result.mask_cd_median_nm - 20.0) <= 1.0
    assert abs(result.mask_bias_nm) <= 1e-6
    assert result.mask_layout_area_ratio == 1.0
    assert result.corner_rounding_score == 0.0


def test_measure_mask_shape_on_real_sample_is_in_sane_range():
    layout_path = DATA_ROOT / "Annular_0.09231251_focus0_dose1" / "layout" / "005600.png"
    mask_path = DATA_ROOT / "Annular_0.09231251_focus0_dose1" / "mask" / "005600.png"
    if not layout_path.exists() or not mask_path.exists():
        import pytest

        pytest.skip("실제 데이터셋이 없어 스킵 (scripts/download_data.py 필요)")

    from unitho_cd_analysis.cd_extraction import load_binary_mask

    layout = load_binary_mask(str(layout_path))
    mask = load_binary_mask(str(mask_path))

    result = measure_mask_shape(layout, mask)

    assert result.mask_cd_median_nm > 0
    assert result.mask_layout_area_ratio > 0
    assert result.corner_rounding_score >= 0
    assert not np.isnan(result.corner_rounding_score)
