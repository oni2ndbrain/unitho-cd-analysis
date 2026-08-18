"""edge-normal 방식 EPE 측정 검증."""

from pathlib import Path

import numpy as np

from unitho_cd_analysis.epe import measure_epe

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"


def _square(size: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    arr = np.zeros((size, size), dtype=bool)
    arr[y0:y1, x0:x1] = True
    return arr


def test_measure_epe_identical_shapes_is_zero():
    layout = _square(60, 10, 30, 10, 30)
    contour = layout.copy()

    result = measure_epe(layout, contour, pixel_size_nm=1.0)

    assert result.n > 0
    assert abs(result.mean_nm) < 1e-9
    assert abs(result.max_abs_nm) < 1e-9
    assert abs(result.std_nm) < 1e-9


def test_measure_epe_grown_contour_is_positive():
    layout = _square(60, 10, 30, 10, 30)  # 20x20
    contour = _square(60, 8, 32, 8, 32)  # +2px on every side

    result = measure_epe(layout, contour, pixel_size_nm=1.0)

    assert abs(result.mean_nm - 2.0) < 1e-9
    assert abs(result.max_abs_nm - 2.0) < 1e-9


def test_measure_epe_shrunk_contour_is_negative():
    layout = _square(60, 10, 30, 10, 30)  # 20x20
    contour = _square(60, 11, 29, 11, 29)  # -1px on every side

    result = measure_epe(layout, contour, pixel_size_nm=1.0)

    assert abs(result.mean_nm - (-1.0)) < 1e-9
    assert abs(result.max_abs_nm - 1.0) < 1e-9


def test_measure_epe_scales_with_pixel_size():
    layout = _square(60, 10, 30, 10, 30)
    contour = _square(60, 8, 32, 8, 32)

    result_1nm = measure_epe(layout, contour, pixel_size_nm=1.0)
    result_2nm = measure_epe(layout, contour, pixel_size_nm=2.0)

    assert abs(result_2nm.mean_nm - 2 * result_1nm.mean_nm) < 1e-6


def test_measure_epe_growth_and_shrink_detect_the_same_max_magnitude():
    # growth/shrink 두 방향 모두 max_search_px와 정확히 같은 크기의 변화를
    # 대칭적으로 측정할 수 있어야 한다(한쪽만 -max_search_px는 되고 다른 쪽은
    # +max_search_px가 안 되는 비대칭이 있으면 안 된다).
    from unitho_cd_analysis.epe import _signed_offset_px

    max_search = 10

    # 시작점(index 20)에서 바깥쪽(index 감소 방향)으로 정확히 10px 더 전경이
    # 이어지는 경우: 성장 10px로 측정돼야 한다.
    grown_line = np.zeros(40, dtype=bool)
    grown_line[10:31] = True  # index 20이 전경, index 10..30이 전경(20 기준 -10..+10)
    grown_offset = _signed_offset_px(grown_line, start_idx=20, outward=-1, max_search=max_search)
    assert grown_offset == 10.0

    # 시작점은 배경이고, 안쪽(index 증가 방향)으로 정확히 10px 만에 전경을
    # 만나는 경우: 수축 10px로 측정돼야 한다.
    shrunk_line = np.zeros(40, dtype=bool)
    shrunk_line[30:] = True  # index 20은 배경, index 30에서 처음 전경
    shrunk_offset = _signed_offset_px(shrunk_line, start_idx=20, outward=-1, max_search=max_search)
    assert shrunk_offset == -10.0


def test_signed_offset_px_growth_at_tile_border_is_indeterminate():
    # line은 measure_epe가 만드는 padded_contour의 한 행/열과 같은 형태: index 0과
    # n-1은 실제 관측이 아니라 1px 배경 padding으로 덧붙인 합성 셀이다. layout
    # 경계가 원본 타일의 진짜 가장자리(padded index 1)에 있고 거기서 이미 전경이
    # 시작되면(=growth 방향으로 스캔), 바로 다음 칸이 padding이라 "성장 0px"인지
    # "타일 밖으로 계속 커졌는데 안 보이는 것"인지 구분할 수 없다 -> NaN이어야 한다.
    from unitho_cd_analysis.epe import _signed_offset_px

    line = np.zeros(22, dtype=bool)
    line[1:21] = True  # index 0, 21이 padding; 1..20이 원본 타일(전부 전경)

    offset = _signed_offset_px(line, start_idx=1, outward=-1, max_search=10)

    assert np.isnan(offset)


def test_measure_epe_pattern_flush_with_image_border_skips_indeterminate_growth():
    # layout과 contour 모두 이미지 위쪽 경계(row 0)에 딱 붙어 있으면, 위쪽 edge는
    # 타일 밖으로 얼마나 더 커졌는지 알 수 없다(occluded) - 이 edge의 growth를
    # "0px"로 확정해 평균을 오염시키면 안 되고 스킵해야 한다. 나머지 3면은
    # 정상적으로 +2px 성장으로 측정돼야 한다.
    layout = _square(60, 0, 20, 10, 30)  # row 0에 붙음
    contour = _square(60, 0, 22, 8, 32)  # row 0에 붙고, 좌/우/아래는 +2px 성장

    result = measure_epe(layout, contour, pixel_size_nm=1.0)

    assert result.n > 0
    assert abs(result.mean_nm - 2.0) < 1e-9
    assert abs(result.max_abs_nm - 2.0) < 1e-9


def test_measure_epe_empty_layout_returns_no_points():
    layout = np.zeros((50, 50), dtype=bool)
    contour = np.zeros((50, 50), dtype=bool)

    result = measure_epe(layout, contour)

    assert result.n == 0
    assert np.isnan(result.mean_nm)


def test_measure_epe_growth_beyond_max_search_is_skipped_not_clamped():
    # contour가 layout을 훨씬 넘어서 커진 경우(예: bridging 결함), max_search_px
    # 안에서 대응 경계를 찾지 못하면 그 값을 max_search_px로 뭉개지 말고 스킵해야 한다.
    layout = _square(200, 90, 110, 90, 110)  # 20x20
    contour = _square(200, 10, 190, 10, 190)  # 훨씬 큰 사각형, +80px on every side

    result = measure_epe(layout, contour, pixel_size_nm=1.0, max_search_px=10)

    assert result.n == 0


def test_measure_epe_missing_contour_feature_is_skipped_not_crashing():
    layout = _square(60, 10, 30, 10, 30)
    contour = np.zeros((60, 60), dtype=bool)  # 완전히 인쇄되지 않음

    result = measure_epe(layout, contour, pixel_size_nm=1.0, max_search_px=5)

    # 5px 이내에 대응하는 contour 경계가 없으므로 모든 평가점이 스킵된다.
    assert result.n == 0


def test_measure_epe_on_real_sample_is_finite():
    layout_path = DATA_ROOT / "Annular_0.09231251_focus0_dose1" / "layout" / "005600.png"
    contour_path = DATA_ROOT / "Annular_0.09231251_focus0_dose1" / "contour" / "005600.png"
    if not layout_path.exists() or not contour_path.exists():
        import pytest

        pytest.skip("실제 데이터셋이 없어 스킵 (scripts/download_data.py 필요)")

    from unitho_cd_analysis.cd_extraction import load_binary_mask

    layout = load_binary_mask(str(layout_path))
    contour = load_binary_mask(str(contour_path))

    result = measure_epe(layout, contour)

    assert result.n > 0
    assert np.isfinite(result.mean_nm)
    assert np.isfinite(result.max_abs_nm)
    assert np.isfinite(result.std_nm)
