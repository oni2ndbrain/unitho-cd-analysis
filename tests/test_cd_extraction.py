"""cd_extraction의 skeleton 기반 CD 측정 정확도를 합성 이미지로 검증."""

import numpy as np

from unitho_cd_analysis.cd_extraction import measure_cd


def test_measure_cd_on_known_width_rectangle():
    # 세로로 긴 직사각형, 폭 20px, 위아래 여유를 둬 끝단 효과를 피함
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 40:60] = True  # width = 20px

    result = measure_cd(mask, pixel_size_nm=1.0)

    assert result.n > 0
    assert abs(result.median_nm - 20.0) <= 1.0


def test_measure_cd_on_empty_mask_returns_no_points():
    mask = np.zeros((50, 50), dtype=bool)
    result = measure_cd(mask)
    assert result.n == 0
    assert np.isnan(result.median_nm)


def test_measure_cd_scales_with_pixel_size():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 40:60] = True

    result_1nm = measure_cd(mask, pixel_size_nm=1.0)
    result_2nm = measure_cd(mask, pixel_size_nm=2.0)

    assert abs(result_2nm.median_nm - 2 * result_1nm.median_nm) < 1e-6
