"""갤러리 시각화 함수에 대한 스모크 테스트: 에러 없이 PNG 파일이 생성되는지 확인."""

from pathlib import Path

import numpy as np
from PIL import Image

from unitho_cd_analysis.aggregate import build_comparison_table
from unitho_cd_analysis.dataset import discover_configs
from unitho_cd_analysis.viz import plot_epe_extreme_gallery, plot_similar_group_gallery


def _write_rect_png(path: Path, width_px: int, size: int = 100) -> None:
    arr = np.zeros((size, size), dtype=np.uint8)
    start = (size - width_px) // 2
    arr[10:90, start : start + width_px] = 255
    Image.fromarray(arr, mode="L").save(path)


def _write_comparison_fixture(root: Path) -> None:
    """3개 OAI 각각에 layout_id 2개씩 채워, min/max EPE 사례가 서로 다르게 만든다."""
    layouts = {"000001": 20, "000002": 30}
    for name in (
        "Annular_0.1_focus0_dose1",
        "Bulleye_0.1_focus0_dose1",
        "Circular_0.1_focus0_dose1",
    ):
        config_dir = root / name
        for layout_id, layout_width in layouts.items():
            for stage, width in (
                ("layout", layout_width),
                ("mask", layout_width + 4),
                ("contour", layout_width + 2),
            ):
                stage_dir = config_dir / stage
                stage_dir.mkdir(parents=True, exist_ok=True)
                _write_rect_png(stage_dir / f"{layout_id}.png", width_px=width)


def test_plot_epe_extreme_gallery_creates_png(tmp_path: Path):
    _write_comparison_fixture(tmp_path)
    configs = discover_configs(tmp_path)
    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)

    out_path = tmp_path / "epe_extreme_gallery.png"
    plot_epe_extreme_gallery(configs, table, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_plot_similar_group_gallery_creates_png(tmp_path: Path):
    _write_comparison_fixture(tmp_path)
    configs = discover_configs(tmp_path)
    table = build_comparison_table(tmp_path, pixel_size_nm=1.0)

    out_path = tmp_path / "similar_group_gallery.png"
    plot_similar_group_gallery(configs, table, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size > 0
