"""레이아웃 스칼라 특징 기반 유사 레이아웃 triplet 매칭 검증."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from unitho_cd_analysis.similarity import (
    FEATURE_COLUMNS,
    build_layout_feature_table,
    extract_layout_features,
    match_similar_layouts,
)

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"


def _square(size: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    arr = np.zeros((size, size), dtype=bool)
    arr[y0:y1, x0:x1] = True
    return arr


def _write_rect_png(path: Path, width_px: int, size: int = 100) -> None:
    arr = np.zeros((size, size), dtype=np.uint8)
    start = (size - width_px) // 2
    arr[10:90, start : start + width_px] = 255
    Image.fromarray(arr, mode="L").save(path)


def test_extract_layout_features_single_component():
    # 가늘고 긴 형태라야 skeleton 기반 CD 측정에 필요한 최소 skeleton 점 수를
    # 채운다 (정사각형처럼 뭉친 blob은 medial axis가 몇 점으로 뭉개짐).
    layout = _square(100, 10, 90, 40, 60)  # 80 tall x 20 wide

    features = extract_layout_features(layout, "Annular", "000001", pixel_size_nm=1.0)

    assert features.source_type == "Annular"
    assert features.layout_id == "000001"
    assert abs(features.layout_cd_median_nm - 20.0) <= 1.0
    assert abs(features.foreground_density - 1600 / 10000) < 1e-9
    assert features.n_components == 1


def test_extract_layout_features_multiple_components():
    layout = _square(100, 10, 20, 10, 20) | _square(100, 70, 80, 70, 80)

    features = extract_layout_features(layout, "Annular", "000002", pixel_size_nm=1.0)

    assert features.n_components == 2


def test_match_similar_layouts_groups_synthetic_clusters():
    # 두 개의 뚜렷하게 분리된 클러스터. reference=A일 때 A1은 B1/C1과,
    # A2는 B2/C2와 묶여야 한다.
    frame = pd.DataFrame(
        [
            {"source_type": "A", "layout_id": "A1", "f1": 0.0, "f2": 0.0, "f3": 1.0},
            {"source_type": "A", "layout_id": "A2", "f1": 10.0, "f2": 10.0, "f3": 3.0},
            {"source_type": "B", "layout_id": "B1", "f1": 0.1, "f2": 0.1, "f3": 1.0},
            {"source_type": "B", "layout_id": "B2", "f1": 10.2, "f2": 9.8, "f3": 3.0},
            {"source_type": "C", "layout_id": "C1", "f1": 0.05, "f2": -0.05, "f3": 1.0},
            {"source_type": "C", "layout_id": "C2", "f1": 9.9, "f2": 10.1, "f3": 3.0},
        ]
    )

    result = match_similar_layouts(
        frame, feature_columns=["f1", "f2", "f3"], reference_source="A"
    )

    by_id = result.set_index("layout_id")
    assert by_id.loc["A1", "similar_group_id"] == by_id.loc["B1", "similar_group_id"]
    assert by_id.loc["A1", "similar_group_id"] == by_id.loc["C1", "similar_group_id"]
    assert by_id.loc["A2", "similar_group_id"] == by_id.loc["B2", "similar_group_id"]
    assert by_id.loc["A2", "similar_group_id"] == by_id.loc["C2", "similar_group_id"]
    assert by_id.loc["A1", "similar_group_id"] != by_id.loc["A2", "similar_group_id"]
    assert (result["similarity_distance"].dropna() >= 0).all()


def test_match_similar_layouts_nan_feature_does_not_poison_other_rows():
    # measure_cd는 skeleton 점이 부족한(뭉친 blob 등) 레이아웃에서 NaN을 반환할 수
    # 있다. 한 행의 f1이 NaN이어도 나머지 행들의 클러스터링 결과가 멀쩡해야 한다
    # (예전엔 컬럼 전체의 mean/std가 NaN이 되어 전체 매칭이 깨졌다).
    frame = pd.DataFrame(
        [
            {"source_type": "A", "layout_id": "A1", "f1": np.nan, "f2": 0.0, "f3": 1.0},
            {"source_type": "A", "layout_id": "A2", "f1": 10.0, "f2": 10.0, "f3": 3.0},
            {"source_type": "B", "layout_id": "B1", "f1": 0.1, "f2": 0.1, "f3": 1.0},
            {"source_type": "B", "layout_id": "B2", "f1": 10.2, "f2": 9.8, "f3": 3.0},
            {"source_type": "C", "layout_id": "C1", "f1": 0.05, "f2": -0.05, "f3": 1.0},
            {"source_type": "C", "layout_id": "C2", "f1": 9.9, "f2": 10.1, "f3": 3.0},
        ]
    )

    result = match_similar_layouts(
        frame, feature_columns=["f1", "f2", "f3"], reference_source="A"
    )

    by_id = result.set_index("layout_id")
    assert by_id.loc["A1", "similar_group_id"] == by_id.loc["B1", "similar_group_id"]
    assert by_id.loc["A1", "similar_group_id"] == by_id.loc["C1", "similar_group_id"]
    assert by_id.loc["A2", "similar_group_id"] == by_id.loc["B2", "similar_group_id"]
    assert by_id.loc["A2", "similar_group_id"] == by_id.loc["C2", "similar_group_id"]
    assert np.isfinite(result["similarity_distance"].dropna()).all()


def test_match_similar_layouts_resolves_collisions_without_stale_distance():
    # A1과 A2 둘 다 B1이 가장 가깝지만(B2는 훨씬 멀다), B1은 둘 중 하나에게만
    # 배정될 수 있다. 예전 구현(reference마다 독립적으로 최근접을 고르고 나중 그룹이
    # 덮어쓰기)은 먼저 처리된 그룹의 similarity_distance가 이미 뺏긴 멤버를 기준으로
    # 계산된 채 남아있었다. 새 구현은 전역 최적 쌍(A1-B1, 거리 0)부터 배정하므로
    # B1은 A1에게 가고, A2는 남은 B2에게 배정되며, 어떤 행도 자기 그룹에 실제로
    # 속하지 않은 멤버와의 거리를 들고 있지 않아야 한다.
    frame = pd.DataFrame(
        [
            {"source_type": "A", "layout_id": "A1", "f1": 0.0},
            {"source_type": "A", "layout_id": "A2", "f1": 0.1},
            {"source_type": "B", "layout_id": "B1", "f1": 0.0},
            {"source_type": "B", "layout_id": "B2", "f1": 100.0},
        ]
    )

    result = match_similar_layouts(frame, feature_columns=["f1"], reference_source="A")
    by_id = result.set_index("layout_id")

    a1_group = by_id.loc["A1", "similar_group_id"]
    a2_group = by_id.loc["A2", "similar_group_id"]
    assert a1_group != a2_group
    # B1은 더 가까운 A1의 그룹에 배정되고, A2는 남은 B2와 묶인다 -> 모든 레이아웃이
    # 정확히 하나의 그룹에 속하는 전단사가 된다.
    assert by_id.loc["B1", "similar_group_id"] == a1_group
    assert by_id.loc["B2", "similar_group_id"] == a2_group
    # A1은 실제 배정받은 B1과 값이 같아 거리가 0에 가깝고, A2는 남은 B2와 묶여
    # 훨씬 먼 값을 반영해야 한다 — 뺏긴 B1과의 (0에 가까운) 거리가 A2에 남아있으면
    # 안 된다.
    assert by_id.loc["A1", "similarity_distance"] < 0.01
    assert by_id.loc["A2", "similarity_distance"] > 1.0


def test_match_similar_layouts_default_reference_is_first_sorted_source():
    frame = pd.DataFrame(
        [
            {"source_type": "Bulleye", "layout_id": "b1", "f1": 0.0},
            {"source_type": "Annular", "layout_id": "a1", "f1": 0.0},
            {"source_type": "Circular", "layout_id": "c1", "f1": 0.0},
        ]
    )

    result = match_similar_layouts(frame, feature_columns=["f1"])

    # reference_source 미지정 시 정렬 순서상 첫 source("Annular")를 기준으로 삼는다.
    assert result.loc[result["layout_id"] == "a1", "similar_group_id"].notna().all()


def test_match_similar_layouts_on_empty_frame_returns_empty_not_keyerror():
    # build_comparison_table은 layout 이미지를 하나도 못 읽으면 feature_rows가
    # 빈 리스트가 되고, pd.DataFrame([])는 컬럼 자체가 없는 완전히 빈 프레임이
    # 된다. 예전엔 frame[source_col]에서 바로 KeyError가 났다 - 매칭 대상이
    # 없을 뿐이므로 크래시 대신 빈 결과(컬럼은 갖춘)를 반환해야 한다.
    empty = pd.DataFrame([])

    result = match_similar_layouts(empty)

    assert len(result) == 0
    assert {"source_type", "layout_id", "similar_group_id", "similarity_distance"} <= set(
        result.columns
    )


def test_build_layout_feature_table_and_match_end_to_end(tmp_path: Path):
    specs = [
        ("Annular_0.1_focus0_dose1", "000001", 20),
        ("Annular_0.1_focus0_dose1", "000002", 60),
        ("Bulleye_0.1_focus0_dose1", "000001", 22),
        ("Bulleye_0.1_focus0_dose1", "000002", 58),
        ("Circular_0.1_focus0_dose1", "000001", 18),
        ("Circular_0.1_focus0_dose1", "000002", 62),
    ]
    for config_name, layout_id, width in specs:
        layout_dir = tmp_path / config_name / "layout"
        layout_dir.mkdir(parents=True, exist_ok=True)
        _write_rect_png(layout_dir / f"{layout_id}.png", width_px=width)

    table = build_layout_feature_table(tmp_path, pixel_size_nm=1.0)
    assert set(table.columns) >= {"source_type", "layout_id", *FEATURE_COLUMNS}
    assert len(table) == 6

    result = match_similar_layouts(table, reference_source="Annular")

    by_id = result.set_index(["source_type", "layout_id"])
    narrow_group = by_id.loc[("Annular", "000001"), "similar_group_id"]
    wide_group = by_id.loc[("Annular", "000002"), "similar_group_id"]
    assert narrow_group != wide_group
    assert by_id.loc[("Bulleye", "000001"), "similar_group_id"] == narrow_group
    assert by_id.loc[("Circular", "000001"), "similar_group_id"] == narrow_group
    assert by_id.loc[("Bulleye", "000002"), "similar_group_id"] == wide_group
    assert by_id.loc[("Circular", "000002"), "similar_group_id"] == wide_group


def test_similarity_matching_on_real_dataset_is_sane():
    if not DATA_ROOT.exists():
        import pytest

        pytest.skip("실제 데이터셋이 없어 스킵 (scripts/download_data.py 필요)")

    table = build_layout_feature_table(DATA_ROOT)
    result = match_similar_layouts(table, reference_source="Annular")

    n_reference = (result["source_type"] == "Annular").sum()
    grouped = result.dropna(subset=["similar_group_id"])

    assert grouped["similar_group_id"].nunique() == n_reference
    assert (grouped["similarity_distance"] >= 0).all()
    assert np.isfinite(grouped["similarity_distance"]).all()
