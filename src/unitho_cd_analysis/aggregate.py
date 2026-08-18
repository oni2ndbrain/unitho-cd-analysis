"""데이터셋 전체를 순회하며 이미지별 CD 통계를 DataFrame으로 집계.

각 layout 패턴에 대해 layout(설계 CD)과 contour(인쇄 CD)를 모두 측정해
'CD bias = contour CD - layout CD'를 계산한다. 이 데이터셋의 공개 서브셋은
focus/dose가 고정돼 있어 공정창(process window)은 측정할 수 없지만,
CD bias와 within-shape CD spread는 patterns 200개에 걸쳐 source 타입별로
비교 가능한 공정 충실도/균일성 지표가 된다.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cd_extraction import (
    PIXEL_SIZE_NM,
    CDMeasurement,
    load_binary_mask,
    measure_cd,
    median_bias_nm,
)
from .dataset import contour_images, discover_configs
from .epe import EPEMeasurement, measure_epe
from .opc_shape import MaskShapeMetrics, measure_mask_shape
from .similarity import extract_layout_features, match_similar_layouts

_EMPTY = CDMeasurement.empty()
_EMPTY_EPE = EPEMeasurement.empty()
_EMPTY_MASK_SHAPE = MaskShapeMetrics.empty()

CD_TABLE_COLUMNS = [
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
]


def _cd_row(
    config, layout_id: str, layout_m: CDMeasurement, contour_m: CDMeasurement, bias_nm: float
) -> dict:
    """`build_cd_table`과 `build_comparison_table`이 공유하는 기본 CD 컬럼들."""
    return {
        "source_type": config.source_type,
        "config_name": config.name,
        "layout_id": layout_id,
        "layout_cd_median_nm": layout_m.median_nm,
        "contour_cd_median_nm": contour_m.median_nm,
        "contour_cd_spread_nm": contour_m.within_shape_spread_nm,
        "contour_cd_p10_nm": contour_m.p10_nm,
        "contour_cd_p90_nm": contour_m.p90_nm,
        "cd_bias_nm": bias_nm,
        "n_points": contour_m.n,
    }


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

            bias_nm = median_bias_nm(layout_m, contour_m)

            rows.append(_cd_row(config, contour_path.stem, layout_m, contour_m, bias_nm))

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


def build_comparison_table(data_root: Path, pixel_size_nm: float = PIXEL_SIZE_NM) -> pd.DataFrame:
    """OAI별 OPC(mask 형상)·EPE 비교분석용 통합 테이블을 만든다.

    `layout_id x source_type` 단위로 기존 CD bias 지표에 mask 형상 지표
    (`opc_shape`), edge-normal EPE(`epe`), 레이아웃 유사도 매칭(`similarity`)을
    모두 합친다. `layout_id`는 서브셋마다 다른 디자인을 가리키므로(SPEC.md
    참고) `design_paired`는 항상 `False`로 명시한다.
    """
    configs = discover_configs(data_root)
    if not configs:
        raise FileNotFoundError(
            f"'{data_root}'에서 공정 config 폴더를 찾지 못했습니다. "
            "scripts/download_data.py를 먼저 실행했는지 확인하세요."
        )
    source_types = [c.source_type for c in configs]
    if len(source_types) != len(set(source_types)):
        raise ValueError(
            f"'{data_root}' 아래 같은 source_type을 가진 config가 여러 개 있습니다: "
            f"{sorted(source_types)}. 아래에서 (source_type, layout_id) 기준으로 유사도 매칭 "
            "결과를 merge하므로, config는 source_type과 1:1이어야 한다 (그렇지 않으면 join이 "
            "조용히 fan-out되어 행이 중복된다)."
        )

    rows = []
    feature_rows = []
    for config in configs:
        for contour_path in contour_images(config):
            layout_path = config.dir_path / "layout" / contour_path.name
            mask_path = config.dir_path / "mask" / contour_path.name
            layout_id = contour_path.stem

            contour = load_binary_mask(str(contour_path))
            layout = load_binary_mask(str(layout_path)) if layout_path.exists() else None
            mask = load_binary_mask(str(mask_path)) if mask_path.exists() else None

            contour_m = measure_cd(contour, pixel_size_nm)
            layout_m = measure_cd(layout, pixel_size_nm) if layout is not None else _EMPTY
            bias_nm = median_bias_nm(layout_m, contour_m)

            mask_shape = (
                measure_mask_shape(layout, mask, pixel_size_nm, layout_cd=layout_m)
                if layout is not None and mask is not None
                else _EMPTY_MASK_SHAPE
            )
            epe_m = measure_epe(layout, contour, pixel_size_nm) if layout is not None else _EMPTY_EPE

            rows.append(
                {
                    **_cd_row(config, layout_id, layout_m, contour_m, bias_nm),
                    "mask_cd_median_nm": mask_shape.mask_cd_median_nm,
                    "mask_bias_nm": mask_shape.mask_bias_nm,
                    "mask_layout_area_ratio": mask_shape.mask_layout_area_ratio,
                    "corner_rounding_score": mask_shape.corner_rounding_score,
                    "epe_mean_nm": epe_m.mean_nm,
                    "epe_max_abs_nm": epe_m.max_abs_nm,
                    "epe_std_nm": epe_m.std_nm,
                    "design_paired": False,
                }
            )

            if layout is not None:
                features = extract_layout_features(
                    layout, config.source_type, layout_id, pixel_size_nm, cd=layout_m
                )
                feature_rows.append(features.__dict__)

    table = pd.DataFrame(rows)

    # 유사도 매칭용 레이아웃 특징은 위 루프에서 이미 로드/측정한 layout 배열과
    # layout_m을 그대로 재사용한다 (data_root 전체를 다시 스캔·재측정하는
    # build_layout_feature_table 호출을 피하기 위함).
    feature_table = pd.DataFrame(feature_rows)
    matched = match_similar_layouts(feature_table)
    table = table.merge(
        matched[["source_type", "layout_id", "similar_group_id", "similarity_distance"]],
        on=["source_type", "layout_id"],
        how="left",
    )

    return table


def cd_table_from_comparison(comparison_table: pd.DataFrame) -> pd.DataFrame:
    """`build_comparison_table` 결과에서 `build_cd_table`과 동일한 기본 CD 컬럼만 뽑는다.

    두 테이블 모두 같은 `_cd_row`로 기본 컬럼을 채우므로, 이미
    `build_comparison_table`을 호출했다면 `build_cd_table`로 데이터셋 전체를
    다시 스캔·재측정할 필요가 없다.
    """
    return comparison_table[CD_TABLE_COLUMNS].copy()


def summarize_comparison_by_source(comparison_table: pd.DataFrame) -> pd.DataFrame:
    """`build_comparison_table` 결과를 OAI(source_type)별로 요약한다.

    EPE는 |mean EPE|의 평균(전형적인 치우침 크기)과 |EPE|의 최대값(최악의
    단일 지점 편차)을 함께 보고, mask bias/area ratio/corner rounding은
    OAI 그룹 평균으로 요약한다.
    """
    summary = (
        comparison_table.groupby("source_type")
        .agg(
            n_layouts=("layout_id", "count"),
            epe_abs_mean_nm=("epe_mean_nm", lambda s: s.abs().mean()),
            epe_max_abs_nm=("epe_max_abs_nm", "max"),
            mask_bias_mean_nm=("mask_bias_nm", "mean"),
            mask_layout_area_ratio_mean=("mask_layout_area_ratio", "mean"),
            corner_rounding_score_mean=("corner_rounding_score", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values("epe_abs_mean_nm").reset_index(drop=True)
