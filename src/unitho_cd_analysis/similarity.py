"""레이아웃 스칼라 특징으로 3개 OAI(source_type) 서브셋의 레이아웃을 근사(pseudo)
paired 매칭하는 로직.

`layout_id`가 같아도 OAI 서브셋마다 실제 디자인이 다르므로(SPEC.md "확정된 사실"
참고) 진짜 paired 비교는 불가능하다. 대신 레이아웃 자체의 형상 특징(설계 CD,
전경 밀도, 연결요소 개수)이 가장 비슷한 것끼리 묶어 대략적인 대응 관계를 만든다.
`similarity_distance`로 매칭 신뢰도를 함께 노출하며, 임계값으로 걸러내지는 않는다
(필터링 여부는 소비자 몫).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .cd_extraction import PIXEL_SIZE_NM, CDMeasurement, load_binary_mask, measure_cd
from .dataset import discover_configs, layout_images

FEATURE_COLUMNS = ["layout_cd_median_nm", "foreground_density", "n_components"]


@dataclass(frozen=True)
class LayoutFeatures:
    source_type: str
    layout_id: str
    layout_cd_median_nm: float
    foreground_density: float
    n_components: int


def extract_layout_features(
    layout: np.ndarray,
    source_type: str,
    layout_id: str,
    pixel_size_nm: float = PIXEL_SIZE_NM,
    cd: CDMeasurement | None = None,
) -> LayoutFeatures:
    """단일 layout 이진 마스크에서 매칭용 스칼라 특징 벡터를 뽑는다.

    `cd`를 넘기면 layout CD 측정을 다시 하지 않고 재사용한다(호출자가 이미
    같은 layout에 대해 `measure_cd`를 실행해 둔 경우 중복 계산을 피하기 위함).
    """
    if cd is None:
        cd = measure_cd(layout, pixel_size_nm)
    density = float(layout.sum()) / layout.size if layout.size else float("nan")
    _, n_components = ndimage.label(layout)
    return LayoutFeatures(
        source_type=source_type,
        layout_id=layout_id,
        layout_cd_median_nm=cd.median_nm,
        foreground_density=density,
        n_components=n_components,
    )


def build_layout_feature_table(
    data_root: Path, pixel_size_nm: float = PIXEL_SIZE_NM
) -> pd.DataFrame:
    """data_root 아래 모든 config의 layout 이미지에서 특징 테이블을 만든다."""
    configs = discover_configs(data_root)
    if not configs:
        raise FileNotFoundError(
            f"'{data_root}'에서 공정 config 폴더를 찾지 못했습니다. "
            "scripts/download_data.py를 먼저 실행했는지 확인하세요."
        )

    rows = []
    for config in configs:
        for layout_path in layout_images(config):
            layout = load_binary_mask(str(layout_path))
            features = extract_layout_features(
                layout, config.source_type, layout_path.stem, pixel_size_nm
            )
            rows.append(features.__dict__)

    return pd.DataFrame(rows)


def _zscore(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """전체 pool 기준 z-score로 정규화한 특징 행렬.

    - std가 0인 컬럼(상수)은 매칭에 기여하지 않도록 0으로 둔다.
    - 평균/표준편차는 NaN을 무시하고 계산한다(`measure_cd`가 skeleton 점이 부족한
      레이아웃에 대해 `NaN`을 반환할 수 있음). 그렇지 않으면 단 하나의 NaN 셀이
      `mean`/`std`를 통째로 NaN으로 만들어 그 컬럼의 모든 행이 오염된다.
    - 개별 셀이 NaN이면(그 레이아웃 자체의 특징 하나를 못 구한 경우) 정규화 후
      0(=평균)으로 채운다. 그 특징에서는 "평범함"으로 취급하고 나머지 특징으로
      매칭하게 하려는 의도이며, NaN을 그대로 두면 그 행이 포함된 모든 거리 계산이
      NaN으로 전파된다.
    """
    values = frame[columns].to_numpy(dtype=float)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    std_safe = np.where(std == 0, 1.0, std)
    normalized = (values - mean) / std_safe
    normalized[:, std == 0] = 0.0
    return np.nan_to_num(normalized, nan=0.0)


def _bipartite_match(distance_matrix: np.ndarray) -> np.ndarray:
    """`distance_matrix`(reference 행 x 다른 source 열)에서 전역 비용 합이 최소인
    1:1 배정을 정확히 구한다(Hungarian 알고리즘, `scipy.optimize.linear_sum_assignment`).

    반환값은 길이 R(=reference 개수)인 배열로, i번째 reference에 배정된 다른 source
    쪽 열 인덱스(배정 실패 시 -1, 다른 source 풀이 reference보다 작을 때만 발생).
    """
    n_ref, n_other = distance_matrix.shape
    assigned_other = np.full(n_ref, -1, dtype=np.int64)
    if n_ref == 0 or n_other == 0:
        return assigned_other

    ref_idx, other_idx = linear_sum_assignment(distance_matrix)
    assigned_other[ref_idx] = other_idx
    return assigned_other


def match_similar_layouts(
    frame: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    source_col: str = "source_type",
    id_col: str = "layout_id",
    reference_source: str | None = None,
) -> pd.DataFrame:
    """source_type이 3개(이상) 섞인 레이아웃 특징 테이블에서, 서로 가장 가까운
    레이아웃끼리 triplet으로 묶어 `similar_group_id`/`similarity_distance`를 붙인다.

    `reference_source`(미지정 시 정렬 순서상 첫 source_type)와 나머지 각
    source_type 사이에서, (z-score 정규화한 `feature_columns` 기준) 유클리디안
    거리 합이 최소가 되는 1:1 배정을 Hungarian 알고리즘으로 정확히 구한다(교체
    없음 — 한 번 배정된 레이아웃은 다른 그룹에 다시 배정되지 않는다). reference와
    다른 source 각각의 풀 크기가 같으면(이 데이터셋처럼 각 source가 200개씩이면)
    결과는 전단사(bijection)가 되어 모든 레이아웃이 정확히 하나의 그룹에 속한다.
    풀 크기가 다르면 배정받지 못한 reference 레이아웃은 그룹이 없다
    (`similar_group_id`가 NaN).

    `similarity_distance`는 그룹 내 (reference, 다른 source) 쌍별 거리의 평균이다.

    `frame`이 빈 테이블이면(예: 호출자가 layout 이미지를 하나도 못 읽은 경우)
    매칭할 대상이 없으므로 `similar_group_id`/`similarity_distance` 컬럼만 빈
    채로 붙여 반환한다 — `frame[source_col]`에서 바로 `KeyError`가 나는 대신,
    다른 결측 케이스(예: mask가 없어 `mask_bias_nm`이 NaN인 행)와 마찬가지로
    "값 없음"으로 조용히 처리한다. `frame`이 `pd.DataFrame([])`처럼 컬럼 자체가
    없는 완전히 빈 테이블이어도, 호출자가 `source_col`/`id_col` 기준으로
    merge할 수 있도록 그 두 컬럼은 빈 채로라도 보장해 둔다.
    """
    frame = frame.reset_index(drop=True)
    if frame.empty:
        result = frame.copy()
        for col in (source_col, id_col):
            if col not in result.columns:
                result[col] = pd.Series(dtype=object)
        result["similar_group_id"] = pd.array([], dtype="Int64")
        result["similarity_distance"] = pd.array([], dtype=float)
        return result

    sources = sorted(frame[source_col].unique())
    if reference_source is None:
        reference_source = sources[0]
    other_sources = [s for s in sources if s != reference_source]

    normalized = _zscore(frame, feature_columns)
    positions_by_source = {
        s: np.flatnonzero((frame[source_col] == s).to_numpy()) for s in sources
    }
    ref_positions = positions_by_source[reference_source]

    # 다른 source마다 독립적으로 전역 최소 비용 1:1 배정을 구한다.
    assignment_by_other: dict[object, np.ndarray] = {}
    dist_matrix_by_other: dict[object, np.ndarray] = {}
    for other in other_sources:
        other_positions = positions_by_source[other]
        dist_matrix = np.linalg.norm(
            normalized[ref_positions][:, None, :] - normalized[other_positions][None, :, :],
            axis=2,
        )
        assignment_by_other[other] = _bipartite_match(dist_matrix)
        dist_matrix_by_other[other] = dist_matrix

    group_id = np.full(len(frame), -1, dtype=np.int64)
    distance = np.full(len(frame), np.nan, dtype=float)

    for gid, ref_pos in enumerate(ref_positions):
        member_positions = [ref_pos]
        pair_distances = []
        complete = True
        for other in other_sources:
            other_positions = positions_by_source[other]
            other_col = assignment_by_other[other][gid]
            if other_col == -1:
                complete = False
                break
            member_positions.append(other_positions[other_col])
            pair_distances.append(float(dist_matrix_by_other[other][gid, other_col]))

        if not complete:
            continue

        mean_distance = float(np.mean(pair_distances))
        for pos in member_positions:
            group_id[pos] = gid
            distance[pos] = mean_distance

    result = frame.copy()
    result["similar_group_id"] = pd.array(
        np.where(group_id == -1, pd.NA, group_id), dtype="Int64"
    )
    result["similarity_distance"] = distance
    return result
