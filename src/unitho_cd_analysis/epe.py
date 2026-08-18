"""layout-contour 쌍에서 edge-normal 방식으로 EPE(Edge Placement Error)를 측정하는 로직.

layout은 설계 의도(원하는 패턴), contour는 노광 후 실제 인쇄된 패턴이다. EPE는
layout 폴리곤의 각 edge를 따라 픽셀 단위(약 11.72nm)로 균일하게 평가점을 배치하고,
그 지점에서 edge의 법선 방향으로 layout 경계와 contour 경계 사이의 부호 있는 거리를
잰 값이다.

이 데이터셋은 Manhattan geometry(직각 폴리곤)이므로 모든 edge는 수평 또는 수직이고,
법선은 각각 수직(y축)/수평(x축) 방향이다. layout의 전경/배경 전환이 일어나는 모든
픽셀(행 또는 열)이 곧 1px 간격의 평가점이므로, 별도 contour tracing 없이 배열 diff로
바로 평가점을 얻는다.

부호 규칙: 패턴이 설계보다 바깥으로 커진 방향(성장)이 양수, 안으로 줄어든 방향
(수축)이 음수.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cd_extraction import PIXEL_SIZE_NM

# 평가점에서 법선 방향으로 대응하는 contour 경계를 찾기 위해 스캔하는 최대 거리(px).
# 이 거리 안에 경계가 없으면 대응하는 feature가 없다고 보고 해당 평가점을 스킵한다.
DEFAULT_MAX_SEARCH_PX = 50


@dataclass
class EPEMeasurement:
    values_nm: np.ndarray

    @classmethod
    def empty(cls) -> "EPEMeasurement":
        return cls(values_nm=np.array([]))

    @property
    def n(self) -> int:
        return int(self.values_nm.size)

    @property
    def mean_nm(self) -> float:
        return float(np.mean(self.values_nm)) if self.n else float("nan")

    @property
    def max_abs_nm(self) -> float:
        return float(np.max(np.abs(self.values_nm))) if self.n else float("nan")

    @property
    def std_nm(self) -> float:
        return float(np.std(self.values_nm)) if self.n else float("nan")


def _signed_offset_px(line: np.ndarray, start_idx: int, outward: int, max_search: int) -> float:
    """layout 경계 지점(`start_idx`)에서 법선 방향(`outward`, +1/-1)으로 스캔해
    `line`(contour의 같은 행/열)의 경계까지 부호 있는 거리를 픽셀 단위로 구한다.

    layout 경계 지점은 layout 전경의 가장 바깥쪽 픽셀이다. contour도 그 지점이
    전경이면 배경이 나올 때까지 바깥으로 몇 px 더 이어지는지 세어 양수로 반환하고
    (패턴이 커짐), 그 지점이 이미 배경이면 반대(안쪽) 방향으로 몇 px 만에 전경을
    만나는지 세어 음수로 반환한다(패턴이 줄어듦). 두 방향 모두, `max_search` px
    안에 경계를 찾지 못하거나(성장/수축이 비정상적으로 큼) 이미지 배열 끝에
    닿아 더 이상 판단할 수 없으면 대응 feature가 없다고 보고 NaN을 반환한다.
    """
    n = line.size
    if line[start_idx]:
        # 성장 거리 k를 감지하려면 k+1번째 스캔 지점에서 배경을 찾아야 하므로
        # (offset = steps - 1), 수축 branch와 같은 최대 크기(max_search)를 표현하려면
        # steps를 max_search + 1까지 돌려야 한다.
        i = start_idx
        for steps in range(1, max_search + 2):
            nxt = i + outward
            if not (0 <= nxt < n):
                return float("nan")
            if not line[nxt]:
                if nxt == 0 or nxt == n - 1:
                    # index 0/n-1은 measure_epe가 1px 배경 padding으로 덧붙인
                    # 합성 셀이라 실제 관측이 아니다 - 원본 타일 경계 밖으로
                    # 패턴이 얼마나 더 이어지는지 알 수 없으므로(occluded),
                    # "성장 0px"로 확정하지 않고 판정 불가(NaN)로 둔다.
                    return float("nan")
                return float(steps - 1)
            i = nxt
        return float("nan")

    inward = -outward
    i = start_idx
    for steps in range(1, max_search + 1):
        nxt = i + inward
        if not (0 <= nxt < n):
            return float("nan")
        if line[nxt]:
            return float(-steps)
        i = nxt
    return float("nan")


def measure_epe(
    layout: np.ndarray,
    contour: np.ndarray,
    pixel_size_nm: float = PIXEL_SIZE_NM,
    max_search_px: int = DEFAULT_MAX_SEARCH_PX,
) -> EPEMeasurement:
    """layout/contour 이진 배열 쌍에서 edge-normal EPE 분포를 추출한다.

    이미지 테두리에 닿은 feature는 `measure_cd`와 동일하게 1px 배경 padding으로
    경계 효과를 완화한다.
    """
    empty = EPEMeasurement.empty()
    if not layout.any():
        return empty

    padded_layout = np.pad(layout, 1, mode="constant", constant_values=False)
    padded_contour = np.pad(contour, 1, mode="constant", constant_values=False)

    offsets_px: list[float] = []

    # 수평 edge(위/아래 경계) -> 법선은 수직 방향 -> 열을 고정하고 행 방향으로 스캔.
    diff_v = padded_layout[1:, :].astype(np.int8) - padded_layout[:-1, :].astype(np.int8)

    top_rows, top_cols = np.nonzero(diff_v == 1)
    for r, c in zip(top_rows, top_cols):
        row = r + 1  # layout 전경이 시작되는 행 (위쪽 경계)
        offsets_px.append(
            _signed_offset_px(padded_contour[:, c], row, outward=-1, max_search=max_search_px)
        )

    bottom_rows, bottom_cols = np.nonzero(diff_v == -1)
    for r, c in zip(bottom_rows, bottom_cols):
        row = r  # layout 전경이 끝나는 행 (아래쪽 경계)
        offsets_px.append(
            _signed_offset_px(padded_contour[:, c], row, outward=1, max_search=max_search_px)
        )

    # 수직 edge(좌/우 경계) -> 법선은 수평 방향 -> 행을 고정하고 열 방향으로 스캔.
    diff_h = padded_layout[:, 1:].astype(np.int8) - padded_layout[:, :-1].astype(np.int8)

    left_rows, left_cols = np.nonzero(diff_h == 1)
    for r, c in zip(left_rows, left_cols):
        col = c + 1  # layout 전경이 시작되는 열 (왼쪽 경계)
        offsets_px.append(
            _signed_offset_px(padded_contour[r, :], col, outward=-1, max_search=max_search_px)
        )

    right_rows, right_cols = np.nonzero(diff_h == -1)
    for r, c in zip(right_rows, right_cols):
        col = c  # layout 전경이 끝나는 열 (오른쪽 경계)
        offsets_px.append(
            _signed_offset_px(padded_contour[r, :], col, outward=1, max_search=max_search_px)
        )

    values_px = np.array([v for v in offsets_px if not np.isnan(v)])
    return EPEMeasurement(values_nm=values_px * pixel_size_nm)
