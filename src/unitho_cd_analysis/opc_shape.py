"""mask 이미지의 OPC(광 근접 보정) 형상 지표: CD bias, 면적비, 코너 라운딩.

layout은 설계 의도(직각 코너를 갖는 Manhattan 폴리곤)이고 mask는 그 설계를
OPC까지 반영해 실제 노광에 쓰는 패턴이다. 회절 보정을 위해 mask는 layout보다
선폭이 미리 넓혀지거나(bias) 코너가 깎이거나 보강되는 식으로 달라지는데, 이
모듈은 그 차이를 정량화한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cd_extraction import PIXEL_SIZE_NM, CDMeasurement, measure_cd, median_bias_nm

# 코너 라운딩 점수를 잴 정사각 윈도우의 기본 반경(px).
DEFAULT_CORNER_RADIUS_PX = 4

# 스태어케이스로 갈라져 나온 인접 contour 점들을 같은 물리적 코너로 묶는 거리(px).
_CORNER_MERGE_DIST_PX = 2


@dataclass
class MaskShapeMetrics:
    mask_cd_median_nm: float
    mask_bias_nm: float
    mask_layout_area_ratio: float
    corner_rounding_score: float

    @classmethod
    def empty(cls) -> "MaskShapeMetrics":
        return cls(
            mask_cd_median_nm=float("nan"),
            mask_bias_nm=float("nan"),
            mask_layout_area_ratio=float("nan"),
            corner_rounding_score=float("nan"),
        )


def mask_layout_area_ratio(layout: np.ndarray, mask: np.ndarray) -> float:
    """mask 전경 픽셀수 / layout 전경 픽셀수. layout이 비어 있으면 NaN."""
    layout_px = int(layout.sum())
    if layout_px == 0:
        return float("nan")
    return float(mask.sum()) / layout_px


def find_corners(layout: np.ndarray) -> list[tuple[int, int]]:
    """layout 폴리곤의 직각 코너(꼭짓점) 좌표를 (x, y)로 반환.

    Manhattan geometry이므로 `cv2.CHAIN_APPROX_SIMPLE`로 얻는 contour 점들이
    대체로 직각 코너 위치다 (직선 구간 위의 점들은 이미 양 끝점으로 압축되어
    있음). 다만 concave(오목) 코너에서는 OpenCV가 픽셀 단위로 1px 대각선
    계단을 그리며 같은 물리적 코너를 2~3개의 인접 점으로 쪼개 반환하므로,
    이를 하나로 합친다.

    두 점이 같은 물리적 코너의 계단 잔재인지는 좌표 근접성만으로 판단하지
    않는다 — 진짜 Manhattan 폴리곤에서 서로 다른 두 코너는 항상 수평 또는
    수직 직선(dx==0 또는 dy==0)으로 이어지므로, 폭이 `_CORNER_MERGE_DIST_PX`
    이하인 좁은 feature에서는 그 거리만으로 합치면 서로 다른 코너(예: 좁은
    직사각형의 좌우 코너)까지 잘못 하나로 뭉개진다. 반면 계단 잔재는 두
    좌표가 함께 바뀌는 대각선 이동(dx!=0 그리고 dy!=0)이라 정상적인 직선
    구간과 구별된다. 같은 contour 안에서 traversal 순서상 바로 앞 점과만
    비교해, 서로 다른 shape이나 멀리 떨어진 코너가 우연히 좌표가 가까워서
    잘못 합쳐지는 것도 막는다.
    """
    if not layout.any():
        return []
    contours, _ = cv2.findContours(
        layout.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    merged: list[tuple[int, int]] = []
    for contour in contours:
        last: tuple[int, int] | None = None
        for x, y in contour.reshape(-1, 2):
            x, y = int(x), int(y)
            if last is not None:
                dx, dy = abs(x - last[0]), abs(y - last[1])
                if 0 < dx <= _CORNER_MERGE_DIST_PX and 0 < dy <= _CORNER_MERGE_DIST_PX:
                    continue
            merged.append((x, y))
            last = (x, y)
    return merged


def corner_rounding_score(
    layout: np.ndarray, mask: np.ndarray, radius: int = DEFAULT_CORNER_RADIUS_PX
) -> float:
    """코너마다 layout-mask 픽셀 불일치 비율을 재고 평균한 라운딩 점수.

    각 코너를 중심으로 한 (2*radius+1) 정사각 윈도우 안에서 layout과 mask가
    다른(XOR) 픽셀의 비율을 그 코너의 라운딩 점수로 삼는다: 코너가 깎였든
    (mask에서 사라짐) 보강됐든(mask에서 채워짐) 값이 커진다. 코너가 없으면 NaN.

    이미지 테두리에 걸친 코너의 윈도우가 잘려 분모가 작아지는 경계 효과를
    피하기 위해, `measure_cd`와 같은 방식으로 배경 padding을 두른 뒤 잰다.
    """
    corners = find_corners(layout)
    if not corners:
        return float("nan")

    padded_layout = np.pad(layout, radius, mode="constant", constant_values=False)
    padded_mask = np.pad(mask, radius, mode="constant", constant_values=False)

    scores = []
    for x, y in corners:
        # 원본 좌표 (x, y)는 padding만큼 이동한 (x+radius, y+radius)가 중심.
        y0, y1 = y, y + 2 * radius + 1
        x0, x1 = x, x + 2 * radius + 1
        diff = np.logical_xor(padded_layout[y0:y1, x0:x1], padded_mask[y0:y1, x0:x1])
        scores.append(float(diff.mean()))
    return float(np.mean(scores))


def measure_mask_shape(
    layout: np.ndarray,
    mask: np.ndarray,
    pixel_size_nm: float = PIXEL_SIZE_NM,
    corner_radius_px: int = DEFAULT_CORNER_RADIUS_PX,
    layout_cd: CDMeasurement | None = None,
) -> MaskShapeMetrics:
    """layout/mask 이진 배열 쌍에서 4개 mask 형상 지표를 한 번에 계산.

    `layout_cd`를 넘기면 layout CD 측정을 다시 하지 않고 재사용한다(호출자가
    이미 같은 layout에 대해 `measure_cd`를 실행해 둔 경우 중복 계산을 피하기 위함).
    """
    if layout_cd is None:
        layout_cd = measure_cd(layout, pixel_size_nm)
    mask_cd = measure_cd(mask, pixel_size_nm)

    return MaskShapeMetrics(
        mask_cd_median_nm=mask_cd.median_nm,
        mask_bias_nm=median_bias_nm(layout_cd, mask_cd),
        mask_layout_area_ratio=mask_layout_area_ratio(layout, mask),
        corner_rounding_score=corner_rounding_score(layout, mask, corner_radius_px),
    )
