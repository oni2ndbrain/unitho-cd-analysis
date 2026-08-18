"""Contour 이미지에서 선폭(CD)을 추출하는 핵심 로직.

이진 라인/스페이스 패턴에서 CD를 재는 표준적인 방법 중 하나인
'거리변환(distance transform) + skeleton' 기법을 사용한다:
전경(흰색, 인쇄된 패턴) 각 픽셀에서 가장 가까운 배경까지의 거리를 구하고,
그 거리장(distance field)을 패턴의 중심선(skeleton)에서만 샘플링하면
skeleton 위 각 지점에서의 로컬 반폭(half-width)을 얻는다.
반폭의 2배가 그 지점의 선폭이고, 픽셀 크기(nm/px)를 곱하면 실제 CD(nm)가 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

# Unitho 2.0: 6000nm field of view / 512px
PIXEL_SIZE_NM = 6000.0 / 512.0


@dataclass
class CDMeasurement:
    widths_nm: np.ndarray
    component_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))

    @classmethod
    def empty(cls) -> "CDMeasurement":
        return cls(widths_nm=np.array([]))

    @property
    def n(self) -> int:
        return int(self.widths_nm.size)

    @property
    def median_nm(self) -> float:
        return float(np.median(self.widths_nm)) if self.n else float("nan")

    @property
    def mean_nm(self) -> float:
        return float(np.mean(self.widths_nm)) if self.n else float("nan")

    @property
    def std_nm(self) -> float:
        return float(np.std(self.widths_nm)) if self.n else float("nan")

    @property
    def p10_nm(self) -> float:
        return float(np.percentile(self.widths_nm, 10)) if self.n else float("nan")

    @property
    def p90_nm(self) -> float:
        return float(np.percentile(self.widths_nm, 90)) if self.n else float("nan")

    @property
    def within_shape_spread_nm(self) -> float:
        """각 연결된 shape을 자신의 median 선폭으로 중심화한 뒤의 표준편차.

        이 데이터셋의 layout은 한 이미지 안에 폭이 다른 여러 shape(굵은 pad +
        가는 트레이스 등)이 섞여 있는 경우가 많다. widths_nm 전체의 std를 그냥
        쓰면 shape 간 '설계상' 폭 차이가 섞여 들어가 값이 크게 부풀려진다.
        shape(connected component)별로 자기 median을 빼고 나서 합쳐 std를
        내면 그 폭 차이는 상쇄된다.

        주의: 이름과 달리 진짜 LWR(Line Width Roughness, nm 단위의 미세한
        edge 흔들림)는 아니다. 실측해보면 이 값은 수백 nm 단위로, 같은
        connected component 안에서도 (예: 가는 트레이스가 넓은 pad로
        이어지는) 의도된 설계 단차가 여전히 섞여 있기 때문이다. 즉 이 값은
        '하나의 연결된 shape 내부에서 CD가 얼마나 균일한가'를 보는
        지표이지, 공정 유발 edge roughness만 분리해낸 값이 아니다.
        """
        if self.n == 0:
            return float("nan")
        centered = np.empty_like(self.widths_nm)
        for cid in np.unique(self.component_ids):
            m = self.component_ids == cid
            centered[m] = self.widths_nm[m] - np.median(self.widths_nm[m])
        return float(np.std(centered))


def load_binary_mask(png_path: str, threshold: int = 127) -> np.ndarray:
    """PNG를 읽어 전경(흰색=True)/배경(검은색=False) 불리언 배열로 변환."""
    img = Image.open(png_path).convert("L")
    return np.array(img) > threshold


def measure_cd(
    mask: np.ndarray,
    pixel_size_nm: float = PIXEL_SIZE_NM,
    min_skeleton_points: int = 5,
) -> CDMeasurement:
    """이진 마스크에서 skeleton 기반 CD 분포를 추출한다.

    이미지 테두리에 닿은 feature는 거리변환이 왜곡되므로, 1px 배경
    padding을 둘러 경계 효과를 완화한다 (원 이미지 밖 실제 형상까지
    복원하지는 못하므로 경계에 걸친 feature의 CD는 다소 오차를 가질 수 있음).
    """
    empty = CDMeasurement.empty()
    if not mask.any():
        return empty

    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    dist = ndimage.distance_transform_edt(padded)
    skel = skeletonize(padded)

    widths_px = dist[skel] * 2.0
    if widths_px.size < min_skeleton_points:
        return empty

    labels, _ = ndimage.label(padded)
    component_ids = labels[skel]

    return CDMeasurement(widths_nm=widths_px * pixel_size_nm, component_ids=component_ids)


def median_bias_nm(reference: CDMeasurement, other: CDMeasurement) -> float:
    """other.median_nm - reference.median_nm. 둘 중 하나라도 측정점이 없으면 NaN."""
    if not reference.n or not other.n:
        return float("nan")
    return other.median_nm - reference.median_nm
