"""집계 결과 시각화."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .dataset import ProcessConfig

# 그래프 제목/축 라벨에 한글을 쓰므로, 시스템에 있는 한글 폰트를 찾아 지정한다
# (기본 DejaVu Sans는 한글 글리프가 없어 글자가 깨진다).
_KOREAN_FONT_CANDIDATES = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]
_available = {f.name for f in fm.fontManager.ttflist}
for _font in _KOREAN_FONT_CANDIDATES:
    if _font in _available:
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False

SOURCE_COLORS = {"Annular": "#4C72B0", "Bulleye": "#DD8452", "Circular": "#55A868"}


def _color(source_type: str) -> str:
    return SOURCE_COLORS.get(source_type, "#888888")


def _boxplot(cd_table: pd.DataFrame, column: str, ylabel: str, title: str, out_path: Path) -> None:
    order = sorted(cd_table["source_type"].unique())
    data = [cd_table.loc[cd_table.source_type == s, column].dropna() for s in order]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=False)
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(_color(s))
        patch.set_alpha(0.7)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cd_bias_boxplot(cd_table: pd.DataFrame, out_path: Path) -> None:
    _boxplot(
        cd_table,
        "cd_bias_nm",
        "CD bias = contour CD - layout CD (nm)",
        "Source 타입별 CD bias (레이아웃 200개 기준)",
        out_path,
    )


def plot_cd_spread_boxplot(cd_table: pd.DataFrame, out_path: Path) -> None:
    _boxplot(
        cd_table,
        "contour_cd_spread_nm",
        "Shape별 median 중심화 후 선폭 표준편차 (nm)",
        "Source 타입별 within-shape CD spread 비교",
        out_path,
    )


def plot_cd_linearity(cd_table: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for s in sorted(cd_table["source_type"].unique()):
        sub = cd_table[cd_table.source_type == s]
        ax.scatter(
            sub["layout_cd_median_nm"],
            sub["contour_cd_median_nm"],
            s=10,
            alpha=0.5,
            label=s,
            color=_color(s),
        )
    lo = min(cd_table["layout_cd_median_nm"].min(), cd_table["contour_cd_median_nm"].min())
    hi = max(cd_table["layout_cd_median_nm"].max(), cd_table["contour_cd_median_nm"].max())
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.8, linestyle="--", label="y = x (이상적)")
    ax.set_xlabel("Layout(design) CD median (nm)")
    ax.set_ylabel("Contour(printed) CD median (nm)")
    ax.set_title("CD linearity: 설계 대비 실제 인쇄 CD")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_gallery(configs: list[ProcessConfig], layout_id: str, out_path: Path) -> None:
    stages = ["layout", "mask", "contour", "source"]
    fig, axes = plt.subplots(
        len(configs), len(stages), figsize=(3 * len(stages), 3 * len(configs)), squeeze=False
    )

    for row, config in enumerate(configs):
        for col, stage in enumerate(stages):
            ax = axes[row][col]
            img_path = config.dir_path / stage / f"{layout_id}.png"
            if img_path.exists():
                ax.imshow(Image.open(img_path), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(stage)
            if col == 0:
                ax.set_ylabel(config.source_type, fontsize=11)

    fig.suptitle(f"샘플 패턴 {layout_id}: source 타입별 layout/mask/contour/source 비교")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
