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


def _plot_stage_row(
    axes,
    row_idx: int,
    config: ProcessConfig | None,
    layout_id: str | None,
    stages: list[str],
    row_label: str,
) -> None:
    """한 행(row)에 `layout_id`의 stage별(layout/mask/contour/...) 이미지를 그린다.

    `layout_id`가 `None`이면(예: 유사 레이아웃 그룹에 해당 OAI 매칭이 없는 경우)
    빈 셀에 축/제목/라벨만 채워 넣는다.
    """
    for col, stage in enumerate(stages):
        ax = axes[row_idx][col]
        img_path = config.dir_path / stage / f"{layout_id}.png" if config is not None and layout_id is not None else None
        if img_path is not None and img_path.exists():
            ax.imshow(Image.open(img_path), cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        if row_idx == 0:
            ax.set_title(stage)
        if col == 0:
            ax.set_ylabel(row_label, fontsize=9)


def plot_epe_extreme_gallery(
    configs: list[ProcessConfig], comparison_table: pd.DataFrame, out_path: Path
) -> None:
    """OAI별 `epe_max_abs_nm` 최소/최대 layout_id의 layout/mask/contour를 나란히 비교한다."""
    stages = ["layout", "mask", "contour"]
    config_by_source = {c.source_type: c for c in configs}

    cases = []
    for source_type in sorted(comparison_table["source_type"].unique()):
        sub = comparison_table.loc[
            comparison_table.source_type == source_type, ["layout_id", "epe_max_abs_nm"]
        ].dropna()
        if sub.empty or source_type not in config_by_source:
            continue
        min_row = sub.loc[sub["epe_max_abs_nm"].idxmin()]
        max_row = sub.loc[sub["epe_max_abs_nm"].idxmax()]
        cases.append((source_type, "최소 |EPE|", min_row))
        cases.append((source_type, "최대 |EPE|", max_row))

    fig, axes = plt.subplots(
        len(cases), len(stages), figsize=(3 * len(stages), 3 * len(cases)), squeeze=False
    )
    for row_idx, (source_type, label, row) in enumerate(cases):
        row_label = f"{source_type}\n{label}\n{row['layout_id']} ({row['epe_max_abs_nm']:.1f}nm)"
        _plot_stage_row(axes, row_idx, config_by_source[source_type], row["layout_id"], stages, row_label)

    fig.suptitle("OAI별 |EPE| 최소/최대 사례: layout/mask/contour 비교")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_similar_group_gallery(
    configs: list[ProcessConfig],
    comparison_table: pd.DataFrame,
    out_path: Path,
    n_groups: int = 3,
) -> None:
    """`similarity_distance`가 가장 작은(매칭 신뢰도가 가장 높은) `similar_group_id`
    몇 개를 골라, 3개 OAI의 layout/mask/contour를 나란히 비교한다.

    같은 레이아웃 스칼라 특징으로 매칭됐지만 실제로는 서로 다른 디자인이므로(unpaired),
    OAI가 달라졌을 때 OPC/EPE가 어떻게 달라지는지를 시각적으로 보여주는 용도다.
    """
    stages = ["layout", "mask", "contour"]
    config_by_source = {c.source_type: c for c in configs}
    source_types = sorted(comparison_table["source_type"].unique())

    grouped = comparison_table.dropna(subset=["similar_group_id"])
    group_order = (
        grouped.groupby("similar_group_id")["similarity_distance"].mean().sort_values().index[:n_groups]
    )

    n_rows = max(len(group_order) * len(source_types), 1)
    fig, axes = plt.subplots(
        n_rows, len(stages), figsize=(3 * len(stages), 3 * n_rows), squeeze=False
    )

    row_idx = 0
    for group_id in group_order:
        group_rows = grouped[grouped.similar_group_id == group_id]
        for source_type in source_types:
            if source_type not in config_by_source:
                continue
            match = group_rows[group_rows.source_type == source_type]
            layout_id = match.iloc[0]["layout_id"] if not match.empty else None
            row_label = f"group {group_id}\n{source_type}" + (f"\n{layout_id}" if layout_id else "\n(없음)")
            _plot_stage_row(axes, row_idx, config_by_source[source_type], layout_id, stages, row_label)
            row_idx += 1

    fig.suptitle("유사 레이아웃 그룹별 OAI 비교 (근사 paired): layout/mask/contour")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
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
