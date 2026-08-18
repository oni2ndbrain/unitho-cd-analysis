"""Unitho CD 분석 대시보드.

data/raw의 (layout, contour) 이미지에서 CD를 추출해 source 타입별 재현
충실도/균일성을 비교하고, layout id별 실제 이미지를 인터랙티브하게 볼 수 있다.
scripts/run_analysis.py의 정적 산출물(output/)과 같은 데이터를 다루지만,
필터링과 이미지 드릴다운을 인터랙티브하게 제공한다.

"OAI/OPC/EPE 비교" 탭은 oai_opc_epe_comparison.csv(issue 04)와 대표 사례
갤러리(issue 05)를 같은 인터랙티브 필터링/드릴다운 UX로 확장한다.
"""

import random
import sys
from pathlib import Path

import altair as alt
import pandas as pd

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from unitho_cd_analysis import (
    PIXEL_SIZE_NM,
    build_comparison_table,
    cd_table_from_comparison,
    discover_configs,
    summarize_by_source,
    summarize_comparison_by_source,
)

DATA_ROOT = ROOT / "data" / "raw"
OUTPUT_ROOT = ROOT / "output"
STAGES = ["layout", "mask", "contour", "source"]
OPC_STAGES = ["layout", "mask", "contour"]
SOURCE_COLOR_SCALE = alt.Scale(
    domain=["Annular", "Bulleye", "Circular"],
    range=["#4C72B0", "#DD8452", "#55A868"],
)

st.set_page_config(
    page_title="Unitho CD 분석",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)


def _layout_id_picker(ids: list[str], state_key: str, button_key: str) -> str:
    """Selectbox + "랜덤 샘플" 버튼으로 layout id 하나를 고르게 한다.

    on_click 콜백은 위젯이 다시 만들어지기 전에 실행되므로 여기서
    session_state를 바꾸는 것은 안전하다 (버튼 콜백 밖에서 같은 run 안에
    selectbox 생성 이후 바꾸면 StreamlitAPIException이 난다).
    """
    if state_key not in st.session_state:
        st.session_state[state_key] = ids[0]

    def _pick_random() -> None:
        st.session_state[state_key] = random.choice(ids)

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.selectbox("Layout id 선택", ids, key=state_key, width=200)
        st.button(":material/casino: 랜덤 샘플", type="tertiary", on_click=_pick_random, key=button_key)

    return st.session_state[state_key]


def _render_stage_images(config, layout_id: str | None, stages: list[str]) -> None:
    """`config`의 `layout_id`에 대해 stage별(layout/mask/contour/...) 이미지를 한 행으로 보여준다."""
    cols = st.columns(len(stages))
    for col, stage in zip(cols, stages):
        img_path = config.dir_path / stage / f"{layout_id}.png" if layout_id is not None else None
        with col:
            if img_path is not None and img_path.exists():
                st.image(str(img_path), caption=stage)
            else:
                st.caption(f"{stage} 없음")


@st.cache_data(ttl="1h", show_spinner="Contour/mask 이미지에서 CD·OPC·EPE 지표를 추출하는 중...")
def load_comparison_table() -> pd.DataFrame:
    # build_comparison_table이 build_cd_table의 상위집합(같은 CD 컬럼 + OPC/EPE/유사도)이므로,
    # 여기서 한 번만 데이터셋을 스캔하고 cd_table_from_comparison으로 기본 CD 테이블을 뽑아 쓴다.
    return build_comparison_table(DATA_ROOT)


@st.cache_data(ttl="1h")
def load_configs() -> list:
    return discover_configs(DATA_ROOT)


if not DATA_ROOT.exists():
    st.error(
        "데이터가 없습니다. 터미널에서 `python scripts/download_data.py`를 먼저 실행한 뒤 "
        "이 앱을 새로고침하세요."
    )
    st.stop()

comparison_table = load_comparison_table()
cd_table = cd_table_from_comparison(comparison_table)
configs = load_configs()
config_by_source = {c.source_type: c for c in configs}
source_types = sorted(cd_table["source_type"].unique())

with st.sidebar:
    st.markdown("### 필터")
    selected_sources = st.pills(
        "Source 타입 (OAI)",
        source_types,
        selection_mode="multi",
        default=source_types,
    )
    st.divider()
    st.caption("데이터: [Unitho 2.0 open subset](https://github.com/YMLIU-BOOP/Unitho_data)")
    st.caption(f"픽셀 크기: {PIXEL_SIZE_NM:.4f} nm/px (6000nm FOV / 512px)")

st.markdown("# :material/precision_manufacturing: Unitho CD 분석")
st.caption(
    "Unitho 2.0 리소그래피 contour 데이터에서 CD를 추출해, "
    "조명 source 타입(OAI)에 따른 CD/OPC/EPE 재현 충실도와 균일성을 비교합니다."
)

st.warning(
    "**읽기 전 주의**: 이 공개 서브셋은 focus/dose가 고정(focus=0nm, dose=1.0x)돼 있어 "
    "공정창(process window)은 측정할 수 없습니다. 또한 세 source 폴더의 같은 파일명이라도 "
    "실제 레이아웃 내용은 서로 다릅니다(MD5로 직접 확인) — 즉 동일 설계를 통제한 paired 비교가 "
    "아니라, source마다 별도로 뽑힌 통계적으로 비슷한 200개 레이아웃 표본을 비교하는 unpaired "
    "비교입니다. 자세한 내용은 아래 데이터 테이블 옆 설명과 `README.md`를 참고하세요.",
    icon=":material/warning:",
)

if not selected_sources:
    st.info("사이드바에서 최소 하나의 source 타입을 선택하세요.")
    st.stop()

comparison_filtered = comparison_table[comparison_table["source_type"].isin(selected_sources)]
filtered = cd_table_from_comparison(comparison_filtered)
summary = summarize_by_source(filtered)

tab_cd, tab_oai = st.tabs([
    ":material/straighten: CD 분석",
    ":material/compare: OAI/OPC/EPE 비교",
])

# =============================================================================
# 탭 1: 기존 CD 분석
# =============================================================================

with tab_cd:
    # -------------------------------------------------------------------
    # KPI 카드
    # -------------------------------------------------------------------

    with st.container(horizontal=True):
        for _, row in summary.iterrows():
            with st.container(border=True):
                st.markdown(f"**{row['source_type']}**")
                st.metric("|CD bias| 평균", f"{row['cd_bias_abs_mean_nm']:.1f} nm")
                st.metric("CD spread 평균", f"{row['cd_spread_mean_nm']:.1f} nm")
                st.caption(f"n = {int(row['n_layouts'])} layouts")

    # -------------------------------------------------------------------
    # 분포 비교 차트
    # -------------------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**CD bias 분포** (contour CD − layout CD)")
            bias_chart = (
                alt.Chart(filtered)
                .mark_boxplot(extent="min-max")
                .encode(
                    x=alt.X("source_type:N", title="Source 타입"),
                    y=alt.Y("cd_bias_nm:Q", title="CD bias (nm)"),
                    color=alt.Color("source_type:N", scale=SOURCE_COLOR_SCALE, legend=None),
                )
                .properties(height=320)
            )
            st.altair_chart(bias_chart)

    with col2:
        with st.container(border=True):
            st.markdown("**Within-shape CD spread 분포**")
            spread_chart = (
                alt.Chart(filtered)
                .mark_boxplot(extent="min-max")
                .encode(
                    x=alt.X("source_type:N", title="Source 타입"),
                    y=alt.Y("contour_cd_spread_nm:Q", title="CD spread (nm)"),
                    color=alt.Color("source_type:N", scale=SOURCE_COLOR_SCALE, legend=None),
                )
                .properties(height=320)
            )
            st.altair_chart(spread_chart)
            st.caption(
                "LWR(진짜 edge roughness)이 아니라 연결된 shape 내부의 설계 단차까지 포함된 값입니다."
            )

    with st.container(border=True):
        st.markdown("**CD linearity**: 설계(layout) 대비 실제 인쇄(contour) CD")
        lo = float(min(filtered["layout_cd_median_nm"].min(), filtered["contour_cd_median_nm"].min()))
        hi = float(max(filtered["layout_cd_median_nm"].max(), filtered["contour_cd_median_nm"].max()))
        ref_line = (
            alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]}))
            .mark_line(strokeDash=[4, 4], color="gray")
            .encode(x="x:Q", y="y:Q")
        )
        scatter = (
            alt.Chart(filtered)
            .mark_circle(opacity=0.35, size=30)
            .encode(
                x=alt.X("layout_cd_median_nm:Q", title="Layout(design) CD median (nm)"),
                y=alt.Y("contour_cd_median_nm:Q", title="Contour(printed) CD median (nm)"),
                color=alt.Color("source_type:N", scale=SOURCE_COLOR_SCALE, title="Source"),
                tooltip=[
                    "source_type",
                    "layout_id",
                    "layout_cd_median_nm",
                    "contour_cd_median_nm",
                    "cd_bias_nm",
                ],
            )
        )
        st.altair_chart((scatter + ref_line).properties(height=420))

    # -------------------------------------------------------------------
    # 측정 데이터 테이블
    # -------------------------------------------------------------------

    with st.container(border=True):
        st.markdown("**측정 데이터**")
        st.dataframe(
            filtered,
            column_config={
                "source_type": st.column_config.TextColumn("Source"),
                "config_name": None,
                "layout_id": st.column_config.TextColumn("Layout id"),
                "layout_cd_median_nm": st.column_config.NumberColumn("Layout CD (nm)", format="%.1f"),
                "contour_cd_median_nm": st.column_config.NumberColumn("Contour CD (nm)", format="%.1f"),
                "cd_bias_nm": st.column_config.NumberColumn("CD bias (nm)", format="%.1f"),
                "contour_cd_spread_nm": st.column_config.NumberColumn("CD spread (nm)", format="%.1f"),
                "contour_cd_p10_nm": None,
                "contour_cd_p90_nm": None,
                "n_points": None,
            },
            column_order=[
                "source_type",
                "layout_id",
                "layout_cd_median_nm",
                "contour_cd_median_nm",
                "cd_bias_nm",
                "contour_cd_spread_nm",
            ],
            hide_index=True,
        )

    # -------------------------------------------------------------------
    # 샘플 뷰어 (layout/mask/contour/source 이미지 드릴다운)
    # -------------------------------------------------------------------

    st.divider()
    st.markdown("### :material/image: 샘플 뷰어")
    st.caption(
        "같은 layout id라도 source 폴더마다 실제 레이아웃 내용이 다릅니다 — "
        "각 행은 그 source 폴더가 가진 해당 id의 실제 이미지입니다."
    )

    all_ids = sorted(cd_table["layout_id"].unique())
    selected_id = _layout_id_picker(all_ids, "selected_layout_id", "random_layout_cd")

    for config in configs:
        if config.source_type not in selected_sources:
            continue
        st.markdown(f"**{config.source_type}**")
        _render_stage_images(config, selected_id, STAGES)

# =============================================================================
# 탭 2: OAI/OPC/EPE 비교 (issue 04/05 산출물 인터랙티브 확장)
# =============================================================================

with tab_oai:
    st.warning(
        "**읽기 전 주의**: 이 탭의 `layout_id` 기준 비교는 CD 분석 탭과 동일하게 **unpaired**입니다 "
        "(`design_paired` 컬럼이 모든 행에서 `False`인 이유) — 세 OAI는 서로 다른 레이아웃 200개씩을 "
        "각각 샘플링한 결과입니다. `similar_group_id`/`similarity_distance`는 레이아웃 스칼라 특징"
        "(설계 CD, 전경 밀도, 연결요소 개수)이 가장 비슷한 레이아웃끼리 묶은 **근사(pseudo-paired)** "
        "매칭일 뿐, 실제 동일 레이아웃을 가리키지 않습니다. `similarity_distance`가 클수록 매칭 신뢰도가 "
        "낮다는 뜻이며 임계값으로 걸러내지 않았습니다.",
        icon=":material/warning:",
    )

    if comparison_filtered.empty:
        st.info("선택된 source 타입에 대한 비교 데이터가 없습니다.")
        st.stop()

    # -------------------------------------------------------------------
    # OAI별 요약
    # -------------------------------------------------------------------

    comparison_summary = summarize_comparison_by_source(comparison_filtered)

    with st.container(horizontal=True):
        for _, row in comparison_summary.iterrows():
            with st.container(border=True):
                st.markdown(f"**{row['source_type']}**")
                st.metric("|EPE mean| 평균", f"{row['epe_abs_mean_nm']:.1f} nm")
                st.metric("|EPE| 최대", f"{row['epe_max_abs_nm']:.1f} nm")
                st.caption(
                    f"mask bias 평균 {row['mask_bias_mean_nm']:.1f} nm · "
                    f"면적비 평균 {row['mask_layout_area_ratio_mean']:.3f}"
                )

    # -------------------------------------------------------------------
    # EPE/OPC 분포 차트
    # -------------------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**|EPE| 최대값 분포** (레이아웃 내 최악의 edge placement error)")
            epe_chart = (
                alt.Chart(comparison_filtered)
                .mark_boxplot(extent="min-max")
                .encode(
                    x=alt.X("source_type:N", title="Source 타입 (OAI)"),
                    y=alt.Y("epe_max_abs_nm:Q", title="|EPE| max (nm)"),
                    color=alt.Color("source_type:N", scale=SOURCE_COLOR_SCALE, legend=None),
                )
                .properties(height=320)
            )
            st.altair_chart(epe_chart)

    with col2:
        with st.container(border=True):
            st.markdown("**Mask bias vs. |EPE| 최대값**")
            opc_scatter = (
                alt.Chart(comparison_filtered)
                .mark_circle(opacity=0.4, size=30)
                .encode(
                    x=alt.X("mask_bias_nm:Q", title="Mask bias = mask CD − layout CD (nm)"),
                    y=alt.Y("epe_max_abs_nm:Q", title="|EPE| max (nm)"),
                    color=alt.Color("source_type:N", scale=SOURCE_COLOR_SCALE, title="OAI"),
                    tooltip=[
                        "source_type",
                        "layout_id",
                        "mask_bias_nm",
                        "corner_rounding_score",
                        "epe_max_abs_nm",
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(opc_scatter)
            st.caption("OPC(mask 보정) 형상이 EPE(인쇄 결과의 edge 오차)와 어떻게 관계되는지 보여줍니다.")

    # -------------------------------------------------------------------
    # 필터링 가능한 비교 테이블
    # -------------------------------------------------------------------

    with st.container(border=True):
        st.markdown("**비교 데이터**")
        group_options = ["(전체)"] + sorted(
            comparison_filtered["similar_group_id"].dropna().unique().tolist()
        )
        group_filter = st.selectbox("similar_group_id로 필터", group_options)
        table_view = comparison_filtered
        if group_filter != "(전체)":
            table_view = table_view[table_view["similar_group_id"] == group_filter]

        st.dataframe(
            table_view,
            column_config={
                "source_type": st.column_config.TextColumn("OAI"),
                "config_name": None,
                "layout_id": st.column_config.TextColumn("Layout id"),
                "mask_cd_median_nm": st.column_config.NumberColumn("Mask CD (nm)", format="%.1f"),
                "mask_bias_nm": st.column_config.NumberColumn("Mask bias (nm)", format="%.1f"),
                "mask_layout_area_ratio": st.column_config.NumberColumn("면적비", format="%.3f"),
                "corner_rounding_score": st.column_config.NumberColumn("코너 라운딩", format="%.3f"),
                "epe_mean_nm": st.column_config.NumberColumn("EPE mean (nm)", format="%.1f"),
                "epe_max_abs_nm": st.column_config.NumberColumn("|EPE| max (nm)", format="%.1f"),
                "epe_std_nm": st.column_config.NumberColumn("EPE std (nm)", format="%.1f"),
                "similarity_distance": st.column_config.NumberColumn("유사도 거리", format="%.3f"),
                "layout_cd_median_nm": None,
                "contour_cd_median_nm": None,
                "contour_cd_spread_nm": None,
                "contour_cd_p10_nm": None,
                "contour_cd_p90_nm": None,
                "cd_bias_nm": None,
                "n_points": None,
                "design_paired": None,
            },
            column_order=[
                "source_type",
                "layout_id",
                "similar_group_id",
                "similarity_distance",
                "mask_cd_median_nm",
                "mask_bias_nm",
                "mask_layout_area_ratio",
                "corner_rounding_score",
                "epe_mean_nm",
                "epe_max_abs_nm",
                "epe_std_nm",
            ],
            hide_index=True,
        )

    # -------------------------------------------------------------------
    # 대표 사례 갤러리 (issue 05 산출물)
    # -------------------------------------------------------------------

    st.divider()
    st.markdown("### :material/image: 대표 사례 갤러리")

    epe_gallery_path = OUTPUT_ROOT / "epe_extreme_gallery.png"
    group_gallery_path = OUTPUT_ROOT / "similar_group_gallery.png"
    if epe_gallery_path.exists() or group_gallery_path.exists():
        with st.expander("정적 갤러리 (scripts/run_analysis.py 산출물)"):
            if epe_gallery_path.exists():
                st.image(str(epe_gallery_path), caption="OAI별 |EPE| 최소/최대 사례")
            if group_gallery_path.exists():
                st.image(str(group_gallery_path), caption="유사 레이아웃 그룹별 OAI 비교 (근사 paired)")

    st.caption(
        "아래에서 layout id 또는 similar group을 선택하면, 해당 id의 layout/mask/contour 이미지를 "
        "OAI별로 나란히 볼 수 있습니다."
    )

    compare_mode = st.radio(
        "비교 기준",
        ["Layout id (unpaired)", "Similar group (pseudo-paired)"],
        horizontal=True,
    )

    if compare_mode == "Layout id (unpaired)":
        oai_all_ids = sorted(comparison_filtered["layout_id"].unique())
        selected_oai_id = _layout_id_picker(oai_all_ids, "selected_layout_id_oai", "random_layout_oai")

        for source_type in selected_sources:
            config = config_by_source.get(source_type)
            if config is None:
                continue
            st.markdown(f"**{source_type}**")
            _render_stage_images(config, selected_oai_id, OPC_STAGES)
    else:
        group_ids_by_distance = (
            comparison_filtered.dropna(subset=["similar_group_id"])
            .groupby("similar_group_id")["similarity_distance"]
            .mean()
            .sort_values()
            .index.tolist()
        )
        if not group_ids_by_distance:
            st.info("선택된 source 타입 조합에서는 유사 그룹 매칭이 없습니다.")
        else:
            selected_group = st.selectbox(
                "Similar group 선택 (유사도 거리 오름차순 = 매칭 신뢰도 높은 순)",
                group_ids_by_distance,
                key="selected_group_id_oai",
            )
            group_rows = comparison_filtered[comparison_filtered["similar_group_id"] == selected_group]
            st.caption(f"group {selected_group} · 평균 유사도 거리 {group_rows['similarity_distance'].iloc[0]:.3f}")

            for source_type in selected_sources:
                config = config_by_source.get(source_type)
                match = group_rows[group_rows["source_type"] == source_type]
                if config is None or match.empty:
                    st.markdown(f"**{source_type}** — 이 그룹에 매칭 없음")
                    continue
                layout_id = match.iloc[0]["layout_id"]
                st.markdown(f"**{source_type}** — layout id `{layout_id}`")
                _render_stage_images(config, layout_id, OPC_STAGES)
