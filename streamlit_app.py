"""Unitho CD 분석 대시보드.

data/raw의 (layout, contour) 이미지에서 CD를 추출해 source 타입별 재현
충실도/균일성을 비교하고, layout id별 실제 이미지를 인터랙티브하게 볼 수 있다.
scripts/run_analysis.py의 정적 산출물(output/)과 같은 데이터를 다루지만,
필터링과 이미지 드릴다운을 인터랙티브하게 제공한다.
"""

import random
import sys
from pathlib import Path

import altair as alt
import pandas as pd

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from unitho_cd_analysis import PIXEL_SIZE_NM, build_cd_table, discover_configs, summarize_by_source

DATA_ROOT = ROOT / "data" / "raw"
STAGES = ["layout", "mask", "contour", "source"]
SOURCE_COLOR_SCALE = alt.Scale(
    domain=["Annular", "Bulleye", "Circular"],
    range=["#4C72B0", "#DD8452", "#55A868"],
)

st.set_page_config(
    page_title="Unitho CD 분석",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)


@st.cache_data(ttl="1h", show_spinner="Contour 이미지에서 CD를 추출하는 중...")
def load_cd_table() -> pd.DataFrame:
    return build_cd_table(DATA_ROOT)


if not DATA_ROOT.exists():
    st.error(
        "데이터가 없습니다. 터미널에서 `python scripts/download_data.py`를 먼저 실행한 뒤 "
        "이 앱을 새로고침하세요."
    )
    st.stop()

cd_table = load_cd_table()
configs = discover_configs(DATA_ROOT)
source_types = sorted(cd_table["source_type"].unique())

with st.sidebar:
    st.markdown("### 필터")
    selected_sources = st.pills(
        "Source 타입",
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
    "조명 source 타입에 따른 CD 재현 충실도와 균일성을 비교합니다."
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

filtered = cd_table[cd_table["source_type"].isin(selected_sources)]
summary = summarize_by_source(filtered)

# =============================================================================
# KPI 카드
# =============================================================================

with st.container(horizontal=True):
    for _, row in summary.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['source_type']}**")
            st.metric("|CD bias| 평균", f"{row['cd_bias_abs_mean_nm']:.1f} nm")
            st.metric("CD spread 평균", f"{row['cd_spread_mean_nm']:.1f} nm")
            st.caption(f"n = {int(row['n_layouts'])} layouts")

# =============================================================================
# 분포 비교 차트
# =============================================================================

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

# =============================================================================
# 측정 데이터 테이블
# =============================================================================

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

# =============================================================================
# 샘플 뷰어 (layout/mask/contour/source 이미지 드릴다운)
# =============================================================================

st.divider()
st.markdown("### :material/image: 샘플 뷰어")
st.caption(
    "같은 layout id라도 source 폴더마다 실제 레이아웃 내용이 다릅니다 — "
    "각 행은 그 source 폴더가 가진 해당 id의 실제 이미지입니다."
)

all_ids = sorted(cd_table["layout_id"].unique())
if "selected_layout_id" not in st.session_state:
    st.session_state["selected_layout_id"] = all_ids[0]


def _pick_random_id() -> None:
    # on_click 콜백은 위젯이 다시 만들어지기 전에 실행되므로 여기서
    # session_state를 바꾸는 것은 안전하다 (버튼 콜백 밖에서 같은 run 안에
    # selectbox 생성 이후 바꾸면 StreamlitAPIException이 난다).
    st.session_state["selected_layout_id"] = random.choice(all_ids)


with st.container(horizontal=True, vertical_alignment="bottom"):
    st.selectbox("Layout id 선택", all_ids, key="selected_layout_id", width=200)
    st.button(":material/casino: 랜덤 샘플", type="tertiary", on_click=_pick_random_id)

selected_id = st.session_state["selected_layout_id"]

for config in configs:
    if config.source_type not in selected_sources:
        continue
    st.markdown(f"**{config.source_type}**")
    cols = st.columns(4)
    for col, stage in zip(cols, STAGES):
        img_path = config.dir_path / stage / f"{selected_id}.png"
        with col:
            if img_path.exists():
                st.image(str(img_path), caption=stage)
            else:
                st.caption(f"{stage} 없음")
