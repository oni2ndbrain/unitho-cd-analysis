"""집계 결과를 사람이 읽을 수 있는 markdown 리포트로 정리."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cd_extraction import PIXEL_SIZE_NM


def render_report(
    cd_table: pd.DataFrame,
    summary: pd.DataFrame,
    comparison_summary: pd.DataFrame,
) -> str:
    best_bias = summary.iloc[0]
    best_spread = summary.sort_values("cd_spread_mean_nm").iloc[0]
    # summarize_comparison_by_source가 이미 epe_abs_mean_nm 오름차순으로 정렬해 반환한다.
    best_epe = comparison_summary.iloc[0]

    lines = [
        "# Unitho CD 분석 리포트",
        "",
        f"- 분석 대상: {cd_table['config_name'].nunique()}개 공정 config, "
        f"{cd_table['layout_id'].nunique()}개 레이아웃 패턴, 총 {len(cd_table)}개 contour 이미지",
        f"- 픽셀 크기: {PIXEL_SIZE_NM:.4f} nm/px (6000nm FOV / 512px)",
        "",
        "## Source 타입별 요약",
        "",
        summary.round(3).to_markdown(index=False),
        "",
        "## 결론 (요약 지표 기준)",
        "",
        f"- **CD bias 절대값이 가장 작은 source**: {best_bias['source_type']} "
        f"(평균 bias {best_bias['cd_bias_mean_nm']:.2f} nm, "
        f"|bias| 평균 {best_bias['cd_bias_abs_mean_nm']:.2f} nm)",
        f"- **within-shape CD spread가 가장 작은 source**: {best_spread['source_type']} "
        f"(평균 {best_spread['cd_spread_mean_nm']:.2f} nm)",
        "",
        "## 해석상 주의",
        "",
        "- 이 데이터셋의 공개 서브셋은 focus/dose가 고정(focus=0nm, dose=1.0x)되어 있어 "
        "공정창(process window) 자체는 측정할 수 없다. 여기서 비교하는 것은 "
        "'동일 공정점에서 source 타입에 따른 CD 재현 충실도/균일성'이다.",
        "- **세 source 그룹은 동일한 레이아웃 집합이 아니다.** 파일명 체계(000000~..799)는 "
        "같지만 MD5 해시로 직접 확인한 결과 같은 파일명이라도 실제 레이아웃 내용은 source "
        "폴더마다 다르다. 즉 이는 paired 비교가 아니라, 각 source마다 별도로 뽑힌 200개 "
        "레이아웃 샘플 집합을 비교하는 unpaired 비교다. 세 그룹의 설계 CD 분포(평균/표준편차)는 "
        "서로 비슷해 비교가 완전히 무의미하지는 않지만, 그룹 간 차이에는 순수한 source 효과 "
        "외에 표본 차이가 일부 섞여 있을 수 있다.",
        "- CD bias는 같은 파일명의 (contour CD - layout CD) 쌍에서 나온 값이라 그 자체는 항상 "
        "유효한 '설계 대비 인쇄 결과' 비교지만, 패턴마다 설계 CD가 다르므로 절대 CD 크기가 "
        "아니라 재현 정확도(선폭 왜곡)로 해석해야 한다.",
        "- **within-shape CD spread는 LWR(Line Width Roughness)이 아니다.** 각 연결된 "
        "shape(pad, trace 등)을 자신의 median 선폭으로 중심화한 뒤 합친 표준편차라 shape 간 "
        "설계 폭 차이는 상쇄되지만, 실측해보면 수백 nm 단위로 크게 나온다 — 이는 하나의 "
        "connected shape 안에서도 가는 트레이스가 넓은 pad로 이어지는 것처럼 '의도된 설계 "
        "단차'가 여전히 섞여 있기 때문이다. 진짜 공정 유발 edge roughness(보통 수 nm 단위)를 "
        "분리하려면 skeleton을 경로 순서대로 추적해 국소적으로 비교하는 방법이 필요한데, 이 "
        "PoC 스코프에서는 구현하지 않았다. 따라서 이 지표는 '연결된 shape 내부 CD 균일성'으로 "
        "읽어야 하며, source 타입 비교의 보조 지표로만 참고할 것.",
        "- **`oai_opc_epe_comparison.csv`의 `layout_id` 기준 비교도 위와 동일하게 unpaired다** "
        "(`design_paired` 컬럼이 모든 행에서 항상 `False`인 이유). `similar_group_id`/"
        "`similarity_distance`는 레이아웃 스칼라 특징(설계 CD median, 전경 밀도, 연결요소 "
        "개수)이 가장 비슷한 레이아웃끼리 묶은 근사(pseudo-paired) 매칭일 뿐, 실제 동일 "
        "레이아웃을 가리키지 않는다. `similarity_distance`가 크면 매칭 신뢰도가 낮다는 "
        "뜻이며 임계값으로 걸러내지 않았으므로, 이를 필터링할지는 분석자가 판단해야 한다.",
        "",
        "## OAI별 OPC·EPE 비교 (oai_opc_epe_comparison.csv 기준)",
        "",
        "> 아래 OAI 그룹 비교는 앞서 설명한 것과 동일하게 **unpaired**다 — 세 그룹은 "
        "서로 다른 레이아웃 200개씩을 각각 샘플링한 결과이며, `similar_group_id` 기반 "
        "근사 매칭으로도 실제 동일 레이아웃 비교가 되지는 않는다.",
        "",
        comparison_summary.round(3).to_markdown(index=False),
        "",
        f"- **EPE가 가장 작은 OAI**: {best_epe['source_type']} "
        f"(|EPE mean| 평균 {best_epe['epe_abs_mean_nm']:.2f} nm, |EPE| 최대 "
        f"{best_epe['epe_max_abs_nm']:.2f} nm). 이때 OPC 형상 특징은 mask bias 평균 "
        f"{best_epe['mask_bias_mean_nm']:.2f} nm, mask/layout 면적비 평균 "
        f"{best_epe['mask_layout_area_ratio_mean']:.3f}, 코너 라운딩 점수 평균 "
        f"{best_epe['corner_rounding_score_mean']:.3f}이다.",
    ]
    return "\n".join(lines)


def save_report(
    cd_table: pd.DataFrame,
    summary: pd.DataFrame,
    comparison_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    Path(out_path).write_text(
        render_report(cd_table, summary, comparison_summary), encoding="utf-8"
    )
