"""전체 분석 파이프라인 실행.

data/raw에서 contour/layout 이미지를 읽어 CD를 추출하고, source 타입별
요약 통계, 그래프, 리포트를 output/ 에 저장한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from unitho_cd_analysis import (
    build_cd_table,
    build_comparison_table,
    discover_configs,
    save_report,
    summarize_by_source,
    summarize_comparison_by_source,
)
from unitho_cd_analysis.viz import (
    plot_cd_bias_boxplot,
    plot_cd_linearity,
    plot_cd_spread_boxplot,
    plot_epe_extreme_gallery,
    plot_sample_gallery,
    plot_similar_group_gallery,
)

DATA_ROOT = ROOT / "data" / "raw"
OUTPUT_ROOT = ROOT / "output"


def main() -> None:
    if not DATA_ROOT.exists():
        raise SystemExit(
            f"'{DATA_ROOT}'가 없습니다. 먼저 `python scripts/download_data.py`를 실행하세요."
        )

    OUTPUT_ROOT.mkdir(exist_ok=True)

    print("[1/7] CD 추출 중 (이미지마다 skeleton 기반 측정)...")
    cd_table = build_cd_table(DATA_ROOT)
    cd_table.to_csv(OUTPUT_ROOT / "cd_measurements.csv", index=False)
    print(f"      -> {len(cd_table)}개 이미지 처리 완료")

    print("[2/7] Source 타입별 집계 중...")
    summary = summarize_by_source(cd_table)
    summary.to_csv(OUTPUT_ROOT / "cd_summary_by_source.csv", index=False)
    print(summary.to_string(index=False))

    print("[3/7] 그래프 생성 중...")
    plot_cd_bias_boxplot(cd_table, OUTPUT_ROOT / "cd_bias_boxplot.png")
    plot_cd_spread_boxplot(cd_table, OUTPUT_ROOT / "cd_spread_boxplot.png")
    plot_cd_linearity(cd_table, OUTPUT_ROOT / "cd_linearity.png")

    configs = discover_configs(DATA_ROOT)
    sample_id = cd_table["layout_id"].iloc[0]
    plot_sample_gallery(configs, sample_id, OUTPUT_ROOT / "sample_gallery.png")

    print("[4/7] OAI별 OPC·EPE 비교분석 테이블 생성 중 (mask 형상 + edge-normal EPE + 유사도 매칭)...")
    comparison_table = build_comparison_table(DATA_ROOT)
    comparison_table.to_csv(OUTPUT_ROOT / "oai_opc_epe_comparison.csv", index=False)
    print(f"      -> {len(comparison_table)}개 레이아웃x source 행 처리 완료")

    print("[5/7] OAI별 비교 지표 집계 중...")
    comparison_summary = summarize_comparison_by_source(comparison_table)
    print(comparison_summary.to_string(index=False))

    print("[6/7] 대표 사례 갤러리 생성 중 (EPE 최소/최대, 유사 레이아웃 그룹)...")
    plot_epe_extreme_gallery(configs, comparison_table, OUTPUT_ROOT / "epe_extreme_gallery.png")
    plot_similar_group_gallery(configs, comparison_table, OUTPUT_ROOT / "similar_group_gallery.png")

    print("[7/7] 리포트 작성 중...")
    save_report(cd_table, summary, comparison_summary, OUTPUT_ROOT / "report.md")

    print(f"\n완료. 결과는 {OUTPUT_ROOT} 에 저장되었습니다.")


if __name__ == "__main__":
    main()
