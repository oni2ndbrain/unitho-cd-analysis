# unitho-cd-analysis

[Unitho 2.0](https://github.com/YMLIU-BOOP/Unitho_data) 리소그래피 데이터셋(Layout-Mask-Contour-Source
파이프라인 이미지)에서 CD(critical dimension)를 추출해, **조명 source 타입(Annular / Bulleye / Circular)에
따른 공정 재현 충실도와 균일성을 비교**하는 데이터 분석 PoC.

## 배경과 스코프 조정

Unitho 2.0은 원래 36개 공정 조합(source 3종 × threshold 3종 × focus 2종 × dose 2종)을 다루지만,
GitHub에 공개된 서브셋에는 **3개 조합만** 포함돼 있고 그마저도 `threshold=0.09231251, focus=0nm,
dose=1.0x`로 고정된 채 **source 타입만 다릅니다.** 즉 이 데이터만으로는 focus/dose에 따른
Bossung curve나 공정창(process window)은 그릴 수 없습니다.

대신 각 source 타입마다 200개씩의 (layout, contour) 쌍이 있으므로, "설계 대비 인쇄 결과가 source
타입에 따라 얼마나 정확하고 균일하게 재현되는가"를 비교하는 쪽으로 스코프를 잡았습니다.

**주의 (직접 검증해서 발견한 사실)**: 세 source 폴더의 파일명(`000000.png` ~ `..799.png`)은 체계는
같지만, 같은 파일명이라도 실제 레이아웃 내용은 **서로 다릅니다** (`layout/005600.png`의 MD5
해시가 세 폴더 모두 다름을 직접 확인). 즉 "동일 설계를 3가지 source로 인쇄해 비교"하는 완전히
통제된 실험이 아니라, **source 타입마다 별도로 뽑힌 200개 레이아웃 샘플 집합을 비교**하는 것입니다.
다행히 세 그룹의 설계 CD 분포는 통계적으로 비슷합니다 (`layout_cd_median_nm` 평균이 그룹당
약 670~720nm, 표준편차도 비슷한 수준 — `output/cd_measurements.csv`로 직접 확인 가능). 그래도
이는 **paired 비교가 아닌 unpaired 비교**이므로, source 그룹 간 차이에는 실제 source 효과뿐 아니라
그 그룹에 우연히 어떤 레이아웃이 샘플링됐는지의 영향도 일부 섞여 있을 수 있습니다.

## 방법

1. **CD 추출** (`cd_extraction.py`): 이진 마스크에 대해 skeleton(중심선)을 구하고, 각 skeleton
   지점에서 거리변환(distance transform)값의 2배를 로컬 선폭으로 취하는 표준적인 방법을 사용합니다.
   레이아웃 형상이 단순 직선이 아니라 계단형 Manhattan geometry라 특정 스캔라인 하나로는 잴 수
   없기 때문에 이 방식을 택했습니다.
2. **CD bias** (`aggregate.py`): 같은 파일명의 `layout/`(설계)과 `contour/`(인쇄 결과) 이미지 쌍을
   각각 측정해 `bias = contour CD median - layout CD median`을 구합니다. 이 bias는 항상 같은 이미지
   내 설계-대-인쇄 비교이므로 그 자체로는 유효하지만, 위 "주의"에서 설명했듯 세 source 그룹의
   200개 레이아웃 자체가 서로 다른 샘플이라 그룹 간 비교는 unpaired 비교입니다.
3. **Within-shape CD spread**: 연결된 shape(pad, trace 등)마다 자신의 median 선폭으로 중심화한 뒤
   표준편차를 구해, shape 간 설계 폭 차이를 상쇄한 균일성 지표입니다. 다만 하나의 connected shape
   안에서도 가는 트레이스가 넓은 pad로 이어지는 것처럼 의도된 설계 단차가 섞여 있을 수 있어,
   **진짜 nm 단위 LWR(Line Width Roughness)이 아니라는 점에 주의해야 합니다** (`report.md`에 상세 설명).

## 파이프라인 구조

```
data/raw/{source}_{threshold}_focus{f}_dose{d}/{layout,mask,contour,source}/*.png
        │
        ▼
cd_extraction.py   ── 이진 마스크 → skeleton → distance transform → 선폭(nm) 분포
        │
        ▼
aggregate.py        ── layout vs contour CD 비교 → per-image bias/roughness → source별 집계
        │
        ▼
viz.py / report.py  ── boxplot, CD linearity 산점도, 샘플 갤러리, markdown 리포트
```

## 스코프와 한계

- **공정창(process window) 분석 아님.** focus/dose가 고정된 서브셋이라 이 프로젝트는 "동일 공정점에서
  source 타입 비교"까지만 다룹니다.
- **경계에 걸친 feature는 CD 오차 가능.** 512×512 크롭 경계에 닿은 패턴은 거리변환 padding으로
  일부 완화하지만, 크롭 밖 실제 형상을 복원하지는 못합니다.
- **레이아웃-투-레이아웃 대응은 파일명(layout id) 기준.** 세 source 폴더 모두 `000000.png` ~
  `..799.png` 형식으로 동일 id 체계를 쓰는 것을 확인하고 그대로 매칭합니다.

## 데이터 출처 및 라이선스

원본 데이터셋: [YMLIU-BOOP/Unitho_data](https://github.com/YMLIU-BOOP/Unitho_data) (Unitho 2.0 open subset,
55nm node). 이 저장소는 원본 데이터를 재배포하지 않으며, `scripts/download_data.py`가 실행 시점에
원본 저장소를 clone합니다. 라이선스/이용 조건은 원본 저장소를 따릅니다.

## 설치 및 실행

Python 3.10+ 필요.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

python scripts/download_data.py   # data/raw 에 원본 데이터셋 clone (약 12MB)
python scripts/run_analysis.py    # CD 추출 + 집계 + 그래프/리포트를 output/ 에 생성
```

`output/`에 생성되는 파일:

- `cd_measurements.csv` — 이미지별 CD 측정치 전체
- `cd_summary_by_source.csv` — source 타입별 요약 통계
- `cd_bias_boxplot.png`, `cd_spread_boxplot.png`, `cd_linearity.png` — 시각화
- `sample_gallery.png` — 샘플 패턴 하나를 source 타입별 layout/mask/contour/source로 비교
- `report.md` — 결론을 정리한 markdown 리포트

## 대시보드 (인터랙티브)

정적 산출물 대신 브라우저에서 필터링·드릴다운하며 보고 싶다면:

```bash
streamlit run streamlit_app.py
```

- 사이드바에서 source 타입 필터링
- CD bias / CD spread boxplot, CD linearity 산점도 (Altair, source별 색상 통일)
- 측정 데이터 테이블
- **샘플 뷰어**: layout id를 선택(또는 랜덤 버튼)하면 그 id의 layout/mask/contour/source 이미지를
  source 타입별로 나란히 비교. 같은 id라도 source 폴더마다 실제 레이아웃 내용이 다르다는 점(위
  "주의" 참고)을 여기서 직접 확인할 수 있습니다.

## 테스트

```bash
pytest
```
