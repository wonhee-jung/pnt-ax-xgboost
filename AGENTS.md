# AGENTS.md

이 디렉터리는 XGBoost 논문 내용을 학습용으로 정리한 Markdown 문서를 포함한다.  
정리 문서들은 현재 `xgboost_docs/` 하위 폴더에 있다.
현재 실험 데이터는 `sample/v17/train/`, `sample/v17/validation/`의 `v17_part_*.csv` 분할 파일을 사용한다.

## 현재 작업 범위

현재 단계에서는 XGBoost 모델 구조 설명은 [XGBoost_architecture.md](xgboost_docs/XGBoost_architecture.md)만 사용한다.

샘플 데이터의 타겟, 입력변수, 마스킹 정책, 파이프라인 해석이 필요할 때는 `sample/v16_training_data_design_md/` 하위의 챕터별 Markdown 파일을 기준 문서로 필요한 범위에서 참조한다.  
v17 파일 분할, train/validation 구성, part 파일 목록은 `sample/v17/` 하위 manifest와 관련 스크립트를 확인한다.

## 컬럼 정의서
데이터셋 컬럼은 [icu_dataset_column_define.md](/codex_md/icu_dataset_column_define.md) 을 참고한다.
즉, 데이터 입력 컬럼/타겟 컬럼 선정시 해당 문서를 반드시 참고한다. 

### 데이터 로더
학습을 위해 데이터 전처리 및 로드시 [dataloader](./icu_data_loader.py)를 참고한다.

## 파이썬 스크립트 설명

| 파일 | 설명 |
|---|---|
| [train_xgboost_tgt_fut_rg_clinical_case1.py](train_xgboost_tgt_fut_rg_clinical_case1.py) | Legacy v16 첫 실험. `tgt_fut_rg_clinical` 기본 XGBClassifier 학습. |
| [train_xgboost_tgt_fut_rg_clinical_case2.py](train_xgboost_tgt_fut_rg_clinical_case2.py) | Legacy v16 Case2. 24h summary feature와 XGBRegressor 순서형 회귀, threshold tuning. |
| [train_xgboost_tgt_fut_rg_clinical_case3.py](train_xgboost_tgt_fut_rg_clinical_case3.py) | Legacy v16 Case3. Case2 기반 수치형 skew/kurt moment 추가. |
| [train_xgboost_tgt_fut_rg_clinical_case8.py](train_xgboost_tgt_fut_rg_clinical_case8.py) | v17 Case8. `tgt_fut_rg_clinical` ordinal XGBRegressor를 v17 train/validation split에 적용. |
| [train_xgboost_tgt_unexp_death_case4.py](train_xgboost_tgt_unexp_death_case4.py) | Legacy v16 Case4. `tgt_unexp_death` 24h 사망 라벨 XGBClassifier. |
| [prepare_xgboost_case5_numpy_dataset.py](prepare_xgboost_case5_numpy_dataset.py) | v17 Case5용 NumPy dataset 생성 스크립트. numeric rolling moment feature 생성. |
| [train_xgboost_tgt_unexp_death_case5.py](train_xgboost_tgt_unexp_death_case5.py) | v17 Case5. `tgt_unexp_death` 기본 numeric rolling-moment XGBClassifier. |
| [train_xgboost_tgt_unexp_death_case6.py](train_xgboost_tgt_unexp_death_case6.py) | v17 Case6. Case5에 범주형 missing/unknown code feature를 추가한 ablation. |
| [train_xgboost_tgt_unexp_death_case7.py](train_xgboost_tgt_unexp_death_case7.py) | v17 Case7. Case5에서 `cur_sofa_*`, `news2_score`, `qsofa` 현재 중증도 proxy 제거. |
| [train_xgboost_tgt_unexp_death_case9.py](train_xgboost_tgt_unexp_death_case9.py) | v17 Case9. `ref_tte_death` 기반 6h lead + 24h horizon 라벨, `death in (t+6h, t+30h]`. |
| [train_xgboost_tgt_unexp_death_case10.py](train_xgboost_tgt_unexp_death_case10.py) | v17 Case10. Standalone 최신 실험. `X(t) -> tgt_unexp_death(t+6h)`, effective window `death in (t+6h, t+30h]`. |
| [generate_xgboost_tgt_unexp_death_case9_case10_shap.py](generate_xgboost_tgt_unexp_death_case9_case10_shap.py) | Case9/Case10 학습 모델의 XGBoost built-in SHAP contribution artifact 생성. |

## 스크립트 실행 규칙

학습/평가/SHAP 생성 스크립트를 실행할 때 반복적으로 사용하는 설정은 긴 CLI 옵션으로 매번 붙이지 않는다.

기본 원칙:

- 실행 명령은 가능한 한 `python script.py` 또는 `python script.py --case case9` 수준으로 짧게 유지한다.
- 반복 실행에 필요한 경로, threshold, sample size, trial 수, 파일 패턴, output 경로 등은 스크립트 상단 전역 상수 또는 `parse_args()`의 default 값으로 관리한다.
- 새 실험 케이스를 만들 때는 해당 케이스의 기본값이 코드 안에 명시되어 있어야 한다.
- 사용자가 특정 실행값을 계속 쓰겠다고 한 경우, 다음 답변부터 긴 옵션을 명령어에 덧붙이지 말고 코드의 기본값/전역변수를 수정한다.
- 보고서나 실행 안내에서도 긴 옵션 나열을 기본 실행법처럼 제시하지 않는다. 필요한 경우 먼저 "기본값은 코드에 고정되어 있음"을 전제로 하고, override 예시는 별도로 짧게 제시한다.


## 새 실험 코드 작성 원칙

새로운 실험 케이스를 작성할 때는 실험 정의와 실제 학습 라벨이 어긋나지 않도록 standalone 단일 Python 파일을 우선 작성한다.

기본 원칙:

- 새 실험의 라벨 생성, 데이터셋 구성, 메타데이터 저장, artifact 재사용 검증은 하나의 standalone Python 파일 안에 둔다.
- 기존 case 실험 스크립트의 라벨 생성, 데이터셋 구성, 메타데이터 저장, artifact 재사용 로직을 import하거나 재사용하지 않는다.
- 단, `pandas`, `numpy`, `sklearn`, `xgboost` 같은 외부 라이브러리와 범용 metric 계산은 사용할 수 있다.
- 실험 정의 상수는 코드 상단에 명시한다.
  예: `TARGET_COL`, `SOURCE_TARGET_COL`, `LABEL_MODE`, `TARGET_DEFINITION_VERSION`, `EFFECTIVE_WINDOW`, `OUTPUT_DIR`
- `OUTPUT_DIR` 이름에는 case, target, label 정의, target version이 직관적으로 드러나야 한다.
- 코드 섹션은 아래 순서로 구분한다.

```text
1. 실험 정의 상수 및 유효성 가드
2. 데이터셋 구성 및 row/positive 검산
3. 유틸리티 함수 및 메타데이터 기록
4. 실제 학습 코드
5. 평가 및 artifact 저장
```

주석 원칙:

- 라벨 생성, 데이터셋 생성, artifact reuse guard, sanity check, metadata 저장 함수에는 함수 바로 위에 한 줄 설명 주석을 둔다.
- 자명한 helper 함수에는 형식적인 주석을 강제하지 않는다.

Artifact 재사용 가드:

- `--reuse-numpy` 등 기존 artifact를 재사용할 때는 metadata의 라벨 정의가 코드 상단 상수와 일치하는지 검증한다.
- 최소 검증 항목은 `TARGET_COL`, `LABEL_MODE`, `TARGET_DEFINITION_VERSION`, `EFFECTIVE_WINDOW`이다.
- 하나라도 불일치하면 즉시 실행을 중단한다.
- 기존 artifact를 조용히 덮어쓰거나 다른 정의의 artifact를 재사용하지 않는다.

Row/positive 검산:

- 데이터셋 생성 직후 train/validation의 전체 row 수와 positive 수를 출력한다.
- 가능하면 `EXPECTED_*` 상수 또는 독립 label audit 함수 결과와 비교한다.
- 기대값 또는 audit 결과와 다르면 학습을 시작하지 않는다.
- full run 전에 smoke run으로 label mode, row 수, positive 수, output 경로를 먼저 확인한다.

대용량 XGBoost 실행:

- VRAM 6GB 환경을 기준으로 OOM 가능성을 고려한다.
- `tree_method="hist"`를 기본으로 두고, GPU OOM 가능성이 있으면 CPU fallback을 허용한다.
- 대용량 데이터는 NumPy memmap 또는 part 단위 생성으로 처리한다.
- GPU 사용 시 `max_depth`, `max_bin`, `n_estimators`, `subsample`, `colsample_bytree`를 보수적으로 제한한다.

## 현재 모델 설계/학습 조건
현재 기본 모델은 `XGBClassifier(binary:logistic)`이다.
성능 지표는 하나의 입력별로 평가한다.

### 입력 윈도우
입력 윈도우 범위는 [t-23, t]
tgt_unexp_death는 t+6 시점의 값을 예측한다.


### Optuna 설정
현재 Optuna 탐색은 낮은 모델 복잡도와 강한 정규화 방향을 기본으로 제한한다.

```text
max_depth: 2~4
min_child_weight: 10~80
gamma: 0.5~8.0
subsample: 0.65~0.9
colsample_bytree: 0.5~0.85
reg_lambda: 3~50
reg_alpha: 0~5
learning_rate: 0.02~0.1
n_estimators: 1000
early_stopping_rounds: 30~50
```

## 평가
클래스 불균형 보정은 이진 사망 예측에서는 `scale_pos_weight = negative / positive`를 기본으로 둔다. threshold는 validation probability를 고정한 뒤 각각 Recall과 precision 기준으로 tuning한다.

주요 평가 지표:

```text
row-level:
  AUROC
  AUPRC
  Precision
  Recall
  F1
  F2

stay-level:
  max probability 기준 보조 집계
  리포트나 실험 결과 분석시 사용하지 않음.
```

주의 사항:

- `tgt_unexp_death`는 입력 `X`에서 제외하고 정답 또는 source target으로만 사용한다.
- `tgt_unexp_death(t+6h)`를 y로 사용하되, 현재 row의 `tgt_unexp_death`는 입력 feature로 쓰지 않는다.
- `stay_id`는 train/validation group split 기준으로만 사용하고 모델 입력에는 넣지 않는다.
- `window_start`, `window_end`는 stay 내 시간 정렬과 rolling window 검증용으로만 사용하고 모델 입력에서는 제외한다.
- strict masking 컬럼은 원본 컬럼 단계에서 제외하며, 해당 컬럼의 lag-expanded feature도 만들지 않는다.
- death 예측 실험에서는 현재 중증도 proxy인 `cur_sofa_*`, `news2_score`, `qsofa`를 제외한다.

## 샘플 데이터 및 설계 문서

현재 학습/평가 샘플 데이터는 v17 분할 CSV를 사용한다.

```text
Train:      sample/v17/train/v17_part_*.csv
Validation: sample/v17/validation/v17_part_*.csv
전체 part:  sample/v17/v17_parts/v17_part_*.csv
```

v17 split 구성과 part 목록은 `sample/v17/` 하위 manifest와 split 생성 스크립트를 확인한다.

```text
sample/v17/case5_file_split_manifest.csv
sample/v17/case5_file_split_metadata.json
sample/v17/create_case5_file_split_dirs.py
```

타겟 정의, 입력변수, 마스킹 정책, 파이프라인 해석은 현재 보유한 v16 설계 문서를 기준 문서로 참조한다. 설계서는 원본 docx에서 챕터별 Markdown으로 분리되어 있다.

| 파일 | 용도 | 참조 시점 |
|---|---|---|
| [README.md](sample/v16_training_data_design_md/README.md) | 챕터 색인 | 어떤 파일을 볼지 고를 때 |
| [00_문서_개요_및_목차.md](sample/v16_training_data_design_md/00_문서_개요_및_목차.md) | 문서 개요, CSV 규모, 목차 | 전체 구조 확인이 필요할 때 |
| [01_프로젝트_개요.md](sample/v16_training_data_design_md/01_프로젝트_개요.md) | 데이터 목적과 규모 | 학습 목표를 요약할 때 |
| [03_목표변수_타겟_설계.md](sample/v16_training_data_design_md/03_목표변수_타겟_설계.md) | 타겟 변수 체계, 예측 윈도우, 양성률 | 어떤 목표변수를 학습할지 정할 때 |
| [04_중증도_판별_시스템.md](sample/v16_training_data_design_md/04_중증도_판별_시스템.md) | 위험등급 0~3 정의 | 중증도 타겟을 해석할 때 |
| [05_입력변수_설계.md](sample/v16_training_data_design_md/05_입력변수_설계.md) | 입력변수 그룹과 파생변수 | 피처 그룹을 이해하거나 전처리 계획을 세울 때 |
| [06_피처_마스킹_정책.md](sample/v16_training_data_design_md/06_피처_마스킹_정책.md) | 타겟별 입력 제외 정책 | 누수 방지, 마스킹, 피처 제외를 정할 때 |
| [07_급성악화_패혈증_EWS.md](sample/v16_training_data_design_md/07_급성악화_패혈증_EWS.md) | AD2, sepsis, EWS 정의 | 이벤트 타겟을 별도로 다룰 때 |
| [08_학습데이터_파이프라인.md](sample/v16_training_data_design_md/08_학습데이터_파이프라인.md) | 데이터 생성 파이프라인 | CSV 생성 흐름을 확인할 때 |
| [09_주요_데이터_설계_결정_및_근거.md](sample/v16_training_data_design_md/09_주요_데이터_설계_결정_및_근거.md) | 주요 설계 결정 근거 | 결측 처리, 위험점수 설계 이유를 확인할 때 |
| [11_향후_개선_계획.md](sample/v16_training_data_design_md/11_향후_개선_계획.md) | v17 예정 제외 변수와 개선점 | 현재 v16 한계나 향후 보완점을 언급할 때 |
| [13_주요_변경_사항.md](sample/v16_training_data_design_md/13_주요_변경_사항.md) | v13~v16 변경 요약 | 버전 변경 배경을 확인할 때 |

다음 파일은 기본 학습 계획 수립에서는 우선 참조하지 않는다.

| 파일 | 사용 기준 |
|---|---|
| [02_버전_이력.md](sample/v16_training_data_design_md/02_버전_이력.md) | 버전 변천을 별도로 설명할 때만 |
| [10_codebook_비교분석_요약.md](sample/v16_training_data_design_md/10_codebook_비교분석_요약.md) | Codebook 비교가 필요할 때만 |
| [12_참고문헌.md](sample/v16_training_data_design_md/12_참고문헌.md) | 근거 문헌을 확인할 때만 |
| [_source_full.md](sample/v16_training_data_design_md/_source_full.md) | 챕터 파일에 내용이 누락되었는지 확인할 때만 |

## 사용하지 않을 문서

다음 문서들은 advanced 내용으로 분류한다.  
현재 샘플 데이터 학습 계획 단계에서는 사용하지 않는다.

| 파일 | 분류 | 현재 사용 여부 |
|---|---|---|
| [xgboost_algorithm.md](xgboost_docs/xgboost_algorithm.md) | split finding 알고리즘 상세 | 사용하지 않음 |
| [xgboost_model_layer.md](xgboost_docs/xgboost_model_layer.md) | 모델 계층 세부 구조 | 사용하지 않음 |
| [xgboost_training_pipeline.md](xgboost_docs/xgboost_training_pipeline.md) | 학습 파이프라인 상세 | 사용하지 않음 |
| [xgboost_data_layout.md](xgboost_docs/xgboost_data_layout.md) | Column Block 및 데이터 레이아웃 | 사용하지 않음 |
| [xgboost_parallel_cache.md](xgboost_docs/xgboost_parallel_cache.md) | 병렬 처리와 캐시 최적화 | 사용하지 않음 |
| [xgboost_external_distributed.md](xgboost_docs/xgboost_external_distributed.md) | 외부 메모리와 분산 구조 | 사용하지 않음 |
| [XGBoost_paper.md](xgboost_docs/XGBoost_paper.md) | 원문 논문 정리 전체 | 필요 시 확인용으로만 사용 |

## 문서 사용 규칙

1. XGBoost가 어떻게 학습하고 예측하는지 설명할 때는 [XGBoost_architecture.md](xgboost_docs/XGBoost_architecture.md)의 기본 구조 중심으로 설명한다.
2. v17 실험 CSV의 컬럼, 타겟, 마스킹, 전처리 기준을 해석할 때는 `sample/v16_training_data_design_md/`의 챕터별 파일을 기준 문서로 필요한 만큼만 참조한다.
3. 샘플 학습 계획을 세울 때는 먼저 타겟과 effective window를 정하고, 그 타겟에 맞는 입력 제외/마스킹 정책을 확인한다.
4. 목표변수를 입력 피처로 사용하지 않는다.
5. `cur_rg_*`, `ref_*`, 타겟 계열(`tgt_*`) 등 서비스/참조/정답 성격의 컬럼은 학습 입력 후보에서 제외하는 방향으로 검토한다.
6. advanced XGBoost 문서는 사용자가 명시적으로 요청할 때만 참조한다.
7. 알고리즘 3개, Column Block, cache-aware access, out-of-core, distributed training은 현재 범위 밖이다.
8. 샘플 학습 코드를 작성할 때는 시스템 최적화나 분산 구조를 설명하지 않는다.
9. 설명은 “XGBoost가 여러 트리를 순차적으로 더해 예측을 개선한다”는 기본 구조 중심으로 유지한다.

## 샘플 학습 계획 수립 절차

샘플 데이터를 이용해 XGBoost 학습 계획을 세울 때는 다음 순서로 진행한다.

```text
1. CSV 구조 확인
   -> 행 수, 컬럼 수, 타겟 후보, 결측/범주형 컬럼 확인

2. 학습 목표 선택
   현재 기본 타겟 변수는 **tgt_unexp_death**
   기본 최신 실험은 Case10: X(t) -> tgt_unexp_death(t+6h)
   effective window는 death in (t+6h, t+30h]

3. 관련 설계 문서만 확인
   -> 타겟 정의: 03_목표변수_타겟_설계.md
   -> 이벤트/사망 타겟 해석: 03_목표변수_타겟_설계.md
   -> 피처 후보: 05_입력변수_설계.md
   -> 누수 방지: 06_피처_마스킹_정책.md

4. 입력 피처 구성
   -> ID/시간/타겟/참조/현재 위험상태 컬럼 제외
   -> tgt_unexp_death는 입력에서 제외
   -> Case7 이후 cur_sofa_*, news2_score, qsofa 제외
   -> 범주형 변수 인코딩과 결측 처리 계획 수립

5. 학습/검증 계획
   -> stay_id 또는 환자 단위 분리 검토
   -> XGBClassifier(binary:logistic) 사용
   -> class imbalance에 대해 scale_pos_weight 적용
   -> row-level AUROC/AUPRC/Precision/Recall/F1/F2/Balanced Accuracy 확인
   -> stay-level max probability 집계는 보조 성능으로만 해석
   -> validation probability 고정 후 threshold fine-tuning 수행
   -> metadata의 label_mode, target_definition_version, effective window 검산
   -> XGBoost 기본 파라미터, shrinkage, column subsampling, regularization 중심으로 설명
```

문서 참조는 위 절차에서 필요한 챕터만 열어 확인한다. 전체 설계 문서를 매번 다시 읽거나, 학습 계획과 직접 관련 없는 챕터를 기본 답변에 포함하지 않는다.

## 현재 목표에 맞는 설명 수준

현재 필요한 설명은 다음 수준이면 충분하다.

```text
샘플 데이터
  -> 목표변수 선택
  -> 입력변수와 제외변수 정리
  -> XGBoost 모델 생성
  -> 여러 회귀 트리를 순차적으로 학습
  -> 손실과 정규화 패널티를 고려해 과적합 제어
  -> 각 트리의 리프 점수를 합산해 예측
```

다음 내용은 현재 설명에서 제외한다.

- exact greedy split finding 절차
- approximate split finding 절차
- sparsity-aware split finding 절차
- weighted quantile sketch
- column block
- cache-aware prefetching
- block compression
- block sharding
- out-of-core computation
- distributed allreduce
- ICU 데이터 생성 파이프라인의 내부 SQL/스크립트 상세
- 문헌 근거의 장문 설명

## 향후 확장 기준

기본 샘플 데이터 학습이 끝난 뒤, 필요하면 advanced 문서를 다음 순서로 확장 참조한다.

1. [xgboost_training_pipeline.md](xgboost_docs/xgboost_training_pipeline.md)
2. [xgboost_algorithm.md](xgboost_docs/xgboost_algorithm.md)
3. [xgboost_data_layout.md](xgboost_docs/xgboost_data_layout.md)
4. [xgboost_parallel_cache.md](xgboost_docs/xgboost_parallel_cache.md)
5. [xgboost_external_distributed.md](xgboost_docs/xgboost_external_distributed.md)

단, 사용자가 advanced 내용을 요청하지 않은 경우에는 위 문서들을 기본 답변이나 구현 범위에 포함하지 않는다.

## 결과 리포트 작성 기준

XGBoost 실험 결과는 [outputs](/outputs/) 폴더 내 결과물들을 바탕으로 작성한다.
작성 예시는 아래 md 파일에 따른다.
[작성 예시](../)

결과 리포트는 실제 artifact와 metrics 기반으로만 작성한다. 실행 전 예시 문서는 반드시 "템플릿" 또는 "예상 리포트"라고 표시한다.

문체:

- 문장은 짧게 쓴다.
- 장황한 서술보다 수치와 변화 중심으로 작성한다.
- 예: `Accuracy 4.3% 증가`
- 불필요한 배경 설명, 긴 문헌 설명, 고급 XGBoost 내부 구조 설명은 포함하지 않는다.

기본 구조:

```text
1. 실험 정의 및 검산값
2. 실험 목적
3. 데이터셋 정의
4. Validation Dataset 기준 성능 분석
5. 결론
```

첫 섹션 필수 항목:

```text
Input 정의
Target 정의
Effective Window
LABEL_MODE
TARGET_DEFINITION_VERSION
Train rows / positives
Validation rows / positives
artifact 경로
```

리포트 작성 전 검증:

- `run_metadata.json`의 `label_mode`가 실험 계획과 일치하는지 확인한다.
- `run_metadata.json`의 `target_definition_version`이 현재 코드와 일치하는지 확인한다.
- `validation_predictions.csv`의 row 수와 positive 수가 metadata와 일치하는지 확인한다.
- 검산값이 맞지 않으면 성능 해석을 작성하지 말고 불일치 원인부터 기록한다.

## 출력 및 상호작용 기준

실험 코드 또는 결과 리포트 생성이 완료되면, 최종 답변의 마지막에 사용자 검토 경고를 별도 단락으로 포함한다.

경고 문구에는 아래 항목을 포함한다.

- 코드 상단 실험 정의 상수 확인
  예: `TARGET_COL`, `SOURCE_TARGET_COL`, `LABEL_MODE`, `TARGET_DEFINITION_VERSION`, `EFFECTIVE_WINDOW`, `OUTPUT_DIR`
- 라벨 생성 함수가 의도한 target window를 구현하는지 확인
- artifact reuse guard가 다른 라벨 정의의 기존 산출물을 차단하는지 확인
- row/positive sanity check가 기대값 또는 독립 audit 결과와 일치하는지 확인
- 리포트의 실험 정의가 `run_metadata.json`, `validation_predictions.csv`와 일치하는지 확인

최종 답변 경고 문구 예시:

```text
[주의] 코드/리포트가 구성되었습니다. 데이터 누수 및 라벨 불일치를 방지하기 위해, 실행 전 코드 상단 상수, 라벨 생성 함수, artifact reuse guard, row/positive 검산 로직을 직접 열어 최종 확인하시기 바랍니다.
```
