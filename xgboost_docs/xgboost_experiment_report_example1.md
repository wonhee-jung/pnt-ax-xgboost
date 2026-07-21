# 모델 - XGBoost

# 설정

## 사용 패키지

`xgboost` → `XGBClassifier` 클래스

```python
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    n_estimators = 500
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        reg_alpha=0.0,
        eval_metric="mlogloss",
        tree_method="hist",
        enable_categorical=True,
        random_state=SEED,
        n_jobs=-1,
        callbacks=[
            TqdmTrainingCallback(
                total_rounds=n_estimators,
                desc="Train XGBoost boosting rounds",
            )
        ],
    )
    model.fit(X_train, y_train, verbose=False)
    model.set_params(callbacks=None)
    return model
```

## 데이터셋

기준 : stay_id 기준으로 하나의 샘플로 고려

전체 데이터셋에서 stay_id 기준으로 하면 총 139개 샘플 존재

비율 : Train : Validation = 75 : 25

따라서 Train Dataset은 104개, Validation Dataset은 35개로 분할

row를 하나의 입력 특징으로 고려시

Train Dataset 크기

| 클래스 | 개수 | Train Dataset 크기 대비 비율 |
| --- | --- | --- |
| 클래스 0 | 3,285 | 37.30% |
| 클래스 1 | 2,195 | 24.94% |
| 클래스 2 | 1,509 | 17.13% |
| 클래스 3 | 1,817 | 20.63% |
| 총합 | 8,808 | 100.00% |

Validation Dataset 크기

| 클래스 | 개수 | Validation Dataset 크기 대비 비율 |
| --- | --- | --- |
| 클래스 0 | 1,353 | 38.88% |
| 클래스 1 | 705 | 20.26% |
| 클래스 2 | 477 | 13.71% |
| 클래스 3 | 945 | 27.16% |
| 총합 | 3,480 | 100.00% |

분할 방식

입력 변수

- 1시간 단위 데이터를 최대 24시간 이내까지 입력시킴
이때 각 변수는 하나의 리스트 형태로 flatten된 채로 입력

Ex. SpO2 입력시

- 원래 데이터 - window_start / end는 1시간 단위이고, 해당 시간 범위의 데이터가 기록됨

| stay_id | window_start | window | **SpO2** |
| --- | --- | --- | --- |
| 30057454 | 2171-11-14 10:06:41 | 2171-11-14 11:06:41 | **92** |
| 30057454 | 2171-11-14 11:06:41 | 2171-11-14 12:06:41 | **91** |
| 30057454 | 2171-11-14 12:06:41 | 2171-11-14 13:06:41 | **95** |
| 30057454 | 2171-11-14 13:06:41 | 2171-11-14 14:06:41 | **94** |
| 30057454 | … | … | … |
1. icu 입원 이후 [0, 23] 시간의 SpO2 데이터들을 1차원 리스트화

SpO2_list = [92, 91, 95, 94, …] 

마스킹 변수를 제외한 입력 변수들도 icu 입원 이후 0 ~ 23시간 데이터를 각각 1차원 리스트로 변형

변형된 데이터들을 모두 입력하여 icu 입원 이후 29시간 시점에서 `tgt_fut_rg_clinical` 예측

입력 시점은 [1, 24], [2, 25], … 1시간 단위로 window를 적용해 24시간 이내 데이터만 1차원 리스트화 후에 입력시킴

## 아키텍쳐

!image.png

1. 데이터 수집

v16 기준 샘플 데이터는 총 139개이다.

stay_id 기준으로 Train과 Validation dataset을 8:2 비율로 분할하였다.

데이터셋에서 각 요소는 1시간 단위로 측정된다.

1. Rolling window 및 입력 변수 구성

데이터셋의 window_start / end 기준으로 24시간 Rolling masking을 적용한다.

각 요소를 24시간 범위로 제한한 다음, 1차원 리스트로 변형한다. 이후 모든 1차원 리스트를 concat하여 24F 차원의 벡터를 구성한다.

1. XGBoost 학습

앞서 구성한 24F 차원 벡터를 입력해 최대 시점 6시간 이후의 tgt_fut_rg_clinical 값을 예측하도록 모델을 학습시킨다.

- 입력 제외 변수

```python
stay_id
hadm_id
subject_id
window_start
window_end
tgt_*
ref_*

-> 100개 마스킹 컬럼
```

타겟 변수 : tgt_fut_tg_clinical - 0/1/2/3 다중 클래스 

- window_end 기준 6시간 뒤 값 예측

## 하이퍼 파라미터

| 파라미터 | 값 | 역할 |
| --- | --- | --- |
| objective | `multi:softprob` | 4개 클래스 확률을 출력하는 multi-class 분류 목적함수 |
| num_class | `4` | 클래스 수: 0, 1, 2, 3 |
| n_estimators | `500` | boosting round 수. 500 round까지 트리를 순차적으로 추가 |
| learning_rate | `0.05` | 각 트리의 기여도를 줄이는 shrinkage 계수 |
| max_depth | `3` | 각 트리의 최대 깊이 |
| min_child_weight | `5` | leaf 분할을 보수적으로 만들기 위한 최소 child weight |
| subsample | `0.8` | 각 트리 학습 시 row sampling 비율 |
| colsample_bytree | `0.8` | 각 트리 학습 시 feature sampling 비율 |
| reg_lambda | `2.0` | L2 regularization |
| reg_alpha | `0.0` | L1 regularization 미사용 |
| eval_metric | `mlogloss` | XGBoost 내부 평가 지표 |
| tree_method | `hist` | histogram 기반 트리 학습 방식 |
| enable_categorical | `True` | pandas category dtype을 XGBoost native categorical로 처리 |
| random_state | `42` | 모델 재현성 고정 |
| n_jobs | `-1` | 가능한 CPU thread를 모두 사용 |

## 평가 지표

- marco F1
    
    각 클래스별로 F1 Score 계산 후 산술평균으로 구함
    
    1. 전체 클래스 집합을 C 라고 하면, $\forall\ c \in C$ , $Precision_c \ 와 \ Recall_c \ 를 \ 구한다.$ 
    2. 각 클래스 별로 F1 스코어를 구한다.
    3. F1 score의 산술 평균 사용
    
    $\text{Macro F1} = \frac{1}{|C|} \sum_{c \in C} \text{F1}_c$
    
- accuracy
- confusion matrix
- Recall
- Precision

## 추가 실험(선택적)

XGBoost에 기여도 산출 방식이 간단한지 조사 후 적용

SHAP 적용

- 중요도가 높은/낮은 특징을 n개씩 추출 후 ablation study 진행

# 결과

## 전체 성능 지표

| 지표 | 의미 | 값 |
| --- | --- | --- |
| Accuracy | 전체 validation 샘플 중 정확히 맞춘 비율 | 0.4833 |
| Macro F1 | 클래스별 F1 score를 단순 평균한 값 | 0.3629 |
| Macro Precision | 클래스별 precision을 단순 평균한 값 | 0.4111 |
| Macro Recall | 클래스별 recall을 단순 평균한 값 | 0.3780 |
| Mean Absolute Grade Error | 실제 등급과 예측 등급 차이의 절댓값 평균 | 0.8086 |

## Confusion matrix

!confusion_matrix.png

## 클래스별 지표

class 0

- 모든 지표가 타 클래스에 비해 높게 나왔다. 다만 Precision은 약 58%로, 모델이 클래스 0로 예측한 2043개 중 실제 클래스 0인 데이터는 1,190개였다. 즉, 약 900개 가량은 다른 클래스이나 클래스 0으로 낮추어 예측하였다.
- 모델이 class 0을 과하게 선택한다.

class 1

- 클래스 1 중 약 62.6% 비율이 클래스 0으로 예측된다.

class 2

- 클래스 2 중 약 51% 정도가 클래스 0으로 예측된다.
- 모든 지표가 가장 낮다. (Recall 6% /  F1 score 8% /  Precision 10%)

class 3

- Precision이 약 67%로 높지만, Recall은 약 26%로 낮다.

전체적으로 해당 클래스보다 낮추어 예측하는 경향이 있다.

또한, 데이터가 가장 많은 클래스 0에 대해 지표가 가장 높았으며, 가장 적은 클래스 2에 대한 지표가 가장 낮았다. 

| 데이터 | class 0 | class 1 | class 2 | class 3 | 전체 |
| --- | --- | --- | --- | --- | --- |
| 전체 CSV | 4638 (37.74%) | 2902 (23.62%) | 1986 (16.16%) | 2762 (22.48%) | 12288 |
| train | 3285 (37.30%) | 2197 (24.94%) | 1509 (17.13%) | 1817 (20.63%) | 8808 |
| validation | 1353 (38.88%) | 705 (20.26%) | 477 (13.71%) | 945 (27.16%) | 3480 |

| **클래스** | **실제 클래스 수** | **예측 클래스 수** | **Precision** | **Recall / Class Accuracy** | **F1** |
| --- | --- | --- | --- | --- | --- |
| 0 | 1353 | 2043 | 0.5825 | 0.8795 | 0.7008 |
| 1 | 705 | 756 | 0.2844 | 0.3050 | 0.2943 |
| 2 | 477 | 319 | 0.1034 | 0.0692 | 0.0829 |
| 3 | 945 | 362 | 0.6740 | 0.2582 | 0.3734 |

## 클래스별 AUC-ROC / PR

!image.png

- OvR : One Vs. Rest, 다중 클래스 분류 문제를 이진 분류 문제로 바꿔서 평가
    
    Ex. 클래스 0에 대한 AUC-ROC 측정시, 클래스 0을 Positive, 클래스 1, 2, 3을 Negative로 고려하여 측정
    

## 분석

Train dataset에 대한 성능은 모두 90%를 넘어 매우 높지만, Validation에서는 성능이 매우 낮다.

!learning_curve.png

| 지표 | validation 최고 round | validation 최고값 | 최종 validation | 최종 train |
| --- | --- | --- | --- | --- |
| Accuracy | 498 | 0.4836 | 0.4833 | 0.9450 |
| Macro F1 | 500 | 0.3629 | 0.3629 | 0.9392 |
| Macro Precision | 6 | 0.5227 | 0.4111 | 0.9444 |
| Macro Recall | 500 | 0.3780 | 0.3780 | 0.9347 |

모델이 Train dataset에서 데이터 패턴을 강하게 학습해 과적합이 일어났음을 의미한다. 

Train Dataset과 Validation Dataset 기준으로 4가지 지표를 비교하였을때 40~50% 가량 차이가 심하다. 이는 모델이 학습 데이터에 특화된 패턴만 포착하여 Validation data에 일반화될 수 없음을 의미한다.

학습이 진행될수록 Train 관련 지표는 계속 향상하지만, Validation 관련 지표는 점진적으로 개선된다. 

모델 과적합 근거에 대해 원인을 분석해본 결과

1. stay_id 기준 샘플 수에 비해 입력 특징 리스트가 너무 많다.

가령 Train Dataset에서 stay_id 기준 샘플 수는 104개이지만, row 기준으로는 8,808개이다. 샘플 수에 비해 입력 특징 차원이 훨씬 크므로 Train Dataset의 세세한 패턴까지 학습하기 쉽다.

1. window 범위 내 입력 특징들이 강하게 중복된다.

24시간 Rolling masking 적용시 인접한 입력 특징들은 과반수의 특징을 공유한다.

Ex. SpO2 입력시 icu 입원 [0,23] 범위 값과 [1, 24] 범위 값은 23개 이상 겹친다. 

이는 데이터 패턴을 익히기는 쉽지만, Validation Dataset이 Train Dataset과 패턴이 다를 경우 모델 성능이 매우 저하될 수 있다.

참고로 marco precision은 round 6에서 최고점을 찍는데, 이때 모델의 성능이 최고점인 것을 의미하진 않는다.

- round 6 기준 지표

| 클래스 | 예측 수 | Precision |
| --- | --- | --- |
| 클래스 0 | 3,227 | 0.4146 |
| 클래스 1 | 24 | 0.8333 |
| 클래스 2 | 0 | 0.0000 |
| 클래스 3 | 229 | 0.8428 |
- round 500 기준 지표

| 클래스 | 예측 수 | Precision |
| --- | --- | --- |
| 클래스 0 | 2,043 | 0.5825 |
| 클래스 1 | 756 | 0.2844 |
| 클래스 2 | 319 | 0.1034 |
| 클래스 3 | 362 | 0.6740 |

클래스 1과 3에 대한 precision이 높아 macro precision이 높아졌다. round 6과 500을 비교하였을때 round 500 때 예측 분포가 조금 더 고르다. (하지만 예측 빈도수가 클래스 0이 여전히 실제 샘플보다 많다)

이는 모델이 round를 거듭할 수록 여러 클래스를 예측하도록 학습되었음을 알 수 있다. 

또한 정답 갯수가 round 6보다 늘었지만, 오답 개수는 더 많이 늘어 marco precision은 하락하였다. 

전체적인 지표 분석 결과

1. 모델은 전반적으로 과소예측하고 있다.

Validation Dataset 샘플 수는 총 3,480개이다. 정답은 1,682개, 오답은 1,792개이다.

| 구분 | 정답 개수 | 전체 샘플에서 해당 케이스 | 오답 개수 중 비율 |
| --- | --- | --- | --- |
| 정확하게 클래스 예측 | 1,682 | 48.3 % |  |
| 실제 클래스보다 낮춰 예측 | 1,532 | 44.1 % | 85.3% |
| 실제 클래스보다 높게 예측 | 264 | 7.6 % | 14.7 % |

오답 예측 중 85.3 % 이 실제 등급보다 낮춰 예측한 경우였다. 클래스 간 구분이 모호하고 위험도를 낮춰 보는 경향이 있다.

1. 클래스 0을 예측한 경우가 과하게 많다.

Validation Dataset에서 클래스 0인 샘플은 총 1,353개로 총 샘플 대비 38.9 %를 차지한다.

모델은 모든 샘플 중 2,043개를 클래스 0으로 예측하여 총 샘플의 58.7%를 클래스 0으로 고려했다. 실제 비율보다 약 19.8%p 높다.

반대로 클래스 3은 총 샘플 중 27.2%(945개)인데 모델은 10.4(362개)로 예측하였다. 실제 비율보다 약 16.8%가 낮다.

따라서 모델이 높은 위험도를 갖는 상황을 충분히 예측하지 못하고 낮은 위험도로 과하게 예측하고 있다.

1. 클래스 2는 대게 예측하지 못했다.

표는 클래스 2 샘플 중 과소예측 / 과대예측한 경우를 보여준다.

| 분류 | 값 |
| --- | --- |
| 클래스 2 샘플 | 477 |
| 클래스 2로 예측한 샘플 | 33 |
| 클래스 0으로 과소예측한 샘플 | 247 |
| 클래스 1로 과소예측한 샘플 | 145 |
| 클래스 3으로 과대예측한 샘플 | 52 |

클래스 2 기준 정답률은 6.9%이며 82.2% 비율로 과소예측을 하였다. 

클래스 2 샘플에 대해 학습이 거의 되지 않은 상태로 고려된다.

1. 클래스간 경계를 혼동하기 보다 위험도 판단을 실패하고 있다.

Mean Absolute Grade Error 는 Validation Dataset 대상으로 계산한다.

$$
MAE = \frac{\sum_{x\in Validation} |y_{pred}-y_{real}|}{|Validation\ dataset|}
$$

전체 사례에서 오차 클래스 값은 0.8이지만, 오답 유형에서 예측값 1차이 이상 / 2차이 이상을 따져 보았을 때 클래스 간 경계 혼동보다 위험도 판단에 실패한 사례가 많다.

| 오답 유형 | 개수 | 오답 개수 중 비율 |
| --- | --- | --- |
| 클래스 1 차이 이상 | 995 | 55.3% |
| 클래스 2 차이 이상 | 803 | 44.7% |

오답의 44.7%는 비슷한 클래스와 혼동했다기 보다 위험도 판단을 실패했음을 보여준다.

1. 클래스간 약한 편중이 성능에도 영향을 미쳤다.

전체 Dataset에서 클래스 0인 샘플이 가장 많다. 

Precision / Recall 성능이 가장 안좋았던 클래스 2는 클래스 0과 비율 차이가 많이 난다. Train dataset에서는 2배 이상, Validation Dataset에서는 3배 가까이 차이난다. 또한 Train Dataset에서 클래스 0의 비율은 클래스 1, 3와 비교했을때 2배 가까이 차이가 난다. 

데이터셋이 약하게 클래스 0에 편중되어 있다. 심한 클래스 불균형은 아니다.

Train Dataset 크기

| 클래스 | 개수 | Train Dataset 크기 대비 비율 |
| --- | --- | --- |
| 클래스 0 | 3,285 | 37.30% |
| 클래스 1 | 2,195 | 24.94% |
| 클래스 2 | 1,509 | 17.13% |
| 클래스 3 | 1,817 | 20.63% |
| 총합 | 8,808 | 100.00% |

Validation Dataset 크기

| 클래스 | 개수 | Validation Dataset 크기 대비 비율 |
| --- | --- | --- |
| 클래스 0 | 1,353 | 38.88% |
| 클래스 1 | 705 | 20.26% |
| 클래스 2 | 477 | 13.71% |
| 클래스 3 | 945 | 27.16% |
| 총합 | 3,480 | 100.00% |

# 결론

- 클래스 0을 제외하고 클래스 1, 3에서 모든 지표가 낮았다. 대부분 클래스별 accuracy / Precision / Recall이 20~30%에 머물렀다.
    
    클래스 3은 Precision이 높지만, Recall이 낮았다. 
    클래스 2는 대부분의 지표가 10% 이하로 가장 낮았다. 
    
- Train dataset에서 성능은 모두 90% 이상이었다. Validation dataset에서 성능이 30~50%에 머무른 것을 보면, validation dataset에서 일반화된 성능을 보여주지 못한다.
- 예측시 실제 클래스보다 낮추어 보는 경향이 있다. 해당 클래스보다 높게 보는 경우는 적었다. 클래스간 구분이 모호함을 의미한다.
- 모델이 타겟 변수를 과대예측하는 경우는 적었으나, 과소예측하는 경우는 굉장히 많았다. Validation Dataset 3,380개 대상으로 실시한 결과 오답 갯수는 53.0%(1,792개)였다. 이중 과소예측된 샘플은 약 44.1 %(1,532개)였다.

# 추후 실험 방향

- 하이퍼 파라미터 Optuna 설정 후 다시 학습시킨다.
- 추가로 XGBoost에서 제공하는 shap 기능을 사용한다. 
모델이 예측한 샘플 중 confidence가 높은 샘플 5개 가량 뽑아 어떤 입력 특징이 관련성을 높게 갖는지 관찰한다.