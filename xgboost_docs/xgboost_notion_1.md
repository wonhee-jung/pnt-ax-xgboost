# 모델 - XGBoost

XGBoost

[arxiv.org](https://arxiv.org/pdf/1603.02754)


기본적인 Tree Ensemble에 기반함.

- 다중 트리 함수의 조합으로 이루어짐
- 트리 끝단을 리프 노드라고 하며, 정수형 혹은 실수형 값을 가짐.
- 여러 트리에서 조건문을 통해 샘플을 통과시킨 후 최종 조건에 해당하는 리프 노드들의 값을 합산하여 출력값 도출

Ex. 그림 1에서 샘플 A는 “남자”이고 “매일 컴퓨터를 사용” 하며 “나이는 15세 이상”

Tree1은 “성별과 나이”, Tree2는 “매일 컴퓨터 사용 유무”로 구성. 

샘플 A는 Tree1와 Tree2를 각각 거쳐 리프 노드 값 2, 0.9를 구함.

이후 모든 리프 노드 값을 합산하면 샘플 A에 대한 출력값 2.9를 얻음

기본적인 Tree Ensemble 수식

- Tree Ensemble

$$
 \hat{y}_i = \sum_{k=1}^K f_k(x_i), \quad f_k \in \mathcal{F}
$$

매 학습 단계마다 오차를 줄여주는 트리 함수 $f_k(.)$ 를 greedy하게 찾아냄.

1차 그레디언트를 사용해 최적의 트리 함수를 구함.

일반적은 DNN과 달리 트리 구조이기 때문에 가중치 대상으로 Gradient 같은 최적화를 사용 못함.

따라서 손실함수에서 트리 함수를 대상으로 GD 사용

데이터 포인트에서 실제값과 예측값의 차이를 줄이는 방향의 벡터를 구하고, 해당 방향으로 움직이는 트리 함수를 구하도록 설정

- 목적 함수(손실 함수)
    - 실제 값과 출력 값의 손실 함수 이고, $\Omega(.)$ 는 과적합을 피하는 정규화 항

$$
\mathcal{L} = \sum_{i=1}^n l(y_i, \hat{y}_i) 
$$

위와 같은 전통적 Tree Ensemble은 loss를 줄이는 방향으로만 학습되어 과적합 위험이 있음.

또한, 기존에는 MSE 방식을 사용했기에 이진 분류가 아닌 과제 수행시 적합하지 않았음.

XGBoost는 과적합 방지를 위해 정규화항을 추가함.

또한, 다양한 과제 수행을 위해 1차, 2차 그레디언트를 사용하여 임의의 손실 함수에 적합하게 맞춤

- 이때 생성하고자 하는 트리 함수 시점에서 이전의 손실 값은 상수 취급함.
- 따라서 현재 생성하고자 하는 트리 함수에 대한 손실 값만 구함.

$$
\mathcal{L}^{(t)} = \sum_{i=1}^n l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t)
$$

$$
= \mathcal{L}^{(t)} \approx \sum_{i=1}^n \left[ l\left(y_i, \hat{y}_i^{(t-1)}\right) + g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t)
$$

$$
\Omega(f) = \gamma T + \frac{1}{2} \lambda \| w \|^2
$$

새로운 트리 구하는 방법

- 단일 리프 노드에서 시작해 트리를 추가하는 greedy 알고리즘 추가
- 노드 집합 I를 왼쪽/오른쪽 각각 분할 후 I_L, I_R로 정의
    
    따라서 $I = I_L \cup I_R$ 
    

위 조건에서 손실 함수는


- $I_I$ 는 전체 노드, $\gamma$ 는 새 리프 노드 추가시 패널티
    - $\gamma = 0$, 새 리프를 추가할 때 패널티가 사라짐. 전통적인 그레디언트 트리 부스팅 알고리즘에 해당
    - $\gamma >0$, 값이 커질수록 패널티 비용이 커짐. 분할 기준이 점차 엄격해지므로, 가지치기를 많이 하여 단순화된 트리 형태를 띄게 됨
    - L_split > 0 , 새 리프 노드를 만들 때 드는 패널티보다 노드 분할이 더 효과적이라는 뜻. 따라서 해당 분할 방법을 분할 후보군으로 선정
    - L_split < 0,  리프 분할 방법이 효과적이지 못함을 의미. 따라서 해당 노드를 쪼개지 않고 리프 노드인채로 남겨둠. - Pruning 방법론

리프 노드의 최적의 가중치 값 구하는 방법

$$
\mathcal{L}^{(t)} \approx \sum_{i=1}^n \left[ l\left(y_i, \hat{y}_i^{(t-1)}\right) + g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t)
$$

1. 위 식에서 현재 시점보다 이전 loss는 상수 취급하므로 제거하면,

1. 이때 트리 함수를 가중치로 고려하면, $f_t(x_t) = w_j$ 로 치환할 수 있다.
- 트리 함수는 각 리프 노드에 가중치를 부여하는 기능을 함

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t)
$$

1. 위에서 개별 샘플 i에 대한 수식은 아래처럼 구해짐.

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t) \tag{3}
$$

1. 이후 같은 리프 노드 j에 속하는 데이터끼리 집합 구성 I_j

$$
= \sum_{i=1}^n \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \gamma T + \frac{1}{2} \lambda \sum_{j=1}^T w_j^2
$$

$$
\begin{aligned} \tilde{\mathcal{L}}^{(t)} = &\underbrace{\left[ \left( \sum{i \in I_1} g_i \right) w_1 + \frac{1}{2} \left( \sum{i \in I_1} h_i + \lambda \right) w_1^2 \right]}_{\text{1번째 리프 노드에 속한 데이터들의 손실 합}} \ + &\underbrace{\left[ \left( \sum{i \in I2} g_i \right) w_2 + \frac{1}{2} \left( \sum{i \in I2} h_i + \lambda \right) w_2^2 \right]}_{\text{2번째 리프 노드에 속한 데이터들의 손실 합}} \ + &\dots \ + &\underbrace{\left[ \left( \sum{i \in I_j} g_i \right) w_j + \frac{1}{2} \left( \sum{i \in I_j} h_i + \lambda \right) w_j^2 \right]}_{\text{j번째 리프 노드에 속한 데이터들의 손실 합}} \ + &\dots \ + &\underbrace{\left[ \left( \sum{i \in IT} g_i \right) w_T + \frac{1}{2} \left( \sum{i \in IT} h_i + \lambda \right) w_T^2 \right]}_{\text{T번째 리프 노드에 속한 데이터들의 손실 합}} \ + &\gamma T \end{aligned}
$$

1. 리프 노드 j가 갖는 최적의 가중치를 구함.
- 최적의 가중치는 j번째 리프 노드에 속한 데이터들의 손실 값을 w_j에 대해 미분후 0이 되는 지점을 의미

$$
wj^* = - \frac{\sum_{i \in Ij} g_i}{\sum_{i \in I_j} h_i + \lambda} \tag{5}
$$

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

분할 방식

기준 : stay_id 기준으로 하나의 샘플로 고려

비율 : Train : Validation = 75 : 25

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

변형된 데이터들을 모두 입력하여 icu 입원 이후 24시간 시점에서 `tgt_fut_rg_clinical` 예측

입력 시점은 [1, 24], [2, 25], … 1시간 단위로 window를 적용해 24시간 이내 데이터만 1차원 리스트화 후에 입력시킴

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


## 클래스별 지표

| **클래스** | **실제 클래스 수** | **예측 클래스 수** | **Precision** | **Recall / Class Accuracy** | **F1** |
| --- | --- | --- | --- | --- | --- |
| 0 | 1353 | 2043 | 0.5825 | 0.8795 | 0.7008 |
| 1 | 705 | 756 | 0.2844 | 0.3050 | 0.2943 |
| 2 | 477 | 319 | 0.1034 | 0.0692 | 0.0829 |
| 3 | 945 | 362 | 0.6740 | 0.2582 | 0.3734 |

class 0

- 모든 지표가 타 클래스에 비해 높게 나왔다. 다만 Precision은 약 58%로, 모델이 클래스 0로 예측한 2043개 중 실제 클래스 0인 데이터는 1,190개였다. 즉, 약 900개 가량은 다른 클래스이나 클래스 0으로 낮추어 예측하였다.
- 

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

Train dataset에 대한 성능은 모두 90%를 넘어 매우 높지만, Validation에서는 성능이 매우 낮다.


| 지표 | validation 최고 round | validation 최고값 | 최종 validation | 최종 train |
| --- | --- | --- | --- | --- |
| Accuracy | 498 | 0.4836 | 0.4833 | 0.9450 |
| Macro F1 | 500 | 0.3629 | 0.3629 | 0.9392 |
| Macro Precision | 6 | 0.5227 | 0.4111 | 0.9444 |
| Macro Recall | 500 | 0.3780 | 0.3780 | 0.9347 |

이는 모델이 Train dataset에서 데이터 패턴을 강하게 학습해 과적합이 일어났음을 의미한다. 따라서 validation dataset으로 일반화하는 것에는 약하다. 

# 결론

- 클래스 0을 제외하고 클래스 1, 3에서 모든 지표가 낮았다. 대부분 클래스별 accuracy / Precision / Recall이 20~30%에 머물렀다.
    
    클래스 3은 Precision이 높지만, Recall이 낮았다. 
    클래스 2는 대부분의 지표가 10% 이하로 가장 낮았다. 
    
- 예측시 실제 클래스보다 낮추어 보는 경향이 있다. 해당 클래스보다 높게 보는 경우는 적었다. 클래스간 구분이 모호함을 의미한다.
- Train dataset에서 성능은 모두 90% 이상이었다. Validation dataset에서 성능이 30~50%에 머무른 것을 보면, validation dataset에서 일반화된 성능을 보여주지 못한다.