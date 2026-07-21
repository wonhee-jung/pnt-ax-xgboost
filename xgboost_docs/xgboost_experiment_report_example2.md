# 이전 실험

[[스케일업팁스] XGBoost 학습](https://app.notion.com/p/XGBoost-366065c5caee802a8fdfc24b899e5965?pvs=21)

이전 실험의 기본 환경에 기반

XGBClassifier 모델에 Optuna 설정만 추가하여 실험

# 설정

## 1. Optuna 추가

XGBoost에서 (하이퍼) 파라미터를 자동 조절하는 패키지.

사용자는 파라미터의 적절한 범위만 지정하면 Optuna가 매 round마다 동적으로 최적 파라미터를 지정

### Optuna 개념

## 1. XGBoost의 트리 제어 / 정규화

XGBoost에는 기존의 트리 모델과 달리 과적합을 억제하고, VRAM이 제한된 환경에서 OOM을 방지하는 알고리즘이 있다.

```python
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
```

핵심적인 파라미터 옵션이 있는데 2가지로 분류된다.

1. 트리 제어
- `max_depth(default=6)`
    - 트리 최대 깊이 제한
    - 깊이가 1씩 증가할 때마다 메모리 사용량이 약 2배 증가.
- `min_child_weight(default=1)`
    - 자식 노드가 계속 분할되기 위한 최소한의 가중치합(헤시안 합)
- `gamma(min_split_loss, default=0)`
    - 노드가 분할되기 위한 최소한의 임계치, Loss(Gain)

1. 정규화
- `reg_lambda(L2 Norm, default=1)`
    - 정규화 항에서 가중치 w가 커지지 않도록 정규화
    - 노이즈에 민감하게 반응하지 않도록 함
- `ref_alpha(L2 Norm, default=0)`
    - 불필요한 가중치를 0으로 할당해 모델을 sparse하게 만듦
    - 차원이 높은 데이터에서 효과적

참고) 목적 함수에서 정규화 항

$$
\Omega(f_t) = \gamma T + \frac{1}{2} \lambda \|w\|^2 + \alpha \|w\|_1
$$

Optuna는 위 5개 주요 파라미터를 동적으로 선택한다. TPE 알고리즘에 기반한다.

## 2. Tree-structured Parzen Estimator (TPE) 알고리즘

일반 모델은 임의의 (하이퍼) 파라미터 x를 넣으면 성능 y가 어떻게 나올까에 대한 P(x|y)를 사용한다. 

TPE는 역으로 특정 성능 y가 나왔을 때 어떤 파라미터 x가 사용되었는가를 추적한다. 

!ig_0a8aa5da49e36161016a179b12eb908191b0dcb7332696679a.png

공식

$$
P(x|y) = \begin{cases} l(x) & \text{if } y < y^* \text{ (성능이 좋은 그룹)} \\ g(x) & \text{if } y \ge y^* \text{ (성능이 나쁜 그룹)} \end{cases}
$$

- l(x) : 성능이 좋았던 파라미터 분포
- g(x) : 성능이 나빴던 파라미터 분포
- y* : 성능 좋음/나쁨을 판단하는 임계치

l(x)와 g(x)는 성능 좋은/나쁜 파라미터를 모은 후 KDE 과정을 통해 연속적인 분포 곡선을 이룬다.

성능이 나쁘면, l(x)가 낮아지고 좋으면 g(x)가 낮아짐.

이후 EI(Expected Improvement)를 계산하여 EI 값이 가장 높은 파라미터를 선택한다.

$$
EI(x) \propto \frac{l(x)}{g(x)}
$$

Note. 하이퍼파라미터들의 분포는 다변량 고차원 공간에 존재한다.

앞 과정은 특정 파라미터 하나만 고려했을때의 과정이다. 실제로 `learning_rate`, `max_depth` 등 연속/이산 변수가 합쳐진 다변량 분포로 구성된다. 

따라서 KDE를 통해 형태 상관없이 연속 분포로 변환한다. 연속/이산형 변수는 EI 곡선 위에서 경사하강법을 사용해 최적의 파라미터를 찾는다.

Ex. 같은 XGBoost 모델로 5번의 실험을 진행했고, 실험마다 `max_depth`를 달리함

1. `max_depth` 설정에 따라서 정확도 측정

1번 실험: `max_depth=3` →정확도 90% (Good! 👍)

2번 실험: `max_depth=8` → 정확도 60% (Bad! 👎)

3번 실험: `max_depth=4` → 정확도 92% (Good! 👍)

4번 실험: `max_depth=9` →정확도 55% (Bad! 👎)

5번 실험: `max_depth=5`→ 정확도 88% (Good! 👍)

1. l(x)와 g(x) 선별

l(x)로 구성되는 설정은 [3, 4, 5] / g(x)로 구성되는 설정은 [8, 9]

1. EI 계산

```python
i) x=4
l(4)가 높음 / g(4)가 낮음
=> EI(4) = l(4) / g(4) 가 매우 높음

ii) x=8 
l(8)가 낮음 / g(4)가 높음
=> EI(8)가 매우 낮음

따라서 x=4를 선택
```

## 4. Early Stopping 및 Pruning (조기 종료 메커니즘)

XGBoost에서는 기본적을 Ealy Stop, Optuna에서는 Prunning을 제공한다. 

XGBoost의 Early Stop

- 매 라운드마다 Validation Dataset의 Loss를 계산하고 Loss가 가장 낮았던 트리를 메모리에 저장

Optuna의 Prunning

- 이전 round를 거치며 트리를 추가할 때마다 Loss를 전부 기록.
- 각 round마다 성능을 측정 후 이전 round에서 성능 대표값과 비교후 기준치 이하이면 학습을 멈춤

## 2. 대표값 입력

Rolling mask를 적용하고 24시간 범위 내 특징에 대한 대표값만 입력하도록 전처리

동적 수치형 데이터 대표값, *는 입력 특징명을 의미

- *_last : 최근값
- *_mean_24h : 24시간 범위 내 특징의 평균
- *_min_24h
- *_max_24h
- *_std_24h : 24시간 범위 내 특징의 표준편차
- *_delta_24h : 첫 시점 t, 마지막 시점 t+23 값의 차이

컬럼 정의서에 명시된 역치 교차 변수도 사용

- heart_rate > 100
- map_calculated < 65
- respiratory_rate > 22
- spo2 < 92

정적 데이터는 *_current 라는 suffix로 명명

범주형 변수는 XGBoost에 내장된 카테고리컬 데이터 처리 기능 사용

결측값은 별도 보간법 없이 XGBoost의 결측 처리 알고리즘에 맡김

이때 결측률이 90% 이상인 특징이 존재했다. 주로 lab 데이터였고, 이는 모델이 불안정하게 작동될 수 있는 가능성을 높였다. 

## 3. 모델 구조

### XGBRegressor

이전과 달리 XGBRegressor 을 사용했다.

!XGBRegressor_architecture.png

XGBClassifier와 차이점

1. 각 클래스별이 아닌 단일 위험도를 측정한다.
2. 단일 위험도를 각 클래스별로 정한 임계치와 비교해 Grade가 결정된다.
3. 목적 함수로 Squared Error가 사용된다.

### XGBClassifier

!XGBClassifier_architecture.png

## 4. 하이퍼파라미터 설정

### Optuna 사용

| 파라미터 | 최종 선택값 |
| --- | --- |
| `learning_rate` | 0.0786908249 |
| `max_depth` | 3 |
| `min_child_weight` | 19.1772630596 |
| `gamma` | 4.1361417552 |
| `subsample` | 0.7633269772 |
| `colsample_bytree` | 0.8468421823 |
| `reg_lambda` | 27.9408171181 |
| `reg_alpha` | 1.0543225354 |
| `early_stopping_rounds` | 41 |

### 고정 하이퍼파라미터

| 파라미터 | 고정값 |
| --- | --- |
| `objective` | `reg:squarederror` |
| `n_estimators` | 1000 |
| `eval_metric` | `rmse` |
| `tree_method` | `hist` |
| `device` | `cuda` |
| `enable_categorical` | `true` |
| `random_state` | 42 |
| `n_jobs` | -1 |

# 학습

## 모델 정의

```python
#======== 모델 정의 및 학습 ========
def xgb_regressor_option(objective: str = "reg:squarederror") -> dict:
    return {
        "objective": objective,
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 20,
        "gamma": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 10.0,
        "reg_alpha": 0.0,
        "eval_metric": "rmse",
        "early_stopping_rounds": 40,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "random_state": SEED,
        "n_jobs": -1,
    }
```

## Optuna 설정

```python
def suggest_xgb_params(trial, model_objective: str) -> dict:
    params = xgb_regressor_option(model_objective)
    params.update(
        {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 80.0),
            "gamma": trial.suggest_float("gamma", 0.5, 8.0),
            "subsample": trial.suggest_float("subsample", 0.65, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.85),
            "reg_lambda": trial.suggest_float("reg_lambda", 3.0, 50.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
            "early_stopping_rounds": trial.suggest_int(
                "early_stopping_rounds", 30, 50
            ),
        }
    )
    if model_objective == "reg:pseudohubererror":
        params["huber_slope"] = trial.suggest_float("huber_slope", 0.5, 5.0)
    return params
```

# 결과

## 사용 평가 지표

- 회귀 지표: MAE(Mean Absolud Error), RMSE(Root Mean Squared Error)
- 순서형 등급 지표: QWK, mean absolute grade error
- 분류 지표: accuracy, macro F1, macro precision, macro recall
- 클래스별 지표: per-class precision, recall, F1
- 고위험 지표: Grade 2/3 recall
- 오류 구조: confusion matrix, 절대 등급 오차
- 해석 가능성: XGBoost 내장 SHAP contribution

분류 지표와 클래스별 지표는 이전 실험 결과와 비교할 수 있다.

MAE, RMSE, Mean Absolute Grade Error는 낮을수록 좋고, 나머지 지표들은 높을수록 성능이 좋다고 본다.

# 결론

## learning curve

!image.png

!image.png

RMSE 기준으로 Early Stopping을 걸었고, 142 라운드에서 멈췄다. 

## 최종 모델 지표

Validation Dataset 기준으로 측정되었다. 

| 지표 | 값 | 이전 실험 결과 |
| --- | --- | --- |
| MAE | 0.8552 |  |
| RMSE | 1.0921 |  |
| QWK | 0.6061 |  |
| accuracy | 0.5149 | 0.4833 |
| macro F1 | 0.4349 | 0.3629 |
| macro precision | 0.4403 | 0.4111 |
| macro recall | 0.4433 | 0.3780 |
- QWK는 1에 가까울수록 성능이 좋고, 음수이면 나쁜 것으로 해석한다. 현재 수치는 약 0.61로 모델이 위험 등급 패턴을 전반적으로 학습했으나, 세부적인 등급 구분에는 제한적이다.
- MAE 결과 평균적으로 실제와 예측 등급의 오차는 약 0.86이다. 다만, RMSE이 MAE보다 약 0.2 크다. 이는 RMSE이 특정 샘플의 실제와 예측 등급 오차가 클수록 커지기 때문으로 보인다. 즉, 일부 샘플에서 실제와 예측 등급 간 오차가 큰 것으로 보인다.
- Accuracy는 약 51.5%, Macro F1 / Precision / Recall 은 약 43~44%로 이전 실험보다 성능이 3~7% 가량 상승했다.

## Confusion Matrix

현재 실험의 Confusion Matrix 

!image.png

과거 실험의 Confusion Matrix

!confusion_matrix.png

클래스 1, 2, 3은 이전보다 정답률이 소폭 늘어났으나 클래스 0에 대한 정답률은 약 27%(365개) 하락했다. 

특히 클래스 3에 대한 정답률은 약 47% 대폭 늘어났고, 이전 모델보다 등급을 과대예측하는 경향이 생겼다. 

## 클래스별 지표

현재 실험 지표

| **클래스** | **실제 갯수** | **precision** | **recall** | **F1** |
| --- | --- | --- | --- | --- |
| 0 | 1,353 | 0.7805 | 0.6098 | 0.6846 |
| 1 | 705 | 0.3158 | 0.3234 | 0.3196 |
| 2 | 477 | 0.1411 | 0.1174 | 0.1281 |
| 3 | 945 | 0.5238 | 0.7228 | 0.6074 |

이전 실험 지표

| **클래스** | **실제 클래스 수** | **Precision** | **Recall** | **F1** |
| --- | --- | --- | --- | --- |
| 0 | 1353 | 0.5825 | 0.8795 | 0.7008 |
| 1 | 705 | 0.2844 | 0.3050 | 0.2943 |
| 2 | 477 | 0.1034 | 0.0692 | 0.0829 |
| 3 | 945 | 0.6740 | 0.2582 | 0.3734 |

중간 등급 클래스 1, 2의 성능은 약 Precision, Recall이 약 2~5% 가량 늘어 미미하나, 끝 클래스에 대한 성능이 많이 변화하였다. 

클래스 0의 Recall은 약 27% 하락했다. 클래스 0만 몰아서 예측하지 않고 다른 클래스로도 예측하는 경향이 생기면서 실제 양성 예측 케이스가 줄었기 때문으로 추측된다. 

클래스 3의 Precision은 약 15% 하락했으나 Recall은 약 47% 상승했다. 모델이 과대예측하는 경향이 생기며 클래스 3으로 잘못 예측하는 경우가 많이 생겼기 때문으로 추측된다. 

## AUCROC/PR Curve

!image.png

- y_ge_n : 실제로 n등급 이상인 경우
    - `y_ge_n_AUROC=m` ⇒ 실제로 Grade ≥ n인 row과 Grade < n 인 row를 랜덤하게 하나 뽑을 때 `Grade ≥ n`인 row에 더 높은 점수를 줄 확률
    
    Ex. `y_ge_n_AUROC = 0.8144` 
    ⇒ 실제로 Grade가 3인 row와 Grade가 0, 1, 2인 row와 비교했을때 Grade 3인 row를 더 높게 점수를 줄 확률이 약 81.4%이다.
    
    - `y_ge_n_AUPRC=m` ⇒ `Grade ≥ n` 을 양성으로 볼때 Precision-Recall Curve의 면적

| 변수명 | 의미 | Positive로 고려하는 등급 | Negative로 고려하는 등급 |
| --- | --- | --- | --- |
| y_ge_1_AUROC | 1등급 이상 판별 AUROC | 1, 2, 3 | 0 |
| y_ge_2_AUROC | 2등급 이상 판별 AUROC | 2, 3 | 0, 1 |
| y_ge_3_AUROC | 3등급 판별 AUROC | 3 | 0, 1, 2 |
| y_ge_1_AUPRC | 1등급 이상 판별 AUPRC | 1, 2, 3 | 0 |
| y_ge_2_AUPRC | 2등급 이상 판별 AUPRC | 2, 3 | 0, 1 |
| y_ge_3_AUPRC | 3등급 판별 AUPRC | 3 | 0, 1, 2 |

각 케이스별로 AUROC는 약 81~83% 로 등급의 순서성을 잘 파악한 것으로 보인다. 

AUPRC는 각각 약 83.8% / 67.9% / 49.0% 이다. 클래스 3이 가장 적으므로 3등급 판별 AUPRC도 가장 작게 나타났다. 

특히 2등급/3등급 이상 판별 AUROC가 AUPRC보다 20-30% 더 크다. 이 경우 클래스 2, 3 / 클래스 3으로 예측시 거짓 양성 경우가 굉장히 많을 수 있음을 의미한다. 

## shap - 추후 분석 예정

# 결론

이번 실험에서는 Optuna를 설정하고, 클래스 서수를 모델에게 학습시키기 위해 XGBRegressor를 사용하였다. 또한, Rolling masking을 적용해 24시간 범위 내 수치형 데이터들의 대표값(평균, 최소값, 최대값 등)을 입력 특징으로 사용했다. 

중간 등급 클래스 1, 2의 성능 향상은 미미했으나, 끝 등급인 클래스 0, 3의 성능 변화가 매우 컸다. 

Confusion Matrix에서 클래스 0과 3에 대한 정답률이 크게 변동했다. 클래스 0에 대한 정답률은 88.0% → 61.0% 하락했고, 클래스 3에 대한 정답률은 25.8% → 72.3%로 크게 상승했다. 이전처럼 클래스 0으로만 예측하거나 과소예측하는 경향은 사라졌으나, 과대예측하는 경향이 생겼다.