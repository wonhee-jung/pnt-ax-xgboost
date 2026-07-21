# XGBoost 내장 Categorical Data 내용 정리

버전 1.5부터 XGBoost가 범주형 데이터 처리 가능
현재 문서는 XGBoost 3.2.0 기준

처리 간단 과정
- 수치형=> value < threshold
- 범주형 => partitioning / one-hot encoding 둘 중 하나 사용
    - one-hot encoding 사용시 value == category 형태로 정의

## scikit-learn 인터페이스를 사용한 훈련
XGBoost에 범주형 데이터를 전달하는 가장 쉬운 방법 : dataframe, XGBClassifier 같은 scikit-learn 인터페이스 사용
- 조건 : 입력 예측값의 모든 타입을 category로 지정 필요
Ex. 
``` python
X["cat_feature"] = X["cat_feature"].astype("category")
```

이후 분류 과제에서 XGBClassifier 사용시 `enable_categorical`를 설정
``` python
# 지원되는 트리 메서드는 `approx` 와 `hist` 입니다.
clf = xgb.XGBClassifier(tree_method="hist", enable_categorical=True, device="cuda")

# X는 이전 코드 스니펫에서 생성한 데이터프레임입니다.
clf.fit(X, y)

# 직렬화를 위해 반드시 JSON/UBJSON을 사용해야 합니다. 그렇지 않으면 정보가 손실됩니다.
clf.save_model("categorical-model.json")
```

훈련 이후 다른 기능에 적용 가능
``` python 
# 그래프 가져오기
graph = xgb.to_graphviz(clf, num_trees=1)

# 또는 matplotlib 축(axis) 가져오기
ax = xgb.plot_tree(clf, num_trees=1)

# 특성 중요도 가져오기
clf.feature_importances_

```

- 원리 : sckit-learn 인터페이스와 유사, category 타입으로 dataframe 생성 후 enable_categorical을 설정해 XGBoost가 사용하도록 함


## 최적 분할
버전 1.6부터 추가됨

노드 분할 시 범주형 예측 변수들을 partitioning 하는 기술. 범주형 데이터들 중 유사한 리프 값을 갖는 데이터끼리 묶음.

Ex. SHAP 계산 과정
```
SHAP = booster.predict(Xy, pred_interactions=True)

# 범주형 특성은 "c"로 표시됩니다.
print(booster.feature_types)
```

## 자동 재인코딩(데이터 일관성)
버전 3.1부터 파이썬에 한정해 새 입력 데이터에 대해 자동 재인코딩 수행 가능
다른 언어와 달리 딕셔너리 형태를 이용해 범주와 정수형을 매칭할 수 있기 때문
입력 데이터가 dataframe(pandas, cuDF 등)일때 인코딩을 기억하고 추론 및 연속 훈련 중 재인코딩 수행 가능


필수 조건
1. 범주 이름 타입은 3가지 중 하나. string / 부호가 있거나 없는 8~64비트 정수 / 32 혹은 64비트 부동 소수점
2. 입력 타입이 반드시 일치해야함.
- Ex. 훈련 데이터셋에서 범주형 dataframe이 unsigned int로 구성되었는데, 테스트 데이터셋에서 그냥 int로 구성되면 에러 발생
- 이 경우 sklearn.preprocessing.OrdinalEncoder 같은 데이터 변환기 필요
- 예시는 Feature engineering pipeline for categorical data 참조

Ex. dataframe 예시
``` python
# 문자열 타입
{"acoustic": 0, "indie": 1, "blues": 2, "country": 3}

# 정수 타입
{-1: 0, 1: 1, 3: 2, 7: 3}

# 데이터프레임 구현에 따라 부호가 있거나 없을 수 있음
{5: 0, 1: 1, 3: 2, 7: 3}

# 부동 소수점 타입 (32비트 및 64비트 지원)
{-1.0: 0, 1.0: 1, 3.0: 2, 7.0: 3}
```


## 기타사항
XGBoost는 입력 범주형 데이터의 인코딩 코드가 [0, (범주 데이터 갯수 - 1)]까지 정수로 고려함. 다만 사용자의 실수 혹은 훈련 데이터셋 결측값으로 인해 잘못된 값이 입력될 수도 있음. 

이는 훈련할 때 검증할 수 있으나 추론시에는 성능/속도 향상을 위해 분할 조건에서 "not-chosen category"과 동일하게 처리됨


# 알고리즘
- `tree_method='hist'/'approx' 로 최적 분할 알고리즘 사용
- 카테고리컬 데이터도 XGBoost의 기본적 알고리즘에 의해 처리됨
1. 카테고리컬 데이터 별로 1차/2차 그레디언트 계산
$$G_c = \sum_{i \in c} g_i, \quad H_c = \sum_{i \in c} h_i$$

2. 카테고리컬 데이터 정렬
- 탐색 공간에 대한 시간 복잡도가 2^K-1 에서 K-1로 감소됨
$$\text{Score}_c = \frac{G_c}{H_c + \lambda}$$
- 위 정렬 공식을 사용해 오른쪽/왼쪽으로 카테고리컬 데이터 정렬

3. 최적의 분할 탐색
$$\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$

## 수치형 데이터 처리와 비교
1. 정릴 기준
- 수치형 : 데이터 크기 순
- 카테고리 : G_c / H_c 비율 순

2. 정렬 시점
- 수치형 : 학습 전 전역적으로 한 번 정렬
- 카테고리 : 트리가 깊어질 때마다 각 노드에서 매번 동적으로 정렬

3. 분할 형태
- 수치형 : 부등호 기반
- 카테고리 : 집합 기반