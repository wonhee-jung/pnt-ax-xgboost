# XGBoost 모델 계층

이 문서는 XGBoost를 여러 계층으로 나누어 본 구조를 정리한다.  
`XGBoost_architecture.md`가 기본 구조라면, 이 문서는 그 구조를 조금 더 세분화한 advanced 관점이다.

## 1. 전체 모델 계층

XGBoost의 최상위 모델은 여러 개의 회귀 트리를 더한 앙상블이다.

$$
\hat{y}_i = \sum_{k=1}^{K} f_k(x_i)
$$

모델 계층에서 보면 다음과 같이 나눌 수 있다.

```text
XGBoost Model
  -> Tree Ensemble
      -> Regression Tree
          -> Split Node
          -> Leaf Node
              -> Leaf Score
```

즉, XGBoost 모델은 단일 트리가 아니라 여러 트리의 집합이고, 각 트리는 분기 노드와 리프 노드로 구성된다.

## 2. Tree Ensemble 계층

Tree Ensemble 계층은 여러 개의 트리 함수를 관리한다.

- 각 트리 $f_k$ 는 독립적인 회귀 트리다.
- 최종 예측은 모든 트리 출력의 합이다.
- 새 트리는 이전 트리들의 예측을 보완하는 방향으로 추가된다.

이 계층의 핵심은 “트리 하나가 완벽한 예측을 하는 것”이 아니라, “여러 트리가 조금씩 보정값을 더하는 것”이다.

## 3. Regression Tree 계층

각 회귀 트리는 다음 두 요소로 표현된다.

$$
f(x) = w_{q(x)}
$$

- $q(x)$: 입력 $x$ 를 특정 리프 노드로 보내는 트리 구조
- $w$: 각 리프 노드가 가지는 점수 벡터

입력 데이터가 트리의 분기 조건을 따라 리프 노드에 도달하면, 해당 리프 노드의 점수 $w_j$ 가 그 트리의 출력이 된다.

## 4. Split Node 계층

Split Node는 데이터를 둘로 나누는 조건을 가진다.

예시는 다음과 같다.

```text
age < 30
income < 5000
feature_12 < 0.8
```

각 split node는 특정 feature와 threshold를 기준으로 데이터를 왼쪽 또는 오른쪽 자식 노드로 보낸다.

XGBoost는 split을 고를 때 단순히 데이터 개수나 불순도만 보지 않고, 손실 함수의 1차/2차 그래디언트 통계량을 사용한다.

## 5. Leaf Node 계층

Leaf Node는 최종 출력 점수를 가진다.

일반적인 분류 트리의 리프가 클래스 라벨을 반환하는 것과 달리, XGBoost의 리프는 실수 점수를 반환한다.

$$
w_j^* = - \frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}
$$

- $I_j$: 리프 $j$ 에 속한 데이터 집합
- $g_i$: 1차 그래디언트
- $h_i$: 2차 그래디언트
- $\lambda$: 리프 점수 크기를 제어하는 정규화 계수

따라서 리프 점수는 해당 리프에 모인 데이터들의 오차 방향을 반영하는 보정값이다.

## 6. Objective 계층

XGBoost 모델은 손실 함수와 정규화 패널티를 함께 최소화한다.

$$
\mathcal{L}(\phi)
= \sum_i l(\hat{y}_i, y_i)
+ \sum_k \Omega(f_k)
$$

정규화 항은 다음과 같다.

$$
\Omega(f)
= \gamma T
+ \frac{1}{2}\lambda \|w\|^2
$$

- $\gamma T$: 리프 노드 수가 많아지는 것에 대한 패널티
- $\frac{1}{2}\lambda \|w\|^2$: 리프 점수가 너무 커지는 것에 대한 패널티

이 계층은 모델이 단순히 학습 데이터를 잘 맞추는 것에 그치지 않고, 너무 복잡한 트리를 만들지 않도록 제어한다.

## 7. 계층 요약

| 계층 | 역할 |
|---|---|
| XGBoost Model | 전체 앙상블 모델 |
| Tree Ensemble | 여러 회귀 트리의 합 |
| Regression Tree | 입력을 리프 점수로 매핑 |
| Split Node | feature와 threshold로 데이터 분기 |
| Leaf Node | 실수 점수 출력 |
| Objective | 손실과 정규화 패널티를 함께 최적화 |

핵심은 XGBoost가 “트리 집합”, “리프 점수”, “정규화 목적 함수”를 계층적으로 결합한 모델이라는 점이다.
