# XGBoost 알고리즘 정리

이 문서는 `XGBoost_paper.md`에 나온 세 가지 알고리즘만 따로 정리한 것이다.

- Algorithm 1: Exact Greedy Algorithm for Split Finding
- Algorithm 2: Approximate Algorithm for Split Finding
- Algorithm 3: Sparsity-aware Split Finding

공통적으로 세 알고리즘은 트리를 만들 때 어떤 특징과 어떤 기준값으로 노드를 나눌지 찾는 분할 탐색(split finding)을 다룬다.

## 공통 분할 점수

XGBoost는 어떤 노드를 왼쪽 자식과 오른쪽 자식으로 나눌 때, 분할 후 손실이 얼마나 줄어드는지를 기준으로 분할을 평가한다.

$$
\mathcal{L}_{split}
= \frac{1}{2}
\left[
\frac{G_L^2}{H_L + \lambda}
+ \frac{G_R^2}{H_R + \lambda}
- \frac{G^2}{H + \lambda}
\right]
- \gamma
$$

- $G_L, H_L$: 왼쪽 자식 노드에 속한 데이터의 1차/2차 그래디언트 합
- $G_R, H_R$: 오른쪽 자식 노드에 속한 데이터의 1차/2차 그래디언트 합
- $G, H$: 분할 전 부모 노드에 속한 데이터의 1차/2차 그래디언트 합
- $\lambda$: 리프 점수 크기를 제어하는 정규화 계수
- $\gamma$: 리프 노드 추가에 대한 패널티

이 값이 클수록 해당 분할이 예측 오차를 더 많이 줄인다는 뜻이다.

## 1. Exact Greedy Algorithm for Split Finding

Exact Greedy Algorithm은 가능한 모든 특징과 가능한 모든 분할 지점을 직접 확인하여 가장 좋은 분할을 찾는 방식이다.

### 의사코드

**Input:** $I$, 현재 노드에 속한 인스턴스 집합  
**Input:** $m$, feature dimension

$$
\text{gain} \leftarrow 0
$$

$$
G \leftarrow \sum_{i \in I} g_i,\quad
H \leftarrow \sum_{i \in I} h_i
$$

**for** $k = 1$ to $m$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;$G_L \leftarrow 0,\quad H_L \leftarrow 0$

&nbsp;&nbsp;&nbsp;&nbsp;**for** $j$ in $\text{sorted}(I,\text{ by }x_{jk})$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$G_L \leftarrow G_L + g_j,\quad H_L \leftarrow H_L + h_j$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$G_R \leftarrow G - G_L,\quad H_R \leftarrow H - H_L$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;현재 분할 점수를 계산하고, 가장 큰 점수를 갱신한다.

&nbsp;&nbsp;&nbsp;&nbsp;**end**

**end**

**Output:** 가장 높은 점수를 가진 split

### 핵심 과정

1. 현재 노드에 속한 모든 데이터의 그래디언트 합 $G$ 와 헤시안 합 $H$ 를 계산한다.
2. 각 특징 $k$ 를 하나씩 순회한다.
3. 해당 특징값 $x_{jk}$ 기준으로 데이터를 정렬한다.
4. 정렬된 순서대로 분할선을 이동시키며 왼쪽/오른쪽 노드의 $G, H$ 를 갱신한다.
5. 각 분할 후보의 점수를 계산하고 가장 높은 점수를 가진 분할을 선택한다.

### 특징

- 모든 가능한 분할 후보를 직접 확인하므로 정확하다.
- 연속형 특징의 모든 분할 지점을 확인해야 하므로 계산 비용이 크다.
- 데이터가 메모리에 들어가는 단일 머신 환경에서 주로 사용하기 좋다.

## 2. Approximate Algorithm for Split Finding

Approximate Algorithm은 모든 분할 지점을 확인하지 않고, 대표 후보 분할점만 뽑아서 그중 최적의 분할을 찾는 방식이다.

### 의사코드

**for** $k = 1$ to $m$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;특징 $k$ 의 백분위수(percentiles)를 기준으로 후보 분할점 집합을 제안한다.

$$
S_k = \{s_{k1}, s_{k2}, \dots, s_{kl}\}
$$

&nbsp;&nbsp;&nbsp;&nbsp;후보 제안은 트리 단위(global) 또는 분할 단위(local)로 수행할 수 있다.

**end**

**for** $k = 1$ to $m$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;후보 분할점으로 나뉜 각 버킷에 대해 그래디언트 통계량을 집계한다.

$$
G_{kv}
\leftarrow
\sum_{j \in \{j \mid s_{k,v} \ge x_{jk} > s_{k,v-1}\}} g_j
$$

$$
H_{kv}
\leftarrow
\sum_{j \in \{j \mid s_{k,v} \ge x_{jk} > s_{k,v-1}\}} h_j
$$

**end**

집계된 버킷 통계량을 사용해 후보 분할점 중 가장 높은 점수를 가진 분할을 찾는다.

### 핵심 과정

1. 각 특징의 값 분포를 보고 대표 후보 분할점을 만든다.
2. 연속형 특징값을 후보 분할점 기준의 버킷으로 나눈다.
3. 각 버킷에 속한 데이터들의 $g_i, h_i$ 를 합산한다.
4. 개별 데이터가 아니라 버킷 단위 통계량으로 분할 점수를 계산한다.
5. 후보 분할점 중 가장 좋은 분할을 선택한다.

### Global vs Local

**Global 방식**은 트리를 만들기 전에 후보 분할점을 한 번 만들고, 트리의 모든 레벨에서 같은 후보를 사용한다.

- 후보 제안 비용이 적다.
- 깊은 노드의 데이터 분포를 세밀하게 반영하기 어렵다.
- 정확도를 유지하려면 후보 수가 더 많이 필요할 수 있다.

**Local 방식**은 노드가 분할될 때마다 해당 노드의 데이터만 보고 후보 분할점을 다시 만든다.

- 노드별 데이터 분포를 더 잘 반영한다.
- 더 적은 후보로도 좋은 정확도를 얻을 수 있다.
- 후보를 반복해서 만들어야 하므로 계산 비용이 늘어난다.

### 특징

- 모든 분할 후보를 보지 않으므로 Exact Greedy보다 빠르다.
- 대규모 데이터, 분산 환경, 외부 메모리 환경에 적합하다.
- 후보 분할점을 어떻게 잘 제안하느냐가 중요하다.
- 논문에서는 후보 제안을 위해 Weighted Quantile Sketch를 사용한다.

## 3. Sparsity-aware Split Finding

Sparsity-aware Split Finding은 결측값이나 희소한 특징을 효율적으로 처리하기 위한 분할 탐색 방식이다.

희소성은 다음과 같은 경우에 발생한다.

- 데이터에 결측값이 있는 경우
- 0 값이 많이 나타나는 경우
- 원핫 인코딩으로 대부분의 값이 비어 있는 경우

XGBoost는 각 분할 노드마다 결측값을 어느 방향으로 보낼지 나타내는 기본 방향(default direction)을 학습한다.

### 의사코드

**Input:** $I$, 현재 노드에 속한 인스턴스 집합  
**Input:** $I_k = \{i \in I \mid x_{ik} \neq \text{missing}\}$  
**Input:** $m$, feature dimension

$$
\text{gain} \leftarrow 0
$$

$$
G \leftarrow \sum_{i \in I} g_i,\quad
H \leftarrow \sum_{i \in I} h_i
$$

**for** $k = 1$ to $m$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;결측값이 오른쪽으로 가는 경우를 평가한다.

&nbsp;&nbsp;&nbsp;&nbsp;$G_L \leftarrow 0,\quad H_L \leftarrow 0$

&nbsp;&nbsp;&nbsp;&nbsp;**for** $j$ in $\text{sorted}(I_k,\text{ ascent order by }x_{jk})$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$G_L \leftarrow G_L + g_j,\quad H_L \leftarrow H_L + h_j$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$G_R \leftarrow G - G_L,\quad H_R \leftarrow H - H_L$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;현재 분할 점수를 계산하고, 가장 큰 점수를 갱신한다.

&nbsp;&nbsp;&nbsp;&nbsp;**end**

&nbsp;&nbsp;&nbsp;&nbsp;결측값이 왼쪽으로 가는 경우를 평가한다.

&nbsp;&nbsp;&nbsp;&nbsp;$G_R \leftarrow 0,\quad H_R \leftarrow 0$

&nbsp;&nbsp;&nbsp;&nbsp;**for** $j$ in $\text{sorted}(I_k,\text{ descent order by }x_{jk})$ **do**

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$G_R \leftarrow G_R + g_j,\quad H_R \leftarrow H_R + h_j$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$G_L \leftarrow G - G_R,\quad H_L \leftarrow H - H_R$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;현재 분할 점수를 계산하고, 가장 큰 점수를 갱신한다.

&nbsp;&nbsp;&nbsp;&nbsp;**end**

**end**

**Output:** 가장 높은 점수를 가진 split과 default direction

### 핵심 과정

1. 각 특징 $k$ 에 대해 결측되지 않은 데이터 집합 $I_k$ 만 사용한다.
2. 결측값을 오른쪽으로 보낸다고 가정하고 분할 후보를 평가한다.
3. 결측값을 왼쪽으로 보낸다고 가정하고 분할 후보를 평가한다.
4. 두 경우 중 더 높은 점수를 만드는 방향을 해당 노드의 기본 방향으로 선택한다.
5. 이후 예측 시 해당 특징값이 없으면 학습된 기본 방향으로 이동한다.

### 특징

- 결측값을 단순히 제거하거나 0으로 채우지 않는다.
- 각 노드에서 결측값이 갈 최적 방향을 데이터로부터 학습한다.
- 결측되지 않은 항목만 방문하므로 희소 데이터에서 계산량이 줄어든다.
- 원핫 인코딩처럼 대부분의 값이 비어 있는 데이터에서도 효율적으로 동작한다.

## 요약

| 알고리즘 | 목적 | 핵심 아이디어 | 적합한 상황 |
|---|---|---|---|
| Exact Greedy | 최적 분할을 정확히 찾기 | 모든 특징과 모든 분할 지점 확인 | 단일 머신, 메모리에 들어가는 데이터 |
| Approximate | 근사적으로 좋은 분할 찾기 | 대표 후보 분할점만 사용 | 대규모 데이터, 분산/외부 메모리 환경 |
| Sparsity-aware | 희소 데이터와 결측값 처리 | 결측값의 기본 방향을 학습 | 결측값, 0, 원핫 인코딩이 많은 데이터 |
