# XGBoost 데이터 레이아웃

이 문서는 XGBoost가 빠른 트리 학습을 위해 데이터를 어떻게 배치하는지 정리한다.

## 1. 데이터 레이아웃이 중요한 이유

트리 학습에서 가장 비용이 큰 작업 중 하나는 split을 찾기 위해 데이터를 정렬하고 스캔하는 것이다.

각 노드에서 모든 feature의 가능한 분할점을 확인하려면, feature 값 기준으로 데이터를 반복해서 정렬하거나 탐색해야 한다.  
XGBoost는 이 비용을 줄이기 위해 데이터를 학습 전에 미리 정렬된 block 형태로 저장한다.

## 2. Column Block

XGBoost의 핵심 데이터 레이아웃은 Column Block이다.

Column Block은 데이터를 column 단위로 저장하고, 각 column 내부를 feature 값 기준으로 정렬한 구조다.

```text
Column Block
  -> feature 1: sorted entries
  -> feature 2: sorted entries
  -> feature 3: sorted entries
  -> ...
```

논문에서는 각 block이 compressed column, 즉 CSC 형식에 가깝게 저장된다고 설명한다.

## 3. 학습 전 1회 전처리

Column Block은 학습 전에 한 번 만들어진다.

```text
원본 데이터
  -> feature별 정렬
  -> column block 생성
  -> 이후 boosting iteration에서 반복 재사용
```

정렬 비용은 비싸지만, 한 번 만들어두면 여러 트리와 여러 boosting round에서 재사용할 수 있다.

## 4. Exact Greedy에서의 사용

Exact Greedy 방식에서는 전체 데이터셋을 하나의 block에 저장할 수 있다.

그 뒤 각 feature의 정렬된 값을 선형 스캔하면서 split 후보를 평가한다.

```text
정렬된 feature column 스캔
  -> 왼쪽/오른쪽 gradient 통계량 갱신
  -> split score 계산
  -> best split 선택
```

정렬된 column을 사용하기 때문에 매번 데이터를 다시 정렬할 필요가 없다.

## 5. Approximate 방식에서의 사용

Approximate 방식에서는 여러 block을 사용할 수 있다.

각 block은 전체 데이터의 row subset을 담을 수 있다.

```text
전체 데이터
  -> block 1
  -> block 2
  -> block 3
  -> ...
```

이 구조는 다음 환경에 유리하다.

- 여러 머신에 block을 나누어 저장하는 분산 학습
- 메모리에 다 들어가지 않는 block을 디스크에 저장하는 외부 메모리 학습
- 후보 분할점 계산과 histogram 집계를 선형 스캔으로 처리하는 학습

## 6. Column Subsampling 지원

Column Block 구조는 feature 단위로 데이터가 나뉘어 있으므로, 열 하위 샘플링(column subsampling)을 적용하기 쉽다.

```text
전체 feature column
  -> 일부 column 선택
  -> 선택된 column만 split 탐색
```

이는 과적합을 줄이는 데도 도움이 되고, split 탐색에 사용하는 feature 수를 줄여 계산 속도에도 영향을 준다.

## 7. 시간 복잡도 관점

논문에서는 block 구조가 반복적인 정렬 비용을 줄인다고 설명한다.

기존 방식에서는 트리 학습 과정에서 정렬 비용이 반복적으로 들어갈 수 있다.  
Column Block을 사용하면 정렬은 학습 전 1회 전처리 비용으로 처리하고, 이후에는 정렬된 block을 반복 스캔한다.

Exact Greedy 기준으로 논문은 다음 차이를 설명한다.

```text
기존 방식:
O(K d ||x||_0 log n)

Block 구조:
O(K d ||x||_0 + ||x||_0 log n)
```

- $K$: 전체 트리 개수
- $d$: 트리 최대 깊이
- $||x||_0$: 결측되지 않은 항목 수
- $n$: 데이터 개수

핵심은 $||x||_0 \log n$ 정렬 비용을 매번 반복하지 않고, 한 번의 전처리 비용으로 밀어낸다는 점이다.

## 8. 요약

| 구성 | 역할 |
|---|---|
| Column Block | feature별 정렬 저장 구조 |
| CSC 형태 | 희소 데이터와 column scan에 유리 |
| 사전 정렬 | 반복 정렬 비용 제거 |
| 여러 block | 분산/외부 메모리 환경 지원 |
| column subsampling | 일부 feature만 선택해 학습 가능 |

데이터 레이아웃의 핵심은 XGBoost가 split 탐색을 빠르게 하기 위해 데이터를 feature별로 정렬된 block으로 미리 바꿔두고 재사용한다는 점이다.
