# XGBoost 병렬 처리와 캐시 최적화

이 문서는 XGBoost의 병렬 학습 구조와 cache-aware access를 정리한다.

## 1. 병렬 처리의 기본 아이디어

XGBoost에서 트리 학습의 핵심 병목은 split finding이다.  
각 노드에서 여러 feature를 확인하고, 각 feature의 가능한 분할점을 평가해야 하기 때문이다.

Column Block 구조를 사용하면 feature별 통계량 수집을 병렬화할 수 있다.

```text
feature 1 split 탐색 -> thread 1
feature 2 split 탐색 -> thread 2
feature 3 split 탐색 -> thread 3
...
```

각 thread는 자신이 맡은 feature column을 스캔하며 gradient 통계량을 누적한다.

## 2. Column 단위 병렬화

Column Block은 각 feature가 독립적인 정렬 column으로 저장되어 있다.

따라서 서로 다른 feature column의 split 후보는 병렬로 평가할 수 있다.

```text
Column Block
  -> column A scan
  -> column B scan
  -> column C scan
```

각 column에서 계산한 best split 후보를 모은 뒤, 전체 후보 중 가장 좋은 split을 선택한다.

## 3. 병렬 처리와 column subsampling

Column Block은 column subsampling도 쉽게 지원한다.

전체 feature 중 일부만 선택한 뒤, 선택된 column에 대해서만 병렬 split 탐색을 수행한다.

```text
전체 feature
  -> sampled feature subset
  -> parallel split finding
```

이 방식은 계산량을 줄이고 과적합을 완화하는 데도 도움이 된다.

## 4. 캐시 문제가 생기는 이유

Column Block은 feature 값 기준으로 정렬되어 있다.  
하지만 gradient 통계량 $g_i, h_i$ 는 row index 기준으로 접근해야 한다.

즉, feature column은 연속적으로 읽을 수 있지만, 각 row의 gradient 통계량은 메모리에서 비연속적으로 가져오게 된다.

```text
정렬된 feature column scan
  -> row index 확인
  -> 해당 row의 g_i, h_i fetch
  -> 통계량 누적
```

이 비연속 메모리 접근 때문에 CPU cache miss가 발생할 수 있다.

## 5. Cache-aware Prefetching

논문에서는 Exact Greedy 방식에서 cache-aware prefetching을 사용한다고 설명한다.

핵심은 각 thread에 내부 buffer를 두고, gradient 통계량을 미리 가져온 뒤 mini-batch 방식으로 누적하는 것이다.

```text
row index scan
  -> gradient statistics prefetch
  -> thread-local buffer 저장
  -> mini-batch accumulate
```

이렇게 하면 매번 즉시 비연속 메모리에 접근하면서 누적하는 방식보다 cache miss 영향을 줄일 수 있다.

## 6. Block Size 조정

Approximate 방식에서는 적절한 block size 선택이 중요하다.

block이 너무 작으면:

- thread당 작업량이 너무 작아진다.
- 병렬화 효율이 떨어진다.

block이 너무 크면:

- gradient 통계량이 CPU cache에 잘 들어가지 않는다.
- cache miss가 늘어난다.

논문에서는 block당 $2^{16}$ 개의 예시가 cache 특성과 병렬화 효율 사이의 균형을 잘 맞춘다고 설명한다.

## 7. 요약

| 주제 | 핵심 |
|---|---|
| 병렬화 단위 | feature column |
| 기반 구조 | Column Block |
| 병렬 처리 방식 | 여러 column을 동시에 스캔 |
| 캐시 문제 | row index 기반 gradient fetch가 비연속 접근을 만듦 |
| 해결 방식 | prefetching, thread-local buffer, mini-batch accumulate |
| block size | 병렬화 효율과 cache 효율의 균형 |

핵심은 XGBoost가 feature column 단위 병렬화를 사용하면서, 그로 인해 생기는 비연속 메모리 접근 문제를 cache-aware 설계로 완화한다는 점이다.
