# XGBoost 외부 메모리와 분산 구조

이 문서는 XGBoost가 메모리에 다 들어가지 않는 대규모 데이터를 처리하는 방식과 분산 학습 구조를 정리한다.

## 1. 외부 메모리 구조가 필요한 이유

대규모 데이터는 한 머신의 메모리에 모두 올라가지 않을 수 있다.  
이 경우 일반적인 인메모리 학습 방식은 전체 데이터를 처리하지 못하거나 매우 큰 메모리를 요구한다.

XGBoost는 out-of-core computation을 통해 디스크에 있는 데이터를 block 단위로 읽으면서 학습할 수 있다.

```text
대규모 데이터
  -> 여러 block으로 분할
  -> block을 디스크에 저장
  -> 학습 중 필요한 block을 메모리로 prefetch
```

## 2. Block 기반 외부 메모리 학습

외부 메모리 환경에서 데이터는 여러 block으로 나뉘어 디스크에 저장된다.

학습 중에는 독립적인 prefetch thread가 다음 block을 메모리 buffer로 미리 읽어온다.

```text
disk block read
  -> memory buffer
  -> training thread consume
```

목표는 계산과 디스크 읽기를 겹치게 만들어, 디스크 I/O 때문에 학습이 멈추는 시간을 줄이는 것이다.

## 3. Block Compression

외부 메모리에서 가장 큰 병목은 디스크 읽기다.  
XGBoost는 디스크에서 읽어야 하는 데이터 양을 줄이기 위해 block compression을 사용한다.

논문에서 설명한 방식은 다음과 같다.

- block을 column 단위로 압축한다.
- block이 메모리로 로드될 때 별도 thread가 압축을 해제한다.
- feature 값은 범용 압축 알고리즘으로 압축한다.
- row index는 block 시작 인덱스와의 offset으로 저장한다.
- offset 저장에는 16비트 정수를 사용한다.

이 방식은 압축 해제 계산 비용을 조금 쓰는 대신, 디스크 읽기 비용을 줄인다.

## 4. Block Sharding

여러 디스크를 사용할 수 있다면 데이터를 여러 디스크에 나누어 저장할 수 있다.

```text
disk 1 -> block shard A
disk 2 -> block shard B
disk 3 -> block shard C
```

각 디스크에는 prefetcher thread가 붙어 데이터를 메모리 buffer로 가져온다.  
학습 thread는 각 buffer에서 번갈아 데이터를 읽는다.

이 구조는 여러 디스크의 읽기 처리량을 동시에 활용하기 위한 것이다.

## 5. 외부 메모리 구조 요약

```text
Disk Blocks
  -> Compression
  -> Prefetch Thread
  -> Memory Buffer
  -> Training Thread
```

핵심은 디스크에 있는 데이터를 block 단위로 관리하고, 압축과 prefetch를 통해 디스크 I/O 병목을 줄이는 것이다.

## 6. 분산 학습 구조

XGBoost는 단일 머신뿐 아니라 여러 머신에서도 학습할 수 있다.

논문에서는 분산 버전이 rabit 라이브러리의 allreduce 위에 구축되었다고 설명한다.

분산 환경에서는 각 머신이 데이터의 일부 block을 처리하고, 각자 계산한 통계량을 모아 전체 split 결정을 수행한다.

```text
worker 1 -> local gradient statistics
worker 2 -> local gradient statistics
worker 3 -> local gradient statistics
          -> allreduce
          -> global statistics
          -> best split 결정
```

## 7. 분산 환경에서의 장점

분산 구조의 목적은 데이터와 계산을 여러 머신에 나누는 것이다.

- 더 큰 데이터를 처리할 수 있다.
- 각 머신이 일부 데이터만 스캔하므로 계산이 분산된다.
- allreduce로 필요한 통계량을 모아 일관된 split 결정을 할 수 있다.
- 메모리가 부족한 경우 out-of-core 구조와 결합할 수 있다.

논문에서는 XGBoost가 Hadoop, MPI, Sun Grid Engine에서 실행될 수 있고, Spark/Flink 같은 JVM 빅데이터 스택과도 통합될 수 있다고 설명한다.

## 8. 외부 메모리와 분산 구조의 결합

XGBoost의 확장성은 외부 메모리와 분산 구조가 따로 존재하는 것이 아니라 함께 결합된다는 데 있다.

```text
대규모 데이터
  -> 여러 머신에 분산
  -> 각 머신에서 block 단위 저장
  -> 메모리 부족 시 out-of-core 사용
  -> allreduce로 통계량 집계
  -> 전체 모델 학습
```

이 구조 덕분에 XGBoost는 메모리에 모든 데이터를 올리지 못하는 상황에서도 대규모 학습을 수행할 수 있다.

## 9. 요약

| 주제 | 핵심 |
|---|---|
| Out-of-core | 데이터를 block 단위로 디스크에 저장하고 읽으며 학습 |
| Prefetch | 디스크 읽기와 계산을 겹쳐 I/O 대기 감소 |
| Block Compression | 디스크에서 읽는 데이터 크기 감소 |
| Block Sharding | 여러 디스크의 처리량 활용 |
| Distributed Training | 여러 worker가 local 통계량 계산 |
| Allreduce | local 통계량을 global 통계량으로 집계 |

핵심은 XGBoost가 block 구조를 중심으로 메모리, 디스크, 여러 머신을 함께 활용해 대규모 데이터를 처리한다는 점이다.
