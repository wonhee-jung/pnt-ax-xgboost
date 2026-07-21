Tianqi Chen University of Washington tqchen@cs.washington.edu 
Carlos Guestrin University of Washington guestrin@cs.washington.edu

# 초록

트리 부스팅(Tree boosting)은 매우 효과적이고 널리 사용되는 기계 학습 방법이다. 
본 논문에서 우리는 많은 기계 학습 챌린지에서 최첨단(state-of-the-art) 결과를 달성하기 위해 데이터 과학자들이 널리 사용하는 XGBoost라는 확장 가능한 엔드투엔드(end-to-end) 트리 부스팅 시스템을 기술한다. 
우리는 희소 데이터(sparse data)를 위한 새로운 희소성 인식(sparsity-aware) 알고리즘과 대략적인 트리 학습을 위한 가중 분위수 스케치(weighted quantile sketch)를 제안한다. 
더 중요하게는, 확장 가능한 트리 부스팅 시스템을 구축하기 위해 캐시 액세스 패턴, 데이터 압축 및 샤딩(sharding)에 대한 통찰력을 제공한다. 
이러한 통찰력을 결합함으로써, XGBoost는 기존 시스템보다 훨씬 적은 자원을 사용하여 수십억 개의 예시 이상으로 확장된다.


**Keywords**

Large-scale Machine Learning


# 1. INTRODUCTION

기계 학습(machine learning)과 데이터 기반 접근 방식은 많은 분야에서 매우 중요해지고 있다. 
스마트 스팸 분류기(classifier)는 엄청난 양의 스팸 데이터와 사용자 피드백으로부터 학습하여 우리의 이메일을 보호하며; 광고 시스템은 올바른 맥락(context)에 적절한 광고를 매칭하는 것을 학습하고; 사기 탐지 시스템은 악의적인 공격자로부터 은행을 보호하며; 이상 이벤트 탐지 시스템은 실험 물리학자들이 새로운 물리학으로 이끄는 이벤트를 찾도록 돕는다. 
이러한 성공적인 애플리케이션을 이끄는 두 가지 중요한 요인이 있다: 복잡한 데이터 의존성을 포착하는 효과적인 (통계적) 모델의 사용과 대규모 데이터셋으로부터 관심 있는 모델을 학습하는 확장 가능한 학습 시스템이다.

실제 사용되는 기계 학습 방법 중에서, 그래디언트 트리 부스팅(gradient tree boosting) [10]은 많은 애플리케이션에서 빛을 발하는 하나의 기술이다. 
트리 부스팅은 많은 표준 분류 벤치마크에서 최첨단(state-of-the-art) 결과를 제공하는 것으로 나타났다 [16]. 랭킹을 위한 트리 부스팅의 변형인 LambdaMART [5]는 랭킹 문제에서 최첨단 결과를 달성했다. 
독립형 예측기(predictor)로 사용되는 것 외에도, 광고 클릭률 예측을 위한 실제 프로덕션 파이프라인(pipelines)에도 통합된다 [15]. 
마지막으로, 이것은 앙상블(ensemble) 방법의 사실상의 선택이며 넷플릭스 프라이즈 [3]와 같은 챌린지에서 사용된다.

본 논문에서 우리는 트리 부스팅을 위한 확장 가능한 기계 학습 시스템인 XGBoost를 기술한다. 
이 시스템은 오픈 소스 패키지로 제공된다. 시스템의 영향력은 수많은 기계 학습 및 데이터 마이닝 챌린지에서 널리 인정받았다. 
기계 학습 경쟁 사이트인 캐글(Kaggle)에서 개최된 챌린지를 예로 들어보자. 
2015년 동안 캐글 블로그에 게시된 29개의 챌린지 우승 솔루션 중 17개 솔루션이 XGBoost를 사용했다. 이러한 솔루션 중 8개는 모델을 학습하기 위해 오직 XGBoost만을 사용한 반면, 대부분의 다른 솔루션은 앙상블에서 XGBoost를 신경망(neural nets)과 결합했다. 비교를 하자면, 두 번째로 가장 인기 있는 방법인 심층 신경망(deep neural nets)은 11개 솔루션에서 사용되었다. 시스템의 성공은 KDDCup 2015에서도 목격되었는데, 여기서 XGBoost는 상위 10개 안에 든 모든 우승 팀에 의해 사용되었다. 
게다가, 우승 팀들은 앙상블 방법이 잘 구성된 XGBoost를 아주 적은 차이로만 능가한다고 보고했다 [1].
이러한 결과들은 우리의 시스템이 광범위한 문제에서 최첨단(state-of-the-art) 결과를 제공한다는 것을 입증한다. 
이러한 우승 솔루션들의 문제 예시에는 다음이 포함된다: 매장 매출 예측; 고에너지 물리학 이벤트 분류; 웹 텍스트 분류; 고객 행동 예측; 모션 감지; 광고 클릭률(click through rate) 예측; 악성코드 분류; 상품 카테고리화; 위험 리스크 예측; 대규모 온라인 강좌 중도 탈락률 예측. 도메인 의존적인 데이터 분석과 특징 엔지니어링(feature engineering)이 이러한 솔루션에서 중요한 역할을 하지만, XGBoost가 학습기(learner)의 합의된 선택이라는 사실은 우리 시스템과 트리 부스팅의 영향력과 중요성을 보여준다.

XGBoost의 성공 뒤에 있는 가장 중요한 요인은 모든 시나리오에서의 확장성(scalability)이다. 
이 시스템은 단일 머신에서 기존의 인기 있는 솔루션보다 10배 이상 빠르게 실행되며, 분산 또는 메모리 제한 환경에서 수십억 개의 예시로 확장된다. 
XGBoost의 확장성은 몇 가지 중요한 시스템 및 알고리즘 최적화 덕분이다. 
이러한 혁신에는 다음이 포함된다: 
희소 데이터(sparse data)를 처리하기 위한 새로운 트리 학습 알고리즘; 
대략적인 트리 학습에서 인스턴스 가중치 처리를 가능하게 하는 이론적으로 정당화된 가중 분위수 스케치(weighted quantile sketch) 절차. 
병렬 및 분산 컴퓨팅은 학습을 더 빠르게 만들어 더 빠른 모델 탐색을 가능하게 한다. 

더 중요하게는, XGBoost는 외부 메모리(out-of-core) 컴퓨팅을 활용하여 데이터 과학자들이 데스크톱에서 수억 개의 예시를 처리할 수 있도록 한다. 
마지막으로, 이러한 기술들을 결합하여 최소한의 클러스터 자원으로 훨씬 더 큰 데이터로 확장되는 엔드투엔드(end-to-end) 시스템을 만드는 것은 훨씬 더 흥미로운 일이다. 
본 논문의 주요 기여는 다음과 같이 나열된다:

- 우리는 고도로 **확장 가능한** 엔드투엔드(end-to-end) **트리 부스팅 시스템**을 설계하고 구축한다.
    
- 우리는 효율적인 후보 제안 계산을 위해 이론적으로 정당화된 **가중 분위수 스케치**(weighted quantile sketch)를 제안한다.
    
- 우리는 병렬 트리 학습을 위한 **새로운 희소성 인식(sparsity-aware) 알고리즘**을 도입한다.
    
- 우리는 **외부 메모리(out-of-core)** 트리 학습을 위한 **효과적인 캐시 인식(cache-aware) 블록 구조**를 제안한다.

병렬 트리 부스팅(parallel tree boosting) [22, 23, 19]에 대한 기존 연구들이 일부 존재하지만, 외부 메모리 컴퓨팅(out-of-core computation), 캐시 인식(cache-aware) 및 희소성 인식(sparsity-aware) 학습과 같은 방향은 탐구되지 않았다. 
더 중요하게는, 이러한 모든 측면을 결합한 엔드투엔드(end-to-end) 시스템은 실제 사용 사례를 위한 새로운 솔루션을 제공한다. 이를 통해 데이터 과학자뿐만 아니라 연구자들도 트리 부스팅 알고리즘의 강력한 변형들을 구축할 수 있다 [7, 8]. 이러한 주요 기여 외에도, 우리는 완전성을 위해 포함할 정규화된 학습 목적 함수(regularized learning objective)를 제안하는 추가적인 개선을 이뤄냈다.

논문의 나머지 부분은 다음과 같이 구성된다. 
먼저 2절에서 트리 부스팅을 검토하고 정규화된 목적 함수를 소개한다. 
그런 다음 3절에서는 분할 탐색 방법(split finding methods)을 설명하고, 4절에서는 시스템 설계를 설명하며, 우리가 기술하는 각 최적화에 대한 정량적 지원을 제공하기 위해 관련이 있는 경우 실험 결과를 포함한다. 관련 연구는 5절에서 논의된다. 자세한 엔드투엔드 평가는 6절에 포함되어 있다. 마지막으로 7절에서 논의를 마무리한다.


# 2. TREE BOOSTING IN A NUTSHELL

우리는 이 섹션에서 그래디언트 트리 부스팅 알고리즘을 검토한다. 
유도는 그래디언트 부스팅의 기존 문헌들과 동일한 아이디어를 따른다. 
구체적으로 2차(second order) 방법은 Friedman 등 [12]에서 유래되었다. 
우리는 실제 사용 시 도움이 되는 것으로 밝혀진 정규화된 목적 함수에서 사소한 개선을 이루었다.


## 2.1 Regularized Learning Objective
### Tree Ensemble

![[XGBoost Scalable Tree Boosting System_Fig1.png]]

$n$ 개의 예시와 $m$ 개의 특징(feature)을 가진 주어진 데이터셋 $\mathcal{D} = \{ (x_i, y_i) \}$ ($|\mathcal{D}| = n, x_i \in \mathbb{R}^m, y_i \in \mathbb{R}$)에 대해, 트리 앙상블(tree ensemble) 모델(그림 1에 표시됨)은 출력을 예측하기 위해 $K$ 개의 가법 함수(additive functions)를 사용한다.

$$\hat{y}_i = \phi(x_i) = \sum_{k=1}^K f_k(x_i), \quad f_k \in \mathcal{F}, \tag{1}$$
- 데이터셋 D의 개별 인스턴스 $x_i$ 에 대해 트리 함수 $f_k$ 가 존재.  개별 인스턴스 $x_i$에 대한 예측값 $\hat y_i$ 은 트리함수의 합산으로 구해짐.

여기서 $\mathcal{F} = \{ f(x) = w_{q(x)} \} \left( q : \mathbb{R}^m \to T, w \in \mathbb{R}^T \right)$ 는 회귀 트리(regression trees)(CART로도 알려짐)의 공간이다. 
여기서 $q$ 는 예시를 해당하는 리프 인덱스(leaf index)에 매핑하는 각 트리의 구조를 나타낸다.
$T$ 는 트리의 리프 개수이다. 
각 $f_k$ 는 독립적인 트리 구조 $q$ 와 리프 가중치(leaf weights) $w$ 에 대응한다. 
의사결정 트리(decision trees)와 달리, 각 회귀 트리는 각 리프에 연속적인 점수를 포함하며, 우리는 $i$ 번째 리프의 점수를 나타내기 위해 $w_i$ 를 사용한다. 
주어진 예시에 대해, 우리는 그것을 리프들로 분류하기 위해 트리의 의사결정 규칙($q$ 에 의해 주어짐)을 사용할 것이며, 해당하는 리프들의 점수($w$ 에 의해 주어짐)를 모두 더하여 최종 예측을 계산할 것이다.

모델에 사용된 함수들의 집합을 학습하기 위해, 우리는 다음의 정규화된 목적 함수를 최소화한다.
- 이하 식은 전체 모델의 최종 목적 함수
	- 모든 학습이 완료된 후 최종 예측값 $\hat y_i$ 와 실제 값 $y_i$ 와 손실을 합산한 후, 정규화항을 더함.
- 이 식은 트리 앙상블 모델을 숫자 형태의 매개 변수가 아닌 함수 자체를 매개변수로 삼음. 
  따라서 기존 유클리드 공간 기반의 최적화 방식을 사용할 수 없음.
- 

$$\mathcal{L}(\phi) = \sum_i l(\hat{y}_i, y_i) + \sum_k \Omega(f_k)$$

$$\Omega(f) = \gamma T + \frac{1}{2} \lambda \| w \|^2 \tag{2}$$

여기서 $l$ 은 예측값 $\hat{y}_i$ 와 타깃 $y_i$ 사이의 차이를 측정하는 미분 가능한 볼록 손실 함수(convex loss function)이다. 

두 번째 항 $\Omega$ 는 모델(즉, 회귀 트리 함수)의 복잡도에 패널티를 부여한다. 
추가된 정규화(regularization) 항은 과적합(over-fitting)을 피하기 위해 최종 학습된 가중치를 부드럽게 만드는 데 도움을 준다. 
직관적으로, 정규화된 목적 함수는 단순하고 예측력이 높은 함수를 사용하는 모델을 선택하는 경향을 보일 것이다.
이와 유사한 정규화 기술이 정규화된 탐욕적 포레스트(Regularized greedy forest; RGF) [25] 모델에 사용된 바 있다. 
우리의 목적 함수와 그에 대응하는 학습 알고리즘은 RGF보다 단순하며 병렬화(parallelize)하기 더 쉽다. 
정규화 매개변수가 0으로 설정되면, 목적 함수는 전통적인 그래디언트 트리 부스팅으로 돌아간다.


### Q1. Tree Ensemble이 트리 함수를 합산해 구성되는 이유?
DNN이나 선형 회귀 모델은 가중치들을 gradient descent를 통해 한꺼번에 업데이트함.
하지만 Tree는 벡터가 아닌, 조건문들의 집합이므로 유클리드 공간의 최적화 방식을 사용할 수 없다
또한, Tree Ensemble에서 각각의 트리 함수들은 이전 트리가 틀린 오차를 학습해 값을 더해주는 형식.
논문에서는 CART(Classification and Regression Trees) 구조에 따라 Yes/No로 딱 분류되지 않고, 리프 노드에 가중치를 가짐.

Cor Q1. 전통적 유클리드 공간의 최적화 방식? 
Ex. Gradient Descent
대표적인 경사하강법을 사용할 수 없고, 가법적 학습 방식(Additive Learning Manner)를 사용

Cor Q2. leat node
Decision Tree 구조에서 가장 말단(최종 출력) 값
CART에서 리프노드는 연속된 실수 값을 갖고 이는 손실 함수 보정을 위한 가중치 함수가 된다.




## 2.2 Gradient Tree Boosting

식 (2)의 트리 앙상블 모델은 함수를 매개변수로 포함하므로 유클리드 공간에서의 전통적인 최적화 방법을 사용하여 최적화할 수 없다. 
대신, 모델은 가법적인 방식(additive manner)으로 학습된다. 
공식적으로, $\hat{y}_i^{(t)}$ 를 $t$ 번째 반복(iteration)에서 $i$ 번째 인스턴스의 예측값이라고 하면, 다음 목적 함수를 최소화하기 위해 $f_t$ 를 추가해야 한다.
- t번째 반복 학습 단계에서 목적 함수
- 위 식의 한계 극복을 위해 XGBoost는 트리를 하나씩 순차적으로 합산하여 학습함.
- 전체 트리를 한 번에 고려하는 대신, 이전 단계 t - 1까지 누적된 모델의 예측값을 고정 상수 취급하고, 현재 단계에서 $f_t$ 가 더해졌을 때 손실만 계산

$$\mathcal{L}^{(t)} = \sum_{i=1}^n l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t)$$

이는 식 (2)에 따라 모델을 가장 많이 개선하는 $f_t$ 를 탐욕적으로 추가함을 의미한다. 
일반적인 설정에서 목적 함수를 빠르게 최적화하기 위해 2차 근사(second-order approximation)를 사용할 수 있다 [12].

$$\mathcal{L}^{(t)} \approx \sum_{i=1}^n \left[ l\left(y_i, \hat{y}_i^{(t-1)}\right) + g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t)$$

여기서 $g_i = \partial_{\hat{y}^{(t-1)}} l\left(y_i, \hat{y}_i^{(t-1)}\right)$ 와 $h_i = \partial_{\hat{y}^{(t-1)}}^2 l\left(y_i, \hat{y}_i^{(t-1)}\right)$ 는 손실 함수에 대한 1차 및 2차 그래디언트 통계량(gradient statistics)이다. 
상수항을 제거하면 $t$ 단계에서 다음과 같은 단순화된 목적 함수를 얻을 수 있다.

$$\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t) \tag{3}$$

$I_j = \{i \mid q(x_i) = j\}$ 를 리프 $j$ 의 인스턴스 집합으로 정의하자. 
다음과 같이 $\Omega$ 를 전개하여 식 (3)을 다시 쓸 수 있다.
- 이때 트리 함수 $f_t(x_i) = w_j$ 이므로(리프 노드는 예측값에 가중치를 부여)
- 따라서 $w_j$ 를 대입하여 $w_j$ 로 항들을 묶을 수 있다.

$$\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \gamma T + \frac{1}{2} \lambda \sum_{j=1}^T w_j^2$$

$$= \sum_{j=1}^T \left[ \left( \sum_{i \in I_j} g_i \right) w_j + \frac{1}{2} \left( \sum_{i \in I_j} h_i + \lambda \right) w_j^2 \right] + \gamma T \tag{4}$$

$$\begin{aligned} \tilde{\mathcal{L}}^{(t)} = &\underbrace{\left[ \left( \sum_{i \in I_1} g_i \right) w_1 + \frac{1}{2} \left( \sum_{i \in I_1} h_i + \lambda \right) w_1^2 \right]}_{\text{1번째 리프 노드에 속한 데이터들의 손실 합}} \\ + &\underbrace{\left[ \left( \sum_{i \in I_2} g_i \right) w_2 + \frac{1}{2} \left( \sum_{i \in I_2} h_i + \lambda \right) w_2^2 \right]}_{\text{2번째 리프 노드에 속한 데이터들의 손실 합}} \\ + &\dots \\ + &\underbrace{\left[ \left( \sum_{i \in I_j} g_i \right) w_j + \frac{1}{2} \left( \sum_{i \in I_j} h_i + \lambda \right) w_j^2 \right]}_{\text{j번째 리프 노드에 속한 데이터들의 손실 합}} \\ + &\dots \\ + &\underbrace{\left[ \left( \sum_{i \in I_T} g_i \right) w_T + \frac{1}{2} \left( \sum_{i \in I_T} h_i + \lambda \right) w_T^2 \right]}_{\text{T번째 리프 노드에 속한 데이터들의 손실 합}} \\ + &\gamma T \end{aligned}$$




고정된 구조 $q(x)$ 에 대해, 리프 $j$ 의 최적 가중치 $w_j^*$ 는 다음과 같이 계산할 수 있으며,
- 최적의 가중치는 식(4)를 $w_j$ 에 대해 미분하여 0이 되는 지점을 말한다.
  즉, $l(w_i) = \left( \sum_{j \in I_T} g_i \right) w_T + \frac{1}{2} \left( \sum_{i \in I_T} h_i + \lambda \right) w_T^2$  에 대해 $\frac{df(w_i)}{dw_j} = 0$ 인 지점을 의미

$$w_j^* = - \frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda} \tag{5}$$
과정
1. $\frac{df(w_j)}{dw_j} = \frac{d}{dw_j} \left[ \left( \sum_{i \in I_j} g_i \right) w_j \right] + \frac{d}{dw_j} \left[ \frac{1}{2} \left( \sum_{i \in I_j} h_i + \lambda \right) w_j^2 \right]$
2. $\frac{df(w_j)}{dw_j} = \left( \sum_{i \in I_j} g_i \right) + 2 \cdot \frac{1}{2} \left( \sum_{i \in I_j} h_i + \lambda \right) w_j$ $= \left( \sum_{i \in I_j} g_i \right) + \left( \sum_{i \in I_j} h_i + \lambda \right) w_j$
3. $\left( \sum_{i \in I_j} g_i \right) + \left( \sum_{i \in I_j} h_i + \lambda \right) w_j = 0$
4. $\left( \sum_{i \in I_j} h_i + \lambda \right) w_j = -\left( \sum_{i \in I_j} g_i \right)$
5. 식 5번 도출



그에 대응하는 최적값은 다음과 같이 계산한다.

$$\tilde{\mathcal{L}}^{(t)}(q) = - \frac{1}{2} \sum_{j=1}^T \frac{\left( \sum_{i \in I_j} g_i \right)^2}{\sum_{i \in I_j} h_i + \lambda} + \gamma T \tag{6}$$

식 (6)은 트리 구조 $q$ 의 품질을 측정하는 점수 함수(scoring function)로 사용될 수 있다. 
이 점수는 더 광범위한 목적 함수에 대해 유도된다는 점을 제외하면, 의사결정 트리를 평가하기 위한 불순도(impurity) 점수와 같다. 그림 2는 이 점수가 어떻게 계산될 수 있는지 예시한다.

![[Pasted image 20260519112641.png]]
- 각 인스턴스(샘플)마다 1차, 2차 그레디언트를 가짐, 리프 노드를 $I_i$ 로 표현
- 트리 구조에 따라 샘플 분할이 끝난 후 리프노드에 모인 샘플들의 g, h를 합산.
	- Ex. age < 15 - No 노드에서 샘플 2, 3, 5만 모였으므로 $G_3 = g_2+g_3+g_5$ , $H_3 = h_2+h_3+h_5$ 로 계산
- 최종적으로 각 리프 노드마다 식(6)를 이용해 품질 점수를 구함. 
  이는 리프 노드가 속한 트리에서 모든 리프 노드에 대한 품질 점수를 의미
	- Ex. Obj는 age<15를 헤드 노드로 하여 하위 노드 3개가 속한 트리의 품질 점수를 의미



보통 가능한 모든 트리 구조 $q$ 를 열거하는 것은 불가능하다. 
대신 단일 리프에서 시작하여 트리에 가지를 반복적으로 추가하는 탐욕적 알고리즘(greedy algorithm)이 사용된다. 
분할(split) 후 $I_L$ 과 $I_R$ 을 각각 왼쪽과 오른쪽 노드의 인스턴스 집합이라고 가정하자. 
$I = I_L \cup I_R$ 이라고 하면, 분할 후의 손실 감소(loss reduction)는 다음과 같이 주어진다.
- 이때 $I_I$ 는 전체 노드, $\gamma$ 는 새 리프 노드 추가시 패널티
	- $\gamma = 0$, 새 리프를 추가할 때 패널티가 사라짐. 전통적인 그레디언트 트리 부스팅 알고리즘에 해당
	- $\gamma >0$, 값이 커질수록 패널티 비용이 커짐. 분할 기준이 점차 엄격해지므로, 가지치기를 많이 하여 단순화된 트리 형태를 띄게 됨
- 식 (7)은 왼쪽/오른쪽 노드 점수 합산을 전체 노드 점수로 빼서 오차를 본다.
	- L_split이 양수일 때 새 리프 노드를 만들 때 드는 패널티보다 노드 분할이 더 효과적이라는 뜻. 따라서 해당 분할 방법을 분할 후보군으로 선정
	- L_split이 음수일 때 리프 분할 방법이 효과적이지 못함을 의미. 따라서 해당 노드를 쪼개지 않고 리프 노드인채로 남겨둠. - Pruning 방법론

$$\mathcal{L}_{\text{split}} = \frac{1}{2} \left[ \frac{\left( \sum_{i \in I_L} g_i \right)^2}{\sum_{i \in I_L} h_i + \lambda} + \frac{\left( \sum_{i \in I_R} g_i \right)^2}{\sum_{i \in I_R} h_i + \lambda} - \frac{\left( \sum_{i \in I_I} g_i \right)^2}{\sum_{i \in I_I} h_i + \lambda} \right] - \gamma \tag{7}$$

이 공식은 실제 분할 후보(split candidates)들을 평가하기 위해 보통 사용된다.


### Q3. 그레디언트 통계량?
$$g_{i}=\frac{\partial l(y_{i},\hat{y}^{(t-1)})}{\partial \hat{y}^{(t-1)}} \quad,\quad h_{i}=\frac{\partial^2 l(y_{i},\hat{y}^{(t-1)})}{\partial (\hat{y}^{(t-1)})^2}$$
데이터 포인트가 현재 예측 모델에서 발생하는 오차에 대한 1차 미분값(Gradient)와 2차 미분값(Hessian)






## 2.3 Shrinkage and Column Subsampling

2.1절에서 언급된 정규화된 목적 함수 외에도, 과적합을 더 방지하기 위해 두 가지 추가적인 기술이 사용된다. 
첫 번째 기술은 Friedman [11]에 의해 도입된 수축(shrinkage)이다. 
수축(shrinkage)은 트리 부스팅의 각 단계가 끝난 후 새로 추가된 가중치를 인자 $\eta$ 만큼 축소한다. 
확률적 최적화에서의 학습률(learning rate)과 유사하게, 수축(shrinkage)은 각 개별 트리의 영향을 줄이고 미래의 트리들이 모델을 개선할 수 있는 여지를 남겨둔다. 
두 번째 기술은 열(특징) 하위 샘플링(column subsampling)이다. 
이 기술은 RandomForest [4, 13]에서 사용된다. 이것은 그래디언트 부스팅을 위한 상용 소프트웨어인 TreeNet 4에 구현되어 있으나, 기존의 오픈 소스 패키지에는 구현되어 있지 않다. 사용자 피드백에 따르면, 열 하위 샘플링(column subsampling)을 사용하는 것은 (역시 지원되는) 전통적인 행 하위 샘플링보다 과적합을 훨씬 더 방지한다. 열 하위 샘플링(column subsampling)의 사용은 또한 나중에 설명할 병렬 알고리즘의 계산 속도를 높인다.

---

**Algorithm 1: Exact Greedy Algorithm for Split Finding**

**Input:** $I$, instance set of current node

**Input:** $d$, feature dimension

$\text{gain} \leftarrow 0$

$G \leftarrow \sum_{i \in I} g_i, H \leftarrow \sum_{i \in I} h_i$

**for** $k = 1$ to $m$ **do**

    $G_L \leftarrow 0, H_L \leftarrow 0$

    for $j$ in $\text{sorted}(I, \text{ by } x_{jk})$ do

        $G_L \leftarrow G_L + g_j, H_L \leftarrow H_L + h_j$

        $G_R \leftarrow G - G_L, H_R \leftarrow H - H_L$

        $\text{score} \leftarrow \max\left(\text{score}, \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}\right)$

    **end**

**end**

**Output:** Split with max score

![[Pasted image 20260519141329.png]]
1. 알고리즘 변수

- **$I$ (Instance set):** 현재 노드에 속해 있는 데이터 샘플들의 인덱스 집합입니다.
- **$g_i, h_i$ (Gradient statistics):** 각 데이터 샘플 $i$가 가진 손실 함수의 1차 미분값($g_i$, Gradient)과 2차 미분값($h_i$, Hessian)입니다.
- **$G, H$:** 현재 노드에 속한 모든 샘플의 $g_i$ 합과 $h_i$ 합입니다. 분할하기 전 전체의 상태를 나타냅니다.
- **$\lambda$ (Lambda):** XGBoost의 L2 정규화(Regularization) 하이퍼파라미터입니다. 모델이 과적합(Overfitting)되지 않도록 제어하는 역할을 합니다.

---


2. 단계별 작동 원리 (Step-by-Step)

**Step 1: 초기화**
현재 노드의 전체 그라디언트 총합($G$)과 헤시안 총합($H$)을 먼저 계산해 둡니다. 
최적의 이득값(`gain`, 논문 내부 스코어)은 0으로 시작합니다.

**Step 2: 특징(Feature) 루프 (겉루프)**
데이터가 가진 모든 특징 $k = 1$부터 $m$까지 하나씩 순회합니다. 
(예: '나이', '소득', '자산' 등의 컬럼을 하나씩 확인)

**Step 3: 정렬(Sorting) 및 스캔 (속루프)**
현재 조사하고 있는 특징 $k$의 값을 기준으로, 노드 안의 데이터($I$)를 **오름차순으로 정렬**합니다.
- 데이터를 정렬해 두면, 왼쪽부터 오른쪽으로 한 칸씩 이동하면서 분할점을 잡을 때 효율적으로 통계량 누적 가능

 **Step 4: 좌우 분할 통계량 업데이트**
정렬된 데이터를 왼쪽에서부터 한 샘플씩($j$) 읽어 나가면서 분할선을 이동합니다.
- **$G_L, H_L$:** 분할선 기준 **왼쪽** 자식 노드로 들어갈 샘플들의 통계량 누적합입니다.
- **$G_R, H_R$:** 전체 합에서 왼쪽 합을 뺀 값($G - G_L, H - H_L$)으로, **오른쪽** 자식 노드로 들어갈 샘플들의 통계량입니다.

 **Step 5: 스코어(Score) 계산 및 최댓값 갱신**
각 분할점 후보마다 아래의 수식을 통해 분할 후의 품질 점수(Gain)를 계산합니다.
$$\text{score} = \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}$$
- **의미:** $\left[\text{왼쪽 노드의 점수}\right] + \left[\text{오른쪽 노드의 점수}\right] - \left[\text{분할 전 부모 노드의 점수}\right]$를 뜻합니다. 이 값이 클수록 분할 후 예측 오차가 크게 감소한다는 뜻입니다.
- 알고리즘은 전체를 돌며 이 스코어가 가장 높은(max) 지점의 특징과 분할 기준값을 기억합니다.


---

**Algorithm 2: Approximate Algorithm for Split Finding**

// step 1. 분할 후보점(수평선) 추천
// 각 특징별로 데이터 분포를 확인해 데이터를 균등하게 나누는 대표 후보 지점 S_k를 제안
// age 컬럼이 100만개일 때, 모든 데이터가 아닌 10대, 30대 등등 대표 데이터만 지정
**for** $k = 1$ to $m$ **do**

    Propose $S_k = \{s_{k1}, s_{k2}, \dots s_{kl}\}$ by percentiles on feature $k$.

    Proposal can be done per tree (global), or per split(local).

**end**

// step 2. Bucket 별로 통계량 합산
// 앞서 지정한 후보 경계선을 기준으로 하여 여러 버킷으로 채워 넣음
**for** $k = 1$ to $m$ **do**

    $G_{kv} \leftarrow \sum_{j \in \{j \mid s_{k,v} \ge x_{jk} > s_{k,v-1}\}} g_j$

    $H_{kv} \leftarrow \sum_{j \in \{j \mid s_{k,v} \ge x_{jk} > s_{k,v-1}\}} h_j$

// step 3. 후보 지점 중 최적 스코어 탐색
**end**

Follow same step as in previous section to find max score only among proposed splits.


**1. 주요 작동 단계**
- **후보 분할점 제안:** 먼저 데이터 특성(Feature) 분포의 백분위수(percentiles)를 기준으로 특정 개수의 후보 분할점(Sk​)들을 제안합니다. 분할점들이 데이터 상에 고르게 분포하도록 만들기 위해 각 데이터 포인트가 가진 2차 그래디언트(hi​)를 가중치로 취급하며, 이를 효율적으로 처리하기 위해 XGBoost만의 독자적인 **가중 분위수 스케치(Weighted Quantile Sketch)** 알고리즘을 사용합니다.
- **데이터 버킷화 및 통계량 집계:** 연속적인 특성값들을 앞서 제안된 후보 지점들을 경계선 삼아 여러 버킷(bucket)에 나누어 담습니다. 그런 다음 각 버킷 단위로 그 안에 속한 데이터들의 1차 그래디언트(gi​)와 2차 그래디언트(hi​)를 합산하여 버킷의 누적 통계량(Gkv​,Hkv​)을 계산합니다.
- **최적의 분할 탐색:** 이전 대화에서 다룬 분할 평가 공식(식 7)을 사용하되, 수많은 개별 데이터 지점이 아닌 **미리 집계된 소수의 버킷(후보 지점)들 사이에서만 점수를 계산하여 가장 손실 감소분이 큰 최적의 분할점을 찾습니다**.

**2. 두 가지 제안 방식 (Global vs Local)** 후보 분할점을 제안하는 시점에 따라 두 가지 변형(Variants)으로 나뉘며, 사용자는 필요에 따라 이를 자유롭게 선택할 수 있습니다.

- **전역 제안 (Global variant):** 트리 학습의 가장 초기 단계에서 모든 후보 분할점을 단 한 번만 제안하고, 트리가 깊어지더라도 동일한 후보군을 분할 탐색에 계속 재사용합니다. 제안 단계를 반복할 필요가 없다는 장점이 있지만, 노드가 쪼개진 후 후보군이 세밀하게 갱신되지 않으므로 정확도를 유지하려면 처음부터 상대적으로 훨씬 많은 수의 후보 지점을 만들어 두어야 합니다.
- **지역 제안 (Local variant):** 매번 노드를 분할한 이후에, 새롭게 생성된 노드에 할당된 데이터들만을 바탕으로 후보 분할점을 다시 제안(re-propose)합니다. 매번 백분위수를 다시 구해야 하지만, 트리가 깊어질수록 해당 데이터 분포에 맞게 후보군이 정교하게 다듬어지기 때문에 전역 제안 방식보다 훨씬 적은 수의 후보(버킷)만으로도 '정확한 탐욕 알고리즘'과 맞먹는 높은 정확도를 달성할 수 있습니다.




# 3. SPLIT FINDING ALGORITHMS

## 3.1 Basic Exact Greedy Algorithm

트리 학습에서 핵심 문제 중 하나는 식 (7)에 의해 표시된 최적의 분할(split)을 찾는 것이다. 
이를 위해, 분할 탐색(split finding) 알고리즘은 모든 특징(feature)에 대해 가능한 모든 분할을 열거한다. 
우리는 이것을 완전 탐색 탐욕 알고리즘(exact greedy algorithm)이라고 부른다. 
scikit-learn [20], R의 gbm [21] 및 XGBoost의 단일 머신 버전을 포함한 대부분의 기존 단일 머신 트리 부스팅 구현은 완전 탐색 탐욕 알고리즘을 지원한다. 완전 탐색 탐욕 알고리즘은 알고리즘 1(Alg. 1)에 나와 있다. 연속형 특징에 대해 가능한 모든 분할을 열거하는 것은 계산 집약적이다. 이를 효율적으로 수행하기 위해, 알고리즘은 먼저 특징값에 따라 데이터를 정렬해야 하며, 식 (7)의 구조 점수를 위한 그래디언트 통계량을 누적하기 위해 정렬된 순서대로 데이터를 방문해야 한다.

## 3.2 Approximate Algorithm

![[XGBoost Scalable Tree Boosting System_Fig3.png]]

완전 탐색 탐욕 알고리즘(exact greedy algorithm)은 탐욕적으로 가능한 모든 분할 지점을 열거하기 때문에 매우 강력하다. 
그러나 데이터가 메모리에 완전히 들어가지 않을 때는 이를 효율적으로 수행하는 것이 불가능하다. 동일한 문제가 분산 환경(distributed setting)에서도 발생한다. 
이 두 가지 환경에서 효과적인 그래디언트 트리 부스팅을 지원하기 위해, 대략적인 알고리즘(approximate algorithm)이 필요하다.

우리는 과거 문헌들 [17, 2, 22]에서 제안된 아이디어들과 유사한 대략적인 프레임워크를 알고리즘 2에 요약한다. 요약하자면, 알고리즘은 먼저 특징 분포의 백분위수(percentiles)에 따라 후보 분할 지점들을 제안한다(구체적인 기준은 3.3절에서 제공될 것이다). 그런 다음 알고리즘은 연속형 특징들을 이 후보 지점들에 의해 분할된 버킷(buckets)들로 매핑하고, 통계량을 집계하며, 집계된 통계량을 기반으로 제안된 후보들 중에서 최적의 솔루션을 찾는다.

후보 제안이 제공되는 시점에 따라 이 알고리즘에는 두 가지 변형이 있다. 
글로벌 변형(global variant)은 트리 구조 생성의 초기 단계 동안 모든 후보 분할을 제안하고, 모든 레벨에서의 분할 탐색에 동일한 제안을 사용한다. 
로컬 변형(local variant)은 각 분할이 일어난 후에 후보를 다시 제안한다. 
글로벌 방법은 로컬 방법보다 적은 제안 단계를 필요로 한다. 
그러나 대개 글로벌 제안에서는 각 분할 후에 후보들이 정제되지 않기 때문에 더 많은 후보 지점들이 필요하다. 로컬 제안은 분할 후에 후보들을 정제하므로, 잠재적으로 더 깊은 트리에 더 적합할 수 있다. 힉스 보손(Higgs boson) 데이터셋에 대한 서로 다른 알고리즘들의 비교가 그림 3에 주어져 있다. 우리는 로컬 제안이 실제로 더 적은 후보들을 필요로 한다는 것을 발견했다. 글로벌 제안도 충분한 후보가 주어지면 로컬 제안만큼 정확해질 수 있다.

분산 트리 학습을 위한 기존의 대부분의 대략적인 알고리즘들 또한 이 프레임워크를 따른다. 
특히, 그래디언트 통계량의 대략적인 히스토그램(histograms)을 직접 구축하는 것도 가능하다 [22]. 
분위수(quantile) 대신 다른 변형된 비닝(binning) 전략들을 사용하는 것도 가능하다 [17]. 
분위수 전략은 분산 처리와 재계산이 가능하다는 이점이 있으며, 이에 대해서는 다음 하위 섹션에서 자세히 다룰 것이다. 그림 3으로부터, 우리는 합리적인 근사 수준이 주어지면 분위수 전략이 완전 탐색 탐욕 알고리즘과 동일한 정확도를 얻을 수 있다는 것도 발견했다.

우리의 시스템은 단일 머신 환경을 위한 완전 탐색 탐욕 알고리즘뿐만 아니라, 모든 환경을 위해 로컬 및 글로벌 제안 방법을 모두 갖춘 대략적인 알고리즘을 효율적으로 지원한다. 사용자들은 자신들의 필요에 따라 이 방법들 사이에서 자유롭게 선택할 수 있다.


![[XGBoost Scalable Tree Boosting System_Fig4.png]]


## 3.3 Weighted Quantile Sketch

대략적인 알고리즘에서 중요한 단계 중 하나는 후보 분할 지점을 제안하는 것이다. 보통 후보들이 데이터에 균등하게 분포하도록 만들기 위해 특징의 백분위수가 사용된다. 공식적으로, 다중집합(multi-set) $D_k = \{(x_{1k}, h_1), (x_{2k}, h_2), \dots, (x_{nk}, h_n)\}$ 가 각 학습 인스턴스의 $k$ 번째 특징값과 2차 그래디언트 통계량을 나타낸다고 하자. 우리는 다음과 같이 순위 함수(rank functions) $r_k : \mathbb{R} \to [0, + \infty)$ 를 정의할 수 있다.

$$r_k(z) = \frac{1}{\sum_{(x, h) \in D_k} h} \sum_{(x, h) \in D_k, x < z} h, \tag{8}$$

이는 $k$ 번째 특징값이 $z$ 보다 작은 인스턴스의 비율을 나타낸다. 
목표는 다음을 만족하는 후보 분할 지점 $\{s_{k1}, s_{k2}, \dots, s_{kl}\}$ 을 찾는 것이다.

$$|r_k(s_{k,j}) - r_k(s_{k,j+1})| < \epsilon, \quad s_{k1} = \min_i x_{ik}, \quad s_{kl} = \max_i x_{ik}. \tag{9}$$

여기서 $\epsilon$ 은 근사 인자이다. 직관적으로, 이는 대략 $1/\epsilon$ 개의 후보 지점이 있음을 의미한다. 여기서 각 데이터 지점은 $h_i$ 에 의해 가중치가 부여된다. $h_i$ 가 왜 가중치를 나타내는지 알아보기 위해, 식 (3)을 다음과 같이 다시 쓸 수 있다.

$$\sum_{i=1}^n \frac{1}{2} h_i (f_t(x_i) - g_i / h_i)^2 + \Omega(f_t) + \text{constant},$$

이것은 레이블이 $g_i/h_i$ 이고 가중치가 $h_i$ 인 가중 제곱 손실(weighted squared loss)과 정확히 일치한다. 대규모 데이터셋의 경우, 이 기준을 만족하는 후보 분할을 찾는 것은 간단하지 않다. 모든 인스턴스가 동일한 가중치를 가질 때는 분위수 스케치(quantile sketch) [14, 24]라는 기존 알고리즘이 이 문제를 해결한다. 그러나 가중치 데이터셋에 대한 기존의 분위수 스케치는 존재하지 않는다. 따라서 대부분의 기존 대략적인 알고리즘은 실패 확률이 있는 데이터의 무작위 하위 집합에 대한 정렬에 의존하거나 이론적 보장이 없는 휴리스틱에 의존했다.

이 문제를 해결하기 위해, 우리는 증명 가능한 이론적 보장과 함께 가중치 데이터를 처리할 수 있는 새로운 분산 가중 분위수 스케치(weighted quantile sketch) 알고리즘을 도입했다. 전반적인 아이디어는 병합(merge) 및 가지치기(prune) 연산을 지원하는 데이터 구조를 제안하는 것이며, 각 연산은 특정 정확도 수준을 유지하는 것으로 입증되었다. 알고리즘에 대한 자세한 설명과 증명은 부록에 제공된다.


## 3.4 Sparsity-aware Split Finding

많은 실제 문제에서 입력 $x$ 가 희소한(sparse) 것은 매우 흔한 일이다. 
희소성에는 다음과 같은 여러 가지 가능한 원인이 있다: 1) 데이터에 결측값(missing values)의 존재; 2) 통계량에 빈번한 0 항목; 그리고, 3) 원핫 인코딩(one-hot encoding)과 같은 특징 엔지니어링(feature engineering)의 결과물. 
알고리즘이 데이터의 희소성 패턴(sparsity pattern)을 인식하도록 만드는 것이 중요하다. 이를 위해, 우리는 그림 4에 표시된 것처럼 각 트리 노드에 기본 방향(default direction)을 추가할 것을 제안한다. 희소 행렬(sparse matrix) $x$ 에서 값이 결측된 경우, 해당 인스턴스는 기본 방향으로 분류된다. 여기에는 두 가지 선택지가 있다.

---

**Algorithm 3: Sparsity-aware Split Finding**

**Input:** $I$, instance set of current node

**Input:** $I_k = \{i \in I \mid x_{ik} \neq \text{missing}\}$

**Input:** $d$, feature dimension

대략적인 설정(approximate setting)에도 적용 가능하며, 결측되지 않은 항목의 통계량만 버킷(buckets)으로 수집함

$\text{gain} \leftarrow 0$

$G \leftarrow \sum_{i \in I} g_i, H \leftarrow \sum_{i \in I} h_i$

**for** $k = 1$ to $m$ **do**

    // 결측값이 오른쪽으로 가는 경우를 열거

    $G_L \leftarrow 0, H_L \leftarrow 0$

    **for** $j$ in $\text{sorted}(I_k, \text{ascent order by } x_{jk})$ **do**

        $G_L \leftarrow G_L + g_j, H_L \leftarrow H_L + h_j$

        $G_R \leftarrow G - G_L, H_R \leftarrow H - H_L$

        $\text{score} \leftarrow \max\left(\text{score}, \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}\right)$

    **end**

    // 결측값이 왼쪽으로 가는 경우를 열거

    $G_R \leftarrow 0, H_R \leftarrow 0$

    **for** $j$ in $\text{sorted}(I_k, \text{descent order by } x_{jk})$ **do**

        $G_R \leftarrow G_R + g_j, H_R \leftarrow H_R + h_j$

        $G_L \leftarrow G - $G_R$, H_L \leftarrow H - H_R$

        $\text{score} \leftarrow \max\left(\text{score}, \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}\right)$

    **end**

**end**

**Output:** Split and default directions with max gain

**1. 기본 방향(Default Direction) 도입** 알고리즘은 트리의 각 분할 노드마다 데이터를 보낼 **'기본 방향'을 추가로 학습**합니다. 만약 새로운 데이터가 특정 분할 기준에 필요한 특성(Feature) 값을 가지고 있지 않다면(즉, 결측치라면), 해당 데이터는 트리에서 길을 잃지 않고 미리 정해진 이 기본 방향(왼쪽 또는 오른쪽)으로 자동 분류됩니다.

**2. 결측치를 제외한 효율적인 탐색 과정 (Algorithm 3)** 최적의 분할점과 결측치가 가야 할 최적의 기본 방향을 찾기 위해, 알고리즘은 무작정 모든 데이터를 확인하는 대신 **해당 특성값이 실제로 존재하는(결측치가 아닌) 데이터 항목(**Ik​**)들만 방문하여 평가**합니다. 구체적으로 다음 두 가지 시나리오를 각각 시뮬레이션하여 점수(이전 대화에서 다룬 '손실 감소분', 식 7)를 비교합니다.

- **결측치를 모두 오른쪽으로 보낼 때:** 특성값이 존재하는 데이터들을 오름차순으로 정렬한 뒤 순차적으로 스캔하면서 분할 점수를 계산합니다.
- **결측치를 모두 왼쪽으로 보낼 때:** 특성값이 존재하는 데이터들을 내림차순으로 정렬한 뒤 스캔하면서 분할 점수를 계산합니다.

결과적으로 두 시나리오를 통해 계산된 모든 경우의 수 중 **점수(Gain)가 가장 높게 산출되는 지점을 최적의 분할 지점으로 삼고, 그때 결측치를 보냈던 방향을 해당 노드의 '최종 기본 방향'으로 선택**하게 됩니다


![[XGBoost Scalable Tree Boosting System_Fig6.png]]![[XGBoost Scalable Tree Boosting System_Fig5.png]]

각 분기(branch)에서 기본 방향(default direction)의 최적 방향은 데이터로부터 학습된다. 
알고리즘은 알고리즘 3(Alg. 3)에 나와 있다. 
핵심적인 개선 사항은 결측되지 않은 항목(non-missing entries) $I_k$ 만 방문한다는 점이다. 
제시된 알고리즘은 데이터의 부재(non-presence)를 결측값(missing value)으로 취급하고, 이를 처리하기 위한 최적의 방향을 학습한다. 비존재가 사용자가 지정한 특정 값에 대응하는 경우에도 열거 과정을 일관된 솔루션으로만 제한함으로써 동일한 알고리즘을 적용할 수 있다.

우리가 알고 있는 바로는, 기존의 대부분의 트리 학습 알고리즘은 조밀한 데이터(dense data)에 대해서만 최적화되어 있거나, 범주형 인코딩(categorical encoding)과 같은 제한된 케이스를 처리하기 위해 구체적인 절차를 필요로 한다. XGBoost는 모든 희소성 패턴(sparsity patterns)을 통일된 방식으로 처리한다. 더 중요하게는, 우리의 방법은 이러한 희소성(sparsity)을 활용하여 계산 복잡도를 입력 내 결측되지 않은 항목의 수에 선형적이 되도록 만든다. 그림 5는 Allstate-10K 데이터셋(데이터셋에 대한 설명은 6절에 제공됨)에서 희소성 인식(sparsity aware) 알고리즘과 나이브(naive) 구현을 비교하여 보여준다. 우리는 희소성 인식 알고리즘이 나이브 버전에 비해 50배 더 빠르게 실행된다는 것을 확인했다. 이는 희소성 인식 알고리즘의 중요성을 입증한다.



# 4. SYSTEM DESIGN

## 4.1 Column Block for Parallel Learning

트리 학습에서 가장 시간이 많이 소요되는 부분은 데이터를 정렬된 순서로 배치하는 것이다. 정렬 비용을 줄이기 위해, 우리는 데이터를 블록(block)이라고 부르는 인메모리(in-memory) 단위로 저장할 것을 제안한다. 각 블록의 데이터는 압축된 열(compressed column; CSC) 형식으로 저장되며, 각 열은 해당 특징값에 의해 정렬된다. 이 입력 데이터 레이아웃은 학습 전에 한 번만 계산하면 되며, 이후 반복에서 재사용될 수 있다.

완전 탐색 탐욕 알고리즘(exact greedy algorithm)에서, 우리는 전체 데이터셋을 단일 블록에 저장하고 미리 정렬된 항목들을 선형적으로 스캔하여 분할 탐색 알고리즘을 실행한다. 우리는 모든 리프의 분할 탐색을 집단적으로 수행하므로, 블록을 한 번 스캔하면 모든 리프 분기 내의 분할 후보들에 대한 통계량을 수집할 수 있다. 그림 6은 데이터셋을 이 형식으로 변환하고 블록 구조를 사용하여 최적의 분할을 찾는 방법을 보여준다.

블록 구조는 대략적인 알고리즘(approximate algorithms)을 사용할 때도 도움이 된다. 이 경우 여러 블록을 사용할 수 있으며, 각 블록은 데이터셋의 행 하위 집합에 대응한다. 서로 다른 블록들은 머신 간에 분산되거나, 외부 메모리(out-of-core) 설정에서 디스크에 저장될 수 있다. 정렬된 구조를 사용하면, 분위수 탐색 단계는 정렬된 열에 대한 선형 스캔이 된다. 이는 각 분기에서 후보가 빈번하게 생성되는 로컬 제안(local proposal) 알고리즘에 특히 가치 있다. 히스토그램 집계에서의 이진 탐색 또한 선형 시간 병합 스타일 알고리즘이 된다.

각 열에 대한 통계량을 수집하는 것은 병렬화될 수 있으며, 이는 우리에게 분할 탐색을 위한 병렬 알고리즘을 제공한다. 중요한 것은, 블록 내에서 열의 하위 집합을 선택하기 쉽기 때문에 열 블록 구조가 열 하위 샘플링(column subsampling)도 지원한다는 점이다.
![[XGBoost Scalable Tree Boosting System_Fig7.png]]

![[XGBoost Scalable Tree Boosting System_Fig8.png]]

![[XGBoost Scalable Tree Boosting System_Fig9.png]]


### 시간 복잡도 분석 (Time Complexity Analysis)

트리의 최대 깊이를 $d$ 라 하고, 전체 트리의 개수를 $K$ 라고 하자. 완전 탐색 탐욕 알고리즘(exact greedy algorithm)의 경우, 기존의 희소성 인식(sparsity-aware) 알고리즘의 시간 복잡도는 $O(K d \|x\|_0 \log n)$ 이다. 여기서 $\|x\|_0$ 은 학습 데이터에서 결측되지 않은 항목(non-missing entries)의 수를 나타낸다. 반면, 블록 구조를 적용한 트리 부스팅의 비용은 오직 $O(K d \|x\|_0 + \|x\|_0 \log n)$ 만큼만 든다. 여기서 $O(\|x\|_0 \log n)$ 은 분할 상환(amortized)될 수 있는 1회성 전처리(preprocessing) 비용이다. 이 분석은 블록 구조가 추가적인 $\log n$ 인자를 절약하는 데 도움이 된다는 것을 보여주며, 이는 $n$ 이 클 때 매우 유의미하다.

대략적인 알고리즘(approximate algorithm)의 경우, 이진 탐색을 사용하는 기존 알고리즘의 시간 복잡도는 $O(K d \|x\|_0 \log q)$ 이다. 여기서 $q$ 는 데이터셋 내의 제안 후보(proposal candidates)의 수이다. $q$ 는 보통 32에서 100 사이이지만, 로그 인자는 여전히 오버헤드(overhead)를 유발한다. 블록 구조를 사용하면 이 시간을 $O(K d \|x\|_0 + \|x\|_0 \log B)$ 로 줄일 수 있으며, 여기서 $B$ 는 각 블록의 최대 행 수이다. 이 역시 계산에서 추가적인 $\log q$ 인자를 절약할 수 있다.


## 4.2 Cache-aware Access

제안된 블록 구조가 분할 탐색의 계산 복잡도를 최적화하는 데 도움이 되지만, 새로운 알고리즘은 특징 순서대로 이러한 값들에 접근하기 때문에 행 인덱스(row index)에 의한 그래디언트 통계량의 간접적인 페치(indirect fetches)를 필요로 한다. 이는 비연속적인 메모리 접근(non-continuous memory access)이다. 분할 열거의 나이브(naive) 구현은 누적 연산과 비연속적 메모리 페치 연산 사이에 즉각적인 읽기/쓰기 의존성(read/write dependency)을 유발한다(그림 8 참조). 이는 그래디언트 통계량이 CPU 캐시에 들어가지 않고 캐시 미스(cache miss)가 발생할 때 분할 탐색을 느리게 만든다.

완전 탐색 탐욕 알고리즘의 경우, 우리는 캐시 인식 프리페칭(cache-aware prefetching) 알고리즘을 통해 이 문제를 완화할 수 있다. 구체적으로, 우리는 각 스레드(thread)에 내부 버퍼(internal buffer)를 할당하고, 그래디언트 통계량을 그곳으로 페치한 다음, 미니 배치(mini-batch) 방식으로 누적을 수행한다. 이러한 프리페칭은 직접적인 읽기/쓰기 의존성을 더 긴 의존성으로 바꾸고, 행의 수가 클 때 런타임 오버헤드를 줄이는 데 도움이 된다. 그림 7은 Higgs와 Allstate 데이터셋에서 캐시 인식 대 비캐시 인식 알고리즘의 비교를 보여준다. 우리는 데이터셋이 클 때 완전 탐색 탐욕 알고리즘의 캐시 인식 구현이 나이브 버전에 비해 두 배 빠르게 실행됨을 발견했다.

대략적인 알고리즘(approximate algorithms)의 경우, 우리는 올바른 블록 크기(block size)를 선택함으로써 이 문제를 해결한다. 우리는 블록 크기를 블록에 포함된 최대 예시 수로 정의하는데, 이는 그래디언트 통계량의 캐시 저장 비용을 반영하기 때문이다. 너무 작은 블록 크기를 선택하면 각 스레드(thread)에 대한 작업량이 작아져 비효율적인 병렬화로 이어진다. 반면, 너무 큰 블록은 그래디언트 통계량이 CPU 캐시에 들어가지 않기 때문에 캐시 미스(cache miss)를 유발한다. 좋은 블록 크기 선택은 이 두 가지 요인의 균형을 맞춘다. 우리는 두 개의 데이터셋에서 다양한 블록 크기 선택을 비교했다. 그 결과는 그림 9에 나와 있다. 이 결과는 우리의 논의를 검증하며, 블록당 $2^{16}$ 개의 예시를 선택하는 것이 캐시 특성과 병렬화의 균형을 맞춘다는 것을 보여준다.


## 4.3 Blocks for Out-of-core Computation

우리 시스템의 한 가지 목표는 머신의 자원을 완전히 활용하여 확장 가능한 학습을 달성하는 것이다. 프로세서와 메모리 외에도, 메인 메모리에 들어가지 않는 데이터를 처리하기 위해 디스크 공간을 활용하는 것이 중요하다. 외부 메모리(out-of-core) 컴퓨팅을 가능하게 하기 위해, 우리는 데이터를 여러 블록으로 나누고 각 블록을 디스크에 저장한다. 계산 과정에서, 독립적인 스레드를 사용하여 블록을 메인 메모리 버퍼로 프리페치(pre-fetch)함으로써 계산이 디스크 읽기와 동시에 일어날 수 있도록 하는 것이 중요하다. 그러나 디스크 읽기가 계산 시간의 대부분을 차지하기 때문에 이것이 문제를 완전히 해결하지는 못한다. 오버헤드를 줄이고 디스크 I/O의 처리량(throughput)을 높이는 것이 중요하다. 우리는 외부 메모리 컴퓨팅을 개선하기 위해 주로 두 가지 기술을 사용한다.

**Block Compression** 우리가 사용하는 첫 번째 기술은 블록 압축(block compression)이다. 블록은 열별로 압축되며, 메인 메모리로 로드될 때 독립적인 스레드에 의해 즉석에서 압축이 해제된다. 이는 압축 해제에서의 일부 계산을 디스크 읽기 비용과 트레이드오프(trade-off)하는 데 도움이 된다. 우리는 특징값들을 압축하기 위해 범용 압축 알고리즘을 사용한다. 행 인덱스의 경우, 블록의 시작 인덱스로 행 인덱스를 빼고 각 오프셋(offset)을 저장하기 위해 16비트 정수를 사용한다. 이는 블록당 $2^{16}$ 개의 예시를 필요로 하며, 이는 좋은 설정임이 확인되었다. 우리가 테스트한 대부분의 데이터셋에서, 우리는 대략 26%에서 29%의 압축률을 달성했다.

**Block Sharding** 두 번째 기술은 데이터를 대안적인 방식으로 여러 디스크에 샤딩(sharding)하는 것이다. 각 디스크에 프리페처(pre-fetcher) 스레드가 할당되어 인메모리 버퍼로 데이터를 페치한다. 그런 다음 학습 스레드가 각 버퍼로부터 대안적으로 데이터를 읽는다. 이는 여러 디스크를 사용할 수 있을 때 디스크 읽기의 처리량(throughput)을 높이는 데 도움이 된다.


# 5. RELATED WORKS

우리의 시스템은 함수 공간(functional space)에서 가법적 최적화(additive optimization)를 수행하는 그래디언트 부스팅(gradient boosting) [10]을 구현한다. 그래디언트 트리 부스팅은 분류 [12], 랭킹 학습(learning to rank) [5], 구조화된 예측(structured prediction) [8]뿐만 아니라 다른 분야에서도 성공적으로 사용되어 왔다. XGBoost는 과적합을 방지하기 위해 정규화된 모델을 결합한다. 이는 정규화된 탐욕적 포레스트(regularized greedy forest) [25]에 대한 이전 연구와 유사하지만, 병렬화를 위해 목적 함수와 알고리즘을 단순화한다. 열 샘플링(Column sampling)은 랜덤 포레스트(RandomForest) [4]에서 차용한 단순하지만 효과적인 기술이다. 희소성 인식 학습(sparsity-aware learning)은 선형 모델 [9]과 같은 다른 유형의 모델에서 필수적이지만, 트리 학습에 관한 연구 중 이 주제를 원칙적인 방식으로 고려한 것은 거의 없다. 본 논문에서 제안된 알고리즘은 모든 종류의 희소성 패턴을 처리하는 최초의 통합된 접근 방식이다. 트리 학습을 병렬화하는 것에 대한 몇 가지 기존 연구들이 존재한다 [22, 19]. 이러한 알고리즘의 대부분은 본 논문에서 설명한 대략적인 프레임워크(approximate framework)에 속한다. 특히, 데이터를 열별로 분할하고 [23] 완전 탐색 탐욕 알고리즘을 적용하는 것도 가능하다. 이는 우리의 프레임워크에서도 지원되며, 캐시 인식 프리페칭(cache-aware prefetching)과 같은 기술이 이러한 유형의 알고리즘에 이점을 주기 위해 사용될 수 있다. 기존 연구의 대부분은 병렬화의 알고리즘적 측면에 초점을 맞추고 있는 반면, 우리의 연구는 아직 탐구되지 않은 두 가지 시스템 방향인 외부 메모리 컴퓨팅(out-of-core computation)과 캐시 인식 학습(cache-aware learning)을 개선한다. 이는 시스템과 알고리즘이 어떻게 공동으로 최적화될 수 있는지에 대한 통찰력을 제공하며, 매우 제한된 컴퓨팅 자원으로 대규모 문제를 처리할 수 있는 엔드투엔드(end-to-end) 시스템을 제공한다. 우리는 또한 표 1에서 우리의 시스템과 기존 오픈소스 구현 간의 비교를 요약한다.

분위수 요약(가중치 제외)은 데이터베이스 커뮤니티에서 고전적인 문제이다 [14, 24]. 그러나 대략적인 트리 부스팅 알고리즘은 가중치가 부여된 데이터에서 분위수를 찾는 더 일반적인 문제를 드러낸다. 우리가 알고 있는 바로는, 본 논문에서 제안된 가중 분위수 스케치(weighted quantile sketch)는 이 문제를 해결하는 최초의 방법이다. 가중 분위수 요약은 트리 학습에만 국한되지 않으며 향후 데이터 과학 및 기계 학습의 다른 애플리케이션에도 이점을 줄 수 있다.


# 6. END TO END EVALUATIONS

## 6.1 System Implementation

우리는 XGBoost를 오픈 소스 패키지로 구현했다. 이 패키지는 이식성이 뛰어나고 재사용이 가능하다. 이것은 사용자 정의 목적 함수(objective function)뿐만 아니라 다양한 가중 분류 및 랭킹 목적 함수를 지원한다. 파이썬(python), R, 줄리아(Julia)와 같은 인기 있는 언어에서 사용할 수 있으며, scikit-learn과 같은 언어 고유의 데이터 과학 파이프라인(pipelines)과 자연스럽게 통합된다. 분산 버전은 올리듀스(allreduce)를 위한 rabit 라이브러리 위에 구축되었다. XGBoost의 이식성은 특정 플랫폼에만 종속되는 대신 많은 에코시스템에서 사용할 수 있도록 해준다. 분산 XGBoost는 하둡(Hadoop), MPI, Sun Grid 엔진에서 기본적으로 실행된다. 최근에 우리는 Flink 및 스파크(Spark)와 같은 jvm 빅데이터 스택에서도 분산 XGBoost가 가능하도록 했다. 분산 버전은 앨리바바의 클라우드 플랫폼인 Tianchi에도 통합되었다. 우리는 미래에 더 많은 통합이 있을 것이라고 믿는다.


## 6.2 Dataset and Setup

우리는 실험에서 네 개의 데이터셋을 사용했다. 이 데이터셋들의 요약은 표 2에 주어져 있다. 일부 실험에서는 느린 베이스라인 때문이거나 데이터셋 크기에 따른 알고리즘의 성능을 입증하기 위해 무작위로 선택된 데이터의 하위 집합을 사용한다. 이러한 경우 크기를 나타내기 위해 접미사를 사용한다. 예를 들어 Allstate-10K는 10K 개의 인스턴스를 가진 Allstate 데이터셋의 하위 집합을 의미한다.

우리가 사용하는 첫 번째 데이터셋은 Allstate 자동차 보험 청구 데이터셋이다. 작업은 서로 다른 위험 요인들이 주어졌을 때 보험 청구의 가능성과 비용을 예측하는 것이다. 실험에서 우리는 보험 청구의 가능성만을 예측하도록 작업을 단순화했다. 이 데이터셋은 3.4절에서 희소성 인식(sparsity-aware) 알고리즘의 영향을 평가하기 위해 사용된다. 이 데이터의 희소한 특징 대부분은 원핫 인코딩(one-hot encoding)에서 비롯된다. 우리는 무작위로 10M 개의 인스턴스를 학습 세트로 선택하고 나머지를 평가 세트로 사용한다.

두 번째 데이터셋은 고에너지 물리학의 힉스 보손(Higgs boson) 데이터셋이다. 데이터는 물리학 이벤트의 몬테카를로 시뮬레이션을 사용하여 생성되었다. 이는 가속기의 입자 검출기에 의해 측정된 21개의 운동학적 특성을 포함한다. 또한 입자의 7개 추가적인 유도된 물리량을 포함한다. 작업은 이벤트가 힉스 보손에 해당하는지 여부를 분류하는 것이다. 우리는 무작위로 10M 개의 인스턴스를 학습 세트로 선택하고 나머지를 평가 세트로 사용한다.

세 번째 데이터셋은 Yahoo! 랭킹 학습 챌린지 데이터셋 [6]이며, 이는 랭킹 학습 알고리즘에서 가장 흔히 사용되는 벤치마크 중 하나이다. 데이터셋은 20K 개의 웹 검색 쿼리를 포함하며, 각 쿼리는 약 22개의 문서 리스트에 대응한다. 작업은 쿼리의 관련성에 따라 문서를 랭킹화하는 것이다. 우리는 실험에서 공식적인 학습 테스트 분할을 사용한다.

마지막 데이터셋은 criteo 테라바이트 클릭 로그 데이터셋이다. 우리는 이 데이터셋을 외부 메모리(out-of-core) 및 분산 환경에서 시스템의 확장성 특성을 평가하기 위해 사용한다. 데이터는 사용자의 13개 정수 특징(features)과 26개 ID 특징, 아이템 및 광고주 정보를 포함한다. 트리 기반 모델은 연속형 특징을 처리하는 데 더 우수하므로, 우리는 처음 10일 동안의 평균 CTR과 ID 특징의 빈도 통계량을 계산하고, 다음 10일 동안의 학습을 위해 ID 특징을 해당하는 빈도 통계량으로 대체하여 데이터를 전처리한다. 전처리 후 학습 세트는 67개 특징(13개 정수, 26개 평균 CTR 통계량, 26개 빈도수)을 가진 17억 개의 인스턴스를 포함한다. 전체 데이터셋은 LibSVM 형식으로 1테라바이트 이상이다.

우리는 단일 머신 병렬 설정을 위해 처음 세 개의 데이터셋을 사용하고, 분산 및 외부 메모리(out-of-core) 설정을 위해 마지막 데이터셋을 사용한다. 모든 단일 머신 실험은 두 개의 8코어 Intel Xeon (E5-2470) (2.3GHz)과 64GB 메모리를 장착한 Dell PowerEdge R420에서 수행된다. 별도로 명시되지 않는 한, 모든 실험은 머신에서 사용 가능한 모든 코어를 사용하여 실행된다. 분산 및 외부 메모리(out-of-core) 실험의 머신 설정은 해당 섹션에서 설명될 것이다. 모든 실험에서, 명시적으로 지정되지 않는 한 트리의 최대 깊이는 8, 수축(shrinkage)은 0.1, 열 하위 샘플링(column subsampling)은 사용하지 않는 공통 설정으로 트리 부스팅을 수행한다. 최대 깊이의 다른 설정을 사용할 때도 유사한 결과를 찾을 수 있다.


![[XGBoost Scalable Tree Boosting System_Table2.png]]

![[XGBoost Scalable Tree Boosting System_Table3.png]]

![[XGBoost Scalable Tree Boosting System_Fig10.png]]

![[XGBoost Scalable Tree Boosting System_Table4.png]]


## 6.3 Classification

이 섹션에서 우리는 다른 두 가지 흔히 사용되는 완전 탐색 탐욕 트리 부스팅 구현체들과 비교함으로써, Higgs-1M 데이터에서 완전 탐색 탐욕 알고리즘을 사용하는 단일 머신에서의 XGBoost 성능을 평가한다. scikit-learn은 희소하지 않은 입력만 처리하므로, 공정한 비교를 위해 조밀한 Higgs 데이터셋을 선택한다. scikit-learn이 합리적인 시간 내에 실행을 마치도록 하기 위해 1M 하위 집합을 사용한다. 비교 대상 방법들 중에서 R의 GBM은 트리의 한 분기만 확장하는 탐욕적 접근 방식을 사용하여 더 빠르지만 더 낮은 정확도를 초래할 수 있는 반면, scikit-learn과 XGBoost는 모두 전체 트리를 학습한다. 결과는 표 3에 나와 있다. XGBoost와 scikit-learn은 모두 R의 GBM보다 더 나은 성능을 보이는 반면, XGBoost는 scikit-learn보다 10배 이상 빠르게 실행된다. 이 실험에서 우리는 또한 열 하위 샘플(column subsamples)을 사용하는 것이 모든 특징을 사용하는 것보다 약간 더 나쁜 성능을 준다는 것을 발견했다. 이는 이 데이터셋에 중요한 특징이 거의 없으며 모든 특징에서 탐욕적으로 선택하는 것이 유리할 수 있다는 사실 때문일 수 있다.


## 6.4 Learning to Rank

우리는 다음으로 랭킹 학습(learning to rank) 문제에서 XGBoost의 성능을 평가한다. 우리는 이 작업에서 이전에 발표된 가장 우수한 시스템인 pGBRT [22]와 비교한다. XGBoost는 완전 탐색 탐욕 알고리즘을 실행하는 반면, pGBRT는 대략적인 알고리즘만 지원한다. 결과는 표 4와 그림 10에 나와 있다. 우리는 XGBoost가 더 빠르게 실행됨을 발견했다. 흥미롭게도, 열을 하위 샘플링하는 것은 실행 시간을 줄일 뿐만 아니라 이 문제에 대해 약간 더 높은 성능을 제공한다. 이는 하위 샘플링이 과적합(overfitting)을 방지하는 데 도움이 되기 때문일 수 있으며, 이는 많은 사용자들에 의해 관찰된 바이다.

![[XGBoost Scalable Tree Boosting System_Fig11.png]]

![[XGBoost Scalable Tree Boosting System_Fig12.png]]


## 6.5 Out-of-core Experiment

우리는 또한 Criteo 데이터에서 외부 메모리(out-of-core) 설정으로 시스템을 평가한다. 우리는 하나의 AWS c3.8xlarge 머신(32 vcores, 두 개의 320 GB SSD, 60 GB RAM)에서 실험을 진행했다. 결과는 그림 11에 나와 있다. 압축(compression)이 계산 속도를 3배 향상시키는 데 도움이 되며, 두 개의 디스크로 샤딩(sharding)하는 것이 추가로 2배의 속도 향상을 가져온다는 것을 알 수 있다. 이러한 유형의 실험에서는 실제 외부 메모리(out-of-core) 설정을 위해 시스템 파일 캐시(file cache)를 고갈시킬 만큼 매우 큰 데이터셋을 사용하는 것이 중요하다. 이것이 실제로 우리의 설정이다. 시스템에 파일 캐시(file cache)가 부족해지는 전이 지점(transition point)을 관찰할 수 있다. 최종 방법에서의 전이는 덜 극적이라는 점에 주목하라. 이는 더 큰 디스크 처리량(throughput)과 컴퓨팅 자원의 더 나은 활용 덕분이다. 우리의 최종 방법은 단일 머신에서 17억 개의 예시를 처리할 수 있다.


## 6.6 Distributed Experiment

![[XGBoost Scalable Tree Boosting System_Fig13.png]]

마지막으로, 우리는 분산 환경에서 시스템을 평가한다. 우리는 클러스터로 매우 흔히 선택되는 m3.2xlarge 머신들을 사용하여 EC2에 YARN 클러스터를 설정했다. 각 머신은 8개의 가상 코어, 30GB의 RAM 및 2개의 80GB SSD 로컬 디스크를 포함한다. 영구 저장소를 구매하는 것을 피하기 위해 데이터셋은 HDFS 대신 AWS S3에 저장된다.

우리는 먼저 우리의 시스템을 두 개의 프로덕션 수준 분산 시스템인 Spark MLLib [18] 및 H2O와 비교한다. 우리는 32개의 m3.2xlarge 머신을 사용하고 다양한 입력 크기에 따른 시스템의 성능을 테스트한다. 두 베이스라인 시스템은 데이터를 RAM에 저장해야 하는 인메모리 분석 프레임워크(in-memory analytics frameworks)인 반면, XGBoost는 메모리가 부족할 때 외부 메모리(out-of-core) 설정으로 전환할 수 있다. 결과는 그림 12에 나와 있다. 우리는 XGBoost가 베이스라인 시스템보다 더 빠르게 실행됨을 알 수 있다. 더 중요하게는, 주어진 제한된 컴퓨팅 자원으로 외부 메모리(out-of-core) 컴퓨팅의 이점을 취하고 모든 17억 개의 예시로 원활하게 확장할 수 있다는 점이다. 베이스라인 시스템은 주어진 자원으로 데이터의 하위 집합만 처리할 수 있다. 이 실험은 모든 시스템 개선 사항을 하나로 모아 실제 세계 규모의 문제를 해결하는 이점을 보여준다. 우리는 또한 머신의 수를 변경하여 XGBoost의 확장성 특성을 평가한다. 결과는 그림 13에 나와 있다. 우리는 더 많은 머신을 추가함에 따라 XGBoost의 성능이 선형적으로 확장됨을 알 수 있다. 중요하게는, XGBoost는 단 4개의 머신만으로 전체 17억 개의 데이터를 처리할 수 있다. 이는 훨씬 더 큰 데이터를 처리할 수 있는 시스템의 잠재력을 보여준다.
![[XGBoost Scalable Tree Boosting System_Fig13.png]]

# 7. CONCLUSION

본 논문에서 우리는 데이터 과학자들에 의해 널리 사용되고 많은 문제에서 최첨단 결과를 제공하는 확장 가능한 트리 부스팅 시스템인 XGBoost를 구축하면서 얻은 교훈을 기술했다. 우리는 희소 데이터를 처리하기 위한 새로운 희소성 인식(sparsity aware) 알고리즘과 대략적인 학습을 위해 이론적으로 정당화된 가중 분위수 스케치(weighted quantile sketch)를 제안했다. 우리의 경험은 캐시 액세스 패턴, 데이터 압축 및 샤딩(sharding)이 트리 부스팅을 위한 확장 가능한 엔드투엔드 시스템을 구축하는 데 필수적인 요소임을 보여준다. 이러한 교훈은 다른 기계 학습 시스템에도 적용될 수 있다. 이러한 통찰력을 결합함으로써, XGBoost는 최소한의 자원을 사용하여 실제 세계 규모의 문제를 해결할 수 있다.


**Acknowledgments**

우리는 가치 있는 피드백을 준 Tyler B. Johnson, Marco Tulio Ribeiro, Sameer Singh, Arvind Krishnamurthy에게 감사드린다. 우리는 또한 Tong He, Bing Xu, Michael Benesty, Yuan Tang, Hongliang Liu, Qiang Kou, Nan Zhu 및 XGBoost 커뮤니티의 모든 다른 기여자들에게 진심으로 감사드린다. 본 연구는 부분적으로 ONR (PECASE) N000141010672, NSF IIS 1258741 및 MARCO와 DARPA가 후원하는 TerraSwarm 연구 센터의 지원을 받았다.