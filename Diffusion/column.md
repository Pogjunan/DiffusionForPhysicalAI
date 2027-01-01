[전체 순서](../README.md) · [Level 01 원문과 질문](README.md)

# 로봇은 왜 좌표 16개를 만들고 8개만 실행할까?

Imitation Learning → Behavior Cloning → DAgger → Diffusion Policy → Receding Horizon

손끝을 어디로 보낼지 정하는 모델을 이해하려면 시연에서 가져온 정답과 실행 뒤 생기는 상태를 먼저 구별해야 한다.

## 시연 한 장면을 네 부분으로 나누기

Push-T에서는 손끝을 나타내는 작은 원으로 T자 블록을 밀어 목표 윤곽에 맞춘다. 시연 기록에서 한 시점을 골라 보자.

| 기호 | 이 예에서의 의미 | 누가 정하는가 |
| --- | --- | --- |
| $s_t$ | 블록의 위치·방향·속도와 손끝 상태 | 환경 |
| $O_t$ | 최근 카메라 영상과 손끝 위치 이력 | 센서와 전처리 |
| $A_t^\mathrm{demo}$ | 사람이 손끝을 보낼 목표 좌표열 | 시연자 |
| $s_{t+1}$ | 첫 행동을 실행한 뒤의 환경 상태 | 현재 상태, 명령, 물리적 상호작용 |

$s_{t+1}\sim P(\cdot\mid s_t,a_t)$에서 $P$는 전이 분포다. $s_{t+1}$은 이번에 발생한 상태다. 블록을 반대로 밀어도 다음 상태는 생긴다. 목표 윤곽은 별도로 정하며, 블록과 얼마나 겹치는지로 진척을 평가한다.

## 1. Imitation Learning에서 Behavior Cloning으로

모방학습은 시연에서 행동 방식을 배운다. 그중 Behavior Cloning(BC)은 관측을 보고 시연 행동을 모방하도록 정책을 학습한다. 연속 좌표에 제곱오차를 쓰면 좌우 두 경로의 평균이 나올 수 있다. 물체를 돌아가는 두 경로의 가운데에 장애물이 있다면 이 평균은 곤란하다.

동작 한 번이 달라지면 다음 영상도 달라진다. DAgger는 학습 중인 정책이 직접 방문한 상태에서 전문가에게 행동을 물어 시연 데이터를 보강한다. 이런 추가 질의가 가능한 환경을 가정한다.

## 2. Diffusion Policy의 입력과 정답

BC를 조건부 생성으로 구현할 수 있다. 잡음 예측 방식에서는 시연 행동열에 임의의 잡음 $\epsilon$을 섞어 $A^k$를 만든다. 모델은 $A^k$, 잡음 단계 $k$, 관측 이력 $O_t$를 받아 섞었던 잡음을 예측한다.

$$
\mathcal L(\theta)=\mathbb E\left[\left\|\epsilon-\epsilon_\theta(A^k,k,O_t)\right\|^2\right].
$$

시연 행동열은 깨끗한 데이터이고, 위 손실에서 매번 직접 비교하는 값은 잡음이다. 실행 시에는 새 잡음에서 시작해 행동열을 생성한다. 관측으로 미래 영상 자체를 예측하던 문제에서 생성 대상이 **손끝 명령**으로 바뀐 셈이다.

## 3. Receding Horizon

예를 들어 최근 관측 2개로 좌표열 16개를 예측하는 설정에서 현재 시점에 맞춘 8개만 실행한다. 그 사이 블록이 돌아갔다면 최신 관측으로 다음 계획을 새로 만든다. [Push-T 이미지 정책 설정](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/image_pusht_diffusion_policy_cnn.yaml#L67-L90)에서 관측 길이는 2, 전체 길이는 16, 실행 길이는 8이고 역확산은 100회다.

[실행 구간을 자르는 코드](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/policy/diffusion_unet_hybrid_image_policy.py#L266-L276)는 시작 인덱스를 관측 길이에서 1을 뺀 값으로 정한다. 배치 크기가 B라면 다음 세 줄로 읽을 수 있다.

```python
start = 2 - 1                        # 과거 관측과 겹치는 첫 칸을 건너뛴다.
end = start + 8                      # 끝 인덱스는 제외한다.
action = action_pred[:, start:end]   # (B, 16, 2) → (B, 8, 2)
```

현재 시점부터 인덱스 1~8의 명령을 실행할 계획이다. 환경이 먼저 종료되면 실제 실행 횟수는 더 적다.

**설명해 보기** · 잡음 제거 횟수, 생성할 좌표 수, 한 번에 실행할 좌표 수를 각각 바꾸면 무엇이 달라질까? 실행 구간을 짧게 하면 수정 기회는 늘지만 계산이 늦을 때 대기 시간도 늘 수 있다.

[공식 Push-T 예시와 노트북](https://diffusion-policy.cs.columbia.edu/) · [Diffusion Policy, RSS 2023 그림 3과 §II](https://www.roboticsproceedings.org/rss19/p026.pdf)

---

[읽을 자료](README.md) · [Level 02 →](../Robotics/column.md)
