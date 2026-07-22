# 구현 대조 보고서

대상 논문: `1801.01290v2.pdf` (Haarnoja et al., 2018)

## 결론

현재 코드는 논문 v2의 **value network를 사용하는 SAC-v1 수식과 Algorithm 1을 구현한다.** 최신 SAC(SAC-v2)의 target Q 방식이나 automatic entropy tuning을 섞지 않았다. 다만 2018년 실행 환경 자체는 현재 Windows 환경에서 그대로 제공되지 않으므로, "논문과 동일"은 알고리즘과 공개 하이퍼파라미터 수준의 표현이다. 점수까지 동일한 엄밀 재현은 아니다.

## 수식 및 코드 대조

| 논문 | 구현 | 상태 |
|---|---|---|
| Eq. (5)-(6), `V(s) <- min(Q1,Q2) - log pi` | `sac.py`의 value update | 일치 |
| Eq. (7)-(9), `Q <- scale*r + gamma*target_V(s')` | `sac.py`의 Q1/Q2 update | 일치 |
| Eq. (12)-(13), reparameterized policy loss | `log_pi - min(Q1,Q2)` | 일치 |
| Appendix C, tanh action bound와 Jacobian | `networks.py::GaussianPolicy.sample` | 일치 |
| Algorithm 1, V/Q/policy/target update | 매 environment step당 각 1회 | 일치 |
| terminal bootstrap | 실제 termination만 done 처리, time-limit truncation은 bootstrap | 올바르게 처리 |
| deterministic evaluation | Gaussian mean에 tanh를 적용한 action | 일치 |

MSE 앞의 `1/2`도 반영했다. 이전 코드의 `F.mse_loss` 단독 사용은 논문 대비 gradient가 2배였기 때문에 수정했다. 모든 linear layer는 원저자 TensorFlow 코드와 같은 Xavier weight 및 zero bias 초기화를 사용한다.

## 하이퍼파라미터 대조

논문 Appendix D, Table 1과 Table 2 기준이다.

| 항목 | 값 |
|---|---:|
| optimizer | Adam |
| learning rate | 0.0003 |
| discount | 0.99 |
| replay buffer | 1,000,000 |
| hidden layers / units | 2 / 256 |
| batch | 256 |
| nonlinearity | ReLU |
| target smoothing tau | 0.005 |
| target update interval | 1 |
| gradient steps | 1 |
| reward scale | Hopper 5, Walker2d 5, HalfCheetah 5, Ant 5, Humanoid 20 |

원저자 저장소의 실험 variant도 확인했다. initial uniform exploration은 Hopper/Walker/Humanoid 1k, HalfCheetah/Ant 10k이고, replay size가 1k가 된 시점부터 gradient update를 시작한다. 이 동작을 `train.py`에 반영했다.

## Figure 1 프로토콜

- 논문은 서로 다른 seed 5개를 훈련했다.
- 매 1,000 environment step마다 deterministic evaluation rollout 1개를 실행했다.
- 실선은 5 runs 평균, 음영은 min-max였다.
- 논문 horizon은 Hopper/Walker 1M, HalfCheetah/Ant 3M, Humanoid 10M이다.

5시간 실행은 계산량 때문에 seed 0 한 개와 모든 환경 1M 상한으로 타협한다. `plot_results.py`는 seed가 추가되면 자동으로 평균과 min-max를 계산한다.

## 환경 차이

| 논문 | 현재 재현 |
|---|---|
| OpenAI Gym `*-v1` | Gymnasium `*-v5` |
| MuJoCo 1.31 계열 | MuJoCo 3.10.0 |
| TensorFlow 원저자 구현 | PyTorch 2.11 |
| `Humanoid (rllab)`, action 21 | 제공되지 않아 제외 |

특히 Ant/Humanoid는 관측 벡터와 contact/health 처리 변화가 크고, Walker2d-v5에도 friction 및 healthy reward 수정이 있다. Figure 1 비교선은 arXiv v2 TeX 소스에 포함된 패널별 벡터 PDF에서 SAC 평균선과 min-max 영역을 직접 추출했으므로 손으로 찍은 근사값은 아니다. 다만 v1-v5 환경 차이 때문에 여전히 학습 형태와 대략적 규모를 보는 보조 자료로만 사용해야 한다.

원저자 README의 `Benchmark Results` ZIP도 보존하고 검사했다. 이 자료는 `Gym-v2`, `target_entropy=auto`, `reward_scale=1.0`인 별도 2018-08-23 실험이므로, 고정 reward scale을 사용한 논문 Figure 1 원본 로그로 취급하지 않는다. `plot_results.py --reference official-gym-v2`에서만 명시적으로 선택할 수 있다.

## 검증 증거

- network shape, action bound, finite log-probability 테스트 통과
- replay buffer shape/device/finite 테스트 통과
- 실제 Pendulum transition으로 SAC update finite 테스트 통과
- Hopper-v5 5k smoke run 완료: step 5,000 evaluation return 326.07
- step 5k checkpoint에서 480x480, 125 fps MP4 생성 및 디코딩 확인
- 다섯 환경 CPU/GPU 병렬 budget runner와 결과 비교 plot smoke test 완료
