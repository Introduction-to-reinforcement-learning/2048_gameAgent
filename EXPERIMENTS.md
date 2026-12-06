# n-tuple 5M 실험 표준

n-tuple 계열의 개선·조합 표를 팀원이 나눠 채우기 위한 규칙입니다. 모든 실행은 아래 표준을 그대로 따릅니다.

- 범위: n-tuple 계열, 5M 규모
- 별도 실험(이 표준 밖): DQN·CNN 등 학습 시간이 긴 모델과의 비교 (학습 시간 대비 성능, 학습 시간 대비 도달 스텝)

## 1. 환경

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-tested.txt   # torch CPU 설치는 README 1절 참고 (macOS·Linux는 .venv/bin/python)
.venv/Scripts/python.exe tools/exp.py check                          # 마지막 줄이 "environment OK"면 준비 완료
```

- Python 3.12, `requirements-tested.txt`의 버전 (numpy 2.5.4, torch 2.14.1 CPU, matplotlib 3.11.2)

## 2. 표준 (고정)

| 항목 | 값 |
|---|---|
| 학습 | 5M 스텝, 학습 시드 42, 체크포인트 0.5M마다 |
| 평가 | 체크포인트마다 `evaluate.py` 기본값 (평가 시드 2026, 100판, 최대 20,000수) |
| 표의 점수 | 5M 체크포인트의 평균 점수 |

## 3. 설정 파일 (실험군)

- **설정 파일 하나 = 실험군 하나.** 파일 이름(`configs/<이름>.json`)이 모델의 이름입니다
- **기본값과 다른 값만 적습니다.** 학습 길이·시드·출력 폴더는 적지 않습니다 (표준과 도구가 정함)
- 알고리즘이 쓰지 않는 항목을 적거나, 함께 쓸 수 없는 조합을 적으면 읽을 때 오류가 납니다 (`settings.py`)

```json
// configs/nt12x6rs_restart100_btc_e100.json
{"algorithm": "ntuple", "ntuple_pattern": "12x6", "ntuple_symmetric": true, "ntuple_redundant": true,
 "ntuple_learner": "btc", "ntuple_restart": 100, "learning_rate": 1.0, "gamma": 1.0}
```

| 항목 | 기본값 | 뜻 | 조건 |
|---|---|---|---|
| `ntuple_pattern` | (필수) | `17x4`, `2x4_2x6`, `4x6`, `8x6`, `12x6` | |
| `ntuple_symmetric` | false | 회전·반사 8가지로 가중치 공유 | |
| `ntuple_redundant` | false | 6칸 tuple 안의 작은 tuple 추가 | 6칸 패턴 |
| `ntuple_tables` | `[]` | 전역 표 `stage`(큰 타일 수), `mobility`(빈칸·쌍) | |
| `ntuple_learner` | `td` | `td`, `tc`(가중치별 적응 학습률), `btc`(판이 끝난 뒤 역순 TC) | |
| `ntuple_tc_float64` | false | TC 통계를 float64로 | tc·btc |
| `ntuple_restart` | 0 (끔) | restart의 L. btc는 구간마다 역순 갱신, 다른 학습 방식은 시작 위치만 바뀜 | |
| `ntuple_init_value` | 0 (끔) | 낙관적 초기값 | |
| `ntuple_value` | `afterstate` | `afterstate`(V) 또는 `q`(Q(s,a)). 대칭 공유 시 행동도 함께 회전·반사 | q는 td |
| `ntuple_replay` | false | replay 미니배치 (`batch_size`, `replay_capacity`, `learning_starts`, `train_every`) | td |
| `ntuple_target` | false | target 가중치 (`target_update_every`) | td |
| `ntuple_explore` | false | ε-greedy 탐색 (`epsilon_start`, `epsilon_end`, `epsilon_decay_steps`) | |
| `learning_rate` | (적음) | 실효 보폭. 가중치마다 `learning_rate / 한 판에서 읽는 가중치 수`만큼 움직임 | |
| `gamma` | (적음) | n-tuple은 1.0 | |

- 이름 규칙: `nt{패턴}{r}{s}[_{표}][_q][_rp][_tg][_ex][_restart{L}][_o{초기값/1000}k]_{td0|tc|btc}[64][_e{learning_rate×100}]`
  - 예: `nt8x6rs_restart100_btc_e100`, `nt17x4_q_rp_tg_td0_e1`

## 4. 조합 표 (`experiments/plan.csv`, 40칸)

- 표의 한 줄 = 설정 파일 하나. `tools/exp.py configs`가 표에서 설정 파일을 만들고, 이미 있는 파일은 표와 같은지 확인합니다
- `tools/exp.py status`: 결과가 있는 칸과 아직 돌리지 않은 칸

**패턴 (3종)**

| 패턴 | 구성 | 출처 |
|---|---|---|
| `17x4` | 4칸 tuple 17개: 가로 4, 세로 4, 2×2 정사각형 9. 대칭 공유 없음 | Szubert & Jaśkowski (2014) |
| `8x6` | 6칸 tuple 8개, 회전·반사 8가지로 가중치 공유 | TDL2048의 `8x6patt` |
| `12x6` | 6칸 tuple 12개 (greedy 선택), 대칭 공유 | bence.io 2048 학위논문 그림 3.4 |

**학습 방식 (4종).** 모두 afterstate 가치 V(s′)를 학습합니다

| 학습 | 내용 | 출처 | 학습률 |
|---|---|---|---|
| `td` | TD(0), 매 수마다 온라인 갱신 | Szubert & Jaśkowski (2014) | 17×4 0.0425, 6칸 0.48 |
| `tc` | temporal coherence: 가중치마다 적응 학습률 | Jaśkowski (2018) | 1.0 |
| `btc` | 판이 끝난 뒤 역순으로 TC 갱신 | Matsuzaki (2017) | 1.0 |
| `dqn` | TD + replay(20만, 4수마다 32개) + target(1,000번 갱신마다 동기화), ε = 0 | DQN 요소 (HyeongWoo 설정) | 0.02 |

**추가 기법 (4종):** 없음, 작은 tuple(`r`), restart(L = 100), 둘 다

- 작은 tuple: 6칸 tuple 안의 4칸 줄, 2×2, 3칸 줄 (Jaśkowski, 2018). 17×4에는 해당 없음
- restart: 판이 끝나면 직전 구간의 가운데 보드에서 다시 둠 (Matsuzaki, 2017). btc는 구간마다 역순 갱신, 다른 학습 방식은 시작 위치만 바뀜

**설정 이름** (`_e…`는 학습률 × 100. 17×4 td는 문헌 이름 그대로 `nt17x4_td0`)

| 패턴 | 학습 | 없음 | 작은 tuple | restart | 둘 다 |
|---|---|---|---|---|---|
| 17x4 | td | `nt17x4_td0` | – | `nt17x4_restart100_td0` | – |
| | tc | `nt17x4_tc_e100` | – | `nt17x4_restart100_tc_e100` | – |
| | btc | `nt17x4_btc_e100` | – | `nt17x4_restart100_btc_e100` | – |
| | dqn | `nt17x4_rp_tg_td0_e2` | – | `nt17x4_rp_tg_restart100_td0_e2` | – |
| 8x6 | td | `nt8x6s_td0_e48` | `nt8x6rs_td0_e48` | `nt8x6s_restart100_td0_e48` | `nt8x6rs_restart100_td0_e48` |
| | tc | `nt8x6s_tc_e100` | `nt8x6rs_tc_e100` | `nt8x6s_restart100_tc_e100` | `nt8x6rs_restart100_tc_e100` |
| | btc | `nt8x6s_btc_e100` | `nt8x6rs_btc_e100` | `nt8x6s_restart100_btc_e100` | `nt8x6rs_restart100_btc_e100` |
| | dqn | `nt8x6s_rp_tg_td0_e2` | `nt8x6rs_rp_tg_td0_e2` | `nt8x6s_rp_tg_restart100_td0_e2` | `nt8x6rs_rp_tg_restart100_td0_e2` |
| 12x6 | td·tc·btc·dqn | 8x6 줄의 `8x6`을 `12x6`으로 | | | |

- 이름의 조각: `r` 작은 tuple, `s` 대칭 공유, `rp` replay, `tg` target, `restart100` restart L = 100, `td0`·`tc`·`btc` 학습 방식
- dqn 칸은 가치 표 + target 사본 + replay라, 메모리가 같은 망의 tc·btc(가치 표 + TC 통계 2개)와 비슷하거나 약간 적습니다

## 5. 실행

```bash
git pull
.venv/Scripts/python.exe tools/exp.py run <설정 이름>      # configs/<설정 이름>.json
```

- 커밋하지 않은 코드 변경이 있으면 실행하지 않습니다. 결과에 정확한 커밋을 남기기 위해서입니다
- 한 컴퓨터에서 여러 개를 동시에 돌려도 됩니다. 결과는 같고 속도만 달라집니다
- 중간에 멈췄으면 `results/p5m/<설정 이름>/`을 지우고 다시 실행합니다
- 시험 삼아 짧게 돌려 보기: `tools/exp.py run <설정 이름> --test` (2만 스텝, 결과는 `outputs/exp_test/`)

## 6. 결과 올리기

```bash
git add results/p5m/<설정 이름>
git commit -m "result: <설정 이름>"
git push
```

- 여러 결과를 모아 한 번에 커밋해도 됩니다

```bash
git add results/p5m/<설정 1> results/p5m/<설정 2>
git commit -m "result: <설정 1>, <설정 2>"
git push
```

- `results/p5m/<설정 이름>/`에는 실행에 필요한 파일이 모두 생깁니다. `.gitignore`가 지표 파일만 올라가게 걸러 줍니다

| 올라가는 것 (지표) | 올라가지 않는 것 (각자 컴퓨터에 남김) |
|---|---|
| `curve.csv`: 0.5M마다 평균·중앙값·도달률 | `train/final.pt`, `train/tc_state.npz` (진단용으로 보관) |
| `eval/step_*/`: 체크포인트별 판 단위 결과와 요약 | 그림(`*.png`), 로그(`train_log.txt`, `*.log`) |
| `train/train_episodes.csv`, `train_updates.csv`: 학습 판 기록 | `evaluation_config.json` (컴퓨터의 절대 경로 포함) |
| `meta.json`: 커밋, 버전, CPU, 스텝/초, 시각 | 중간 체크포인트 (평가 뒤 자동 삭제) |

## 7. 모아 보기

```bash
.venv/Scripts/python.exe tools/exp.py table     # results/_summary/ 에 table.md, table.csv, curves.png
```

- 표와 그림은 각자 만들어 봅니다. 여러 명이 고치는 파일을 만들지 않으려고 git에 올리지 않습니다

## 8. 규칙

- 담당은 팀 안에서 나눕니다. 같은 설정을 두 사람이 돌리지 않게 합니다
- **커밋은 반드시 사람이 직접 입력합니다.** AI 도구(Claude 등)는 커밋 명령을 제시만 하고 실행하지 않습니다. 제시된 명령을 확인하고 손으로 입력하세요
- 표를 채우는 동안 기존 설정의 동작을 바꾸는 코드 변경은 하지 않습니다
  - 새 기능은 꺼짐을 기본값으로 추가합니다
  - 동작을 꼭 바꿔야 하면 팀에 알리고 표준 이름(`p5m`)을 바꿉니다
- 통합(커밋 `f77e5fa`) 이전의 n-tuple 체크포인트는 지금 코드로 읽히지 않습니다

## 9. 해석할 때 주의

- 100판 평가 하나의 표준오차는 평균의 약 3~4%입니다
- 학습 시드가 하나라 시드에 따른 차이(약 6~9%)가 점수에 섞여 있습니다
- 그래서 **15% 미만의 차이는 판정을 보류**합니다. 다중 시드 평가는 지금은 하지 않습니다
- 다른 CPU에서 돌린 결과는 float 연산 순서 차이로 비트 단위까지 같지 않을 수 있습니다 (`meta.json`의 CPU 기록). 크기는 시드 차이보다 작습니다

## 10. 자원 (5M 한 개)

**시간** (3~4개 동시 실행 기준, 학습 + 평가 10번)

| 망 | td | tc·btc | dqn |
|---|---|---|---|
| 17×4 | 20~30분 | 25~35분 | 30~45분 |
| 8×6 계열 | 30~40분 | 40~50분 | 40분~1.7시간 |
| 12×6 계열 | 35~45분 | 45~55분 | 50분~2.5시간 |

- dqn은 컴퓨터에 따라 차이가 큽니다
  - 8×6r 단독 실측: 노트북(i5-1135G7)에서는 tc의 약 0.4배 속도 (약 900 스텝/초)
  - 다른 PC에서는 tc와 비슷했음
- dqn 칸은 한 사람에게 몰지 말고 나눠 맡으세요

**디스크**

| 망 | 실행 중 최대 (td·dqn / tc·btc) | 끝난 뒤 남는 것 (td·dqn / tc·btc) |
|---|---|---|
| 17×4 | 1 GB 미만 | 0.1 GB 미만 |
| 8×6 계열 | 5.4 / 6.5 GB | 0.5 / 1.6 GB |
| 12×6 계열 | 8.1 / 9.7 GB | 0.8 / 2.4 GB |

- 중간 체크포인트 9개는 학습과 평가가 모두 끝날 때 한꺼번에 지워집니다. 그래서 평가 직전이 최대입니다
  - 예: 12×6 3개를 동시에 돌리면 25~30 GB가 필요합니다
  - **동시에 시작하기 전에 남은 디스크를 확인하세요**
- 남는 파일을 40칸 전체로 모으면 약 40 GB입니다. 팀원끼리 나눠 갖습니다

**메모리**

| 망 | 학습 (td·dqn / tc·btc) | 평가 프로세스 하나 |
|---|---|---|
| 17×4 | 0.5 GB 미만 | 0.5 GB 미만 |
| 8×6 계열 | 약 1.1 / 1.6 GB | 약 1.0 GB (최대 1.6 GB) |
| 12×6 계열 | 약 1.7 / 2.4 GB | 약 1.5 GB (최대 2.4 GB) |

- 평가는 한 실행 안에서 차례로 돌아갑니다 (`--jobs 1`)
- RAM 16 GB 기준으로 12×6 3개를 동시에 돌려도 충분합니다
  - 학습 약 7 GB + 평가 하나 약 2.4 GB
