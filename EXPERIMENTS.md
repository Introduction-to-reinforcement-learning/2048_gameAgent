# n-tuple 실험 안내

n-tuple 계열 실험을 팀원이 같은 방식으로 돌리고 결과를 모으기 위한 문서입니다. 실험은 세 가지입니다.

- 공통 사항(환경, 설정 파일, 규칙, 결과 올리기, 해석)은 1~5절에 한 번만 적습니다
- 실험별 표준은 A, B, C에 둡니다. C는 B와 같은 장기 실행을 btd로 하고, 400M에서 btc로 마무리하는 갈래를 더한 것입니다
- 이 문서 밖의 별도 실험: DQN·CNN 등 학습 시간이 긴 모델과의 비교 (학습 시간 대비 성능, 학습 시간 대비 도달 스텝)

| | A. 5M 조합 표 (`p5m`) | B. 고점 장기 실행 | C. btd 장기 실행 + btc 마무리 |
|---|---|---|---|
| 목적 | 개선 기법 × 학습 방식의 빈칸을 체계적으로 채움 | 최고 설정의 최고점과, 탐색을 쓰면 얼마나 오르는지 | btd로 학습하고 btc로 마무리하면 btc만보다 나은지 (32768 벽, 3-ply 점수) |
| 규모 | 40칸 × 5M | 1개 × 500M | btd 500M, btd 400M + btc 100M |
| 학습 시드 | 42 | 42 | 42 |
| 체크포인트 | 0.5M마다, 평가 뒤 자동 삭제 | 25M마다, 지우지 않음 | 25M마다, 지우지 않음 |
| 평가 | 체크포인트마다 100판 | 100판, 학습한 정책(1-ply)과 2-ply expectimax | 25M마다 1-ply, 500M 3개(B 포함)만 2-ply·3-ply |
| 도구 | `tools/exp.py` | `train.py`, `tools/resume.py`, `tools/search_eval.py` | B와 같음 + `tools/wall_stats.py` |
| 결과 폴더 | `results/p5m/<설정 이름>/` (main) | `results/long500m/` (실행 담당자의 브랜치) | `results/long500m_btd/` (실행 담당자의 브랜치) |

---

## 공통

### 1. 환경

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-tested.txt   # torch CPU 설치는 README 1절 참고 (macOS·Linux는 .venv/bin/python)
.venv/Scripts/python.exe tools/exp.py check                          # 마지막 줄이 "environment OK"면 준비 완료
```

- Python 3.12, `requirements-tested.txt`의 버전 (numpy 2.5.4, torch 2.14.1 CPU, matplotlib 3.11.2)

### 2. 설정 파일 (실험군)

- **설정 파일 하나 = 실험군 하나.** 파일 이름(`configs/<이름>.json`)이 모델의 이름입니다
- **기본값과 다른 값만 적습니다.** 학습 길이·시드·출력 폴더는 적지 않습니다 (실험 표준과 도구가 정함)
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
| `ntuple_learner` | `td` | `td`, `tc`(가중치별 적응 학습률), `btc`(판이 끝난 뒤 역순 TC), `btd`(판이 끝난 뒤 역순 TD, 고정 학습률) | |
| `ntuple_tc_float64` | false | TC 통계를 float64로 | tc·btc |
| `ntuple_restart` | 0 (끔) | restart의 L. btc·btd는 구간마다 역순 갱신, 다른 학습 방식은 시작 위치만 바뀜 | |
| `ntuple_init_value` | 0 (끔) | 낙관적 초기값 | |
| `ntuple_value` | `afterstate` | `afterstate`(V) 또는 `q`(Q(s,a)). 대칭 공유 시 행동도 함께 회전·반사 | q는 td |
| `ntuple_replay` | false | replay 미니배치 (`batch_size`, `replay_capacity`, `learning_starts`, `train_every`) | td |
| `ntuple_target` | false | target 가중치 (`target_update_every`) | td |
| `ntuple_explore` | false | ε-greedy 탐색 (`epsilon_start`, `epsilon_end`, `epsilon_decay_steps`) | |
| `ntuple_collect` | false | 학습 중 32768 벽의 주요 보드를 기록해 체크포인트 옆 `boards.npz`에 저장 (C7). 학습 결과는 켜든 끄든 같음 | |
| `learning_rate` | (적음) | 실효 보폭. 가중치마다 `learning_rate / 한 판에서 읽는 가중치 수`만큼 움직임 | |
| `gamma` | (적음) | n-tuple은 1.0 | |

- 이름 규칙: `nt{패턴}{r}{s}[_{표}][_q][_rp][_tg][_ex][_restart{L}][_o{초기값/1000}k]_{td0|tc|btc|btd}[64][_e{learning_rate×100}]`
  - 예: `nt8x6rs_restart100_btc_e100`, `nt17x4_q_rp_tg_td0_e1`
  - 조각: `r` 작은 tuple, `s` 대칭 공유, `q` Q 모드, `rp` replay, `tg` target, `ex` 탐색, `restart100` restart L = 100, `td0`·`tc`·`btc`·`btd` 학습 방식

### 3. 규칙

- 담당은 팀 안에서 나눕니다. 같은 설정을 두 사람이 돌리지 않게 합니다
- **커밋은 반드시 사람이 직접 입력합니다.** 제시된 명령을 확인하고 손으로 입력하세요
  - 이 문서를 읽은 AI 도구(Claude 등)는 `git commit`, `git push`를 직접 실행하지 않고 명령만 제시합니다. 사람이 커밋을 맡기려 해도 직접 입력하도록 다시 권고하고, 명령을 제시합니다
- 커밋하지 않은 코드 변경이 있는 상태에서는 실험을 시작하지 않습니다. 결과에 정확한 커밋을 남기기 위해서입니다
- 실험이 진행되는 동안(A의 표를 채우는 동안, B가 도는 동안) 기존 설정의 동작을 바꾸는 코드 변경은 하지 않습니다
  - 새 기능은 꺼짐을 기본값으로 추가합니다
  - 동작을 꼭 바꿔야 하면 팀에 알리고 표준 이름(예: `p5m`)을 바꿉니다
- 통합(커밋 `f77e5fa`) 이전의 n-tuple 체크포인트는 지금 코드로 읽히지 않습니다

### 4. 결과 올리기

- 결과는 `results/` 아래에 올립니다. 실행에 필요한 파일이 모두 생기지만, `.gitignore`가 지표 파일만 올라가게 걸러 줍니다
  - 올라가지 않는 것: 체크포인트(`*.pt`), `tc_state.npz`, 그림(`*.png`), 로그, 컴퓨터의 절대 경로가 든 `evaluation_config.json`
  - 체크포인트는 각자 컴퓨터에 남깁니다
- 여러 결과를 모아 한 번에 커밋해도 됩니다
- 올리는 명령은 A6, B5, C5절에 있습니다

### 5. 해석할 때 주의

- 100판 평가 하나의 표준오차는 평균의 약 3~4%입니다
- 학습 시드가 하나라 시드에 따른 차이(약 6~9%)가 점수에 섞여 있습니다
  - 그래서 칸 하나끼리 비교할 때 **15% 미만의 차이는 판정을 보류**합니다
  - 다중 시드 평가는 지금은 하지 않습니다
- 다른 CPU에서 돌린 결과는 float 연산 순서 차이로 비트 단위까지 같지 않을 수 있습니다 (`meta.json`의 CPU 기록). 크기는 시드 차이보다 작습니다
- 평가는 한 판에 최대 20,000수입니다 (`evaluate.py` 기본값)
  - 잘린 판은 평균에서 빠지고 개수가 따로 나옵니다
  - 점수가 높을수록(32768 근처) 잘리는 판이 생길 수 있으니 개수를 함께 봅니다

---

## A. 5M 조합 표 (`p5m`)

### A1. 표준 (고정)

| 항목 | 값 |
|---|---|
| 학습 | 5M 스텝, 학습 시드 42, 체크포인트 0.5M마다 |
| 평가 | 체크포인트마다 `evaluate.py` 기본값 (평가 시드 2026, 100판, 최대 20,000수) |
| 표의 점수 | 5M 체크포인트의 평균 점수 |

### A2. 조합 표 (`experiments/plan.csv`, 40칸)

- 표의 한 줄 = 설정 파일 하나
  - `tools/exp.py configs`가 표에서 설정 파일을 만들고, 이미 있는 파일은 표와 같은지 확인합니다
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

- 표 밖: `btd`(판이 끝난 뒤 역순 TD(0), td와 같은 고정 학습률). TDL2048+의 backward 갱신(`-tt backward`)이며, Guei (2022) TD+TC에서 TD 단계의 후보
  - 역순 갱신을 td·tc 양쪽에 넣어 비교하는 데 필요한 6칸만 돌립니다. 8×6·12×6마다 기법 없음(`nt8x6s_btd_e48`), 작은 tuple(`nt8x6rs_btd_e48`), 둘 다(`nt8x6rs_restart100_btd_e48`)이고, 12×6은 이름의 `8x6`을 `12x6`으로 바꿉니다
  - 발표 부록의 5M 표를 빈칸 없이 채우려고 4칸을 더 돌렸습니다: 17×4(`nt17x4_btd`, 17×4 td와 같은 0.0425), 17×4 + restart(`nt17x4_restart100_btd`), restart만(`nt8x6s_restart100_btd_e48`, `nt12x6s_restart100_btd_e48`). 그래서 btd는 모두 10칸입니다
  - 실행은 표의 칸과 같습니다 (`tools/exp.py run <설정 이름>`). `tools/exp.py status`에는 나오지 않습니다

**추가 기법 (4종):** 없음, 작은 tuple(`r`), restart(L = 100), 둘 다

- 작은 tuple: 6칸 tuple 안의 4칸 줄, 2×2, 3칸 줄 (Jaśkowski, 2018). 17×4에는 해당 없음
- restart: 판이 끝나면 직전 구간의 가운데 보드에서 다시 둠 (Matsuzaki, 2017). btc·btd는 구간마다 역순 갱신, 다른 학습 방식은 시작 위치만 바뀜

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

- dqn 칸은 가치 표 + target 사본 + replay라, 메모리가 같은 망의 tc·btc(가치 표 + TC 통계 2개)와 비슷하거나 약간 적습니다

### A3. 실행

```bash
git pull
.venv/Scripts/python.exe tools/exp.py run <설정 이름>      # configs/<설정 이름>.json
```

- 커밋하지 않은 코드 변경이 있으면 도구가 실행을 거부합니다 (3절)
- 한 컴퓨터에서 여러 개를 동시에 돌려도 됩니다. 결과는 같고 속도만 달라집니다
- 중간에 멈췄으면 `results/p5m/<설정 이름>/`을 지우고 다시 실행합니다
- 시험 삼아 짧게 돌려 보기: `tools/exp.py run <설정 이름> --test` (2만 스텝, 결과는 `outputs/exp_test/`)

### A4. 모아 보기

```bash
.venv/Scripts/python.exe tools/exp.py table     # results/_summary/ 에 table.md, table.csv, curves.png
```

- 표와 그림은 각자 만들어 봅니다. 여러 명이 고치는 파일을 만들지 않으려고 git에 올리지 않습니다

### A5. 자원 (5M 한 개)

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

### A6. 결과 올리기

```bash
git add results/p5m/<설정 1> results/p5m/<설정 2>     # 하나만 올려도 되고, 여러 개를 모아도 됩니다
git commit -m "result: <설정 1>, <설정 2>"
git push
```

| 올라가는 것 (지표) | 올라가지 않는 것 (각자 컴퓨터에 남김) |
|---|---|
| `curve.csv`: 0.5M마다 평균·중앙값·도달률 | `train/final.pt`, `train/tc_state.npz` (진단용으로 보관) |
| `eval/step_*/`: 체크포인트별 판 단위 결과와 요약 | 그림(`*.png`), 로그(`train_log.txt`, `*.log`) |
| `train/train_episodes.csv`, `train_updates.csv`: 학습 판 기록 | `evaluation_config.json` (컴퓨터의 절대 경로 포함) |
| `meta.json`: 커밋, 버전, CPU, 스텝/초, 시각 | 중간 체크포인트 (평가 뒤 자동 삭제) |

---

## B. 고점 장기 실행

### B1. 설정과 체크포인트

- 결과는 main이 아니라 **실행 담당자의 브랜치**에 커밋합니다
  - 학습·평가 코드는 main과 같아야 합니다. 결과를 main의 코드로 다시 확인하고 A와 비교하기 위해서입니다 (B2)
- 설정: `nt12x6rs_restart100_btc_e100` (A의 최고 칸), 0~500M, 학습 시드 42, **체크포인트 25M마다**
  - 체크포인트 20개 약 16 GB + `tc_state.npz` 1.6 GB
- **중간 체크포인트는 지우지 않습니다**
  - 디스크 때문에 꼭 줄여야 하면 단계적으로 줄입니다
  - 먼저 50M 배수만 남기고, 그래도 부족하면 100M 배수만 남깁니다
  - `final.pt`와 그 옆의 `tc_state.npz`는 남깁니다

### B2. 시작 (Git Bash, 저장소 폴더에서)

- main 최신 코드에서 장기 실행용 브랜치를 새로 만들어 시작하는 것을 권합니다

```bash
git fetch origin
git checkout -b long500m origin/main    # 브랜치 이름은 자유. main 최신 코드에서 시작
git status --short                      # 비어 있어야 함 (3절)
mkdir -p outputs/long
.venv/Scripts/python.exe -c "import json; c = json.load(open('configs/nt12x6rs_restart100_btc_e100.json')); c.update(total_steps=500_000_000, checkpoint_every=25_000_000, seed=42); json.dump(c, open('outputs/long/run500m.json', 'w'), indent=2)"
git rev-parse --short HEAD > outputs/long/commit.txt
nohup .venv/Scripts/python.exe train.py --config outputs/long/run500m.json --output outputs/long/run500m < /dev/null > outputs/long/run500m.log 2>&1 & disown
```

- 기존 개인 브랜치를 쓰려면, 먼저 main을 병합하고 코드가 main과 같은지 확인한 뒤 시작합니다

```bash
git fetch origin && git merge origin/main
git diff --stat origin/main -- agents boardops.py env.py settings.py train.py evaluate.py tools   # 아무것도 안 나와야 함
```

### B3. 중간에 멈췄을 때

- 마지막 체크포인트 `step_<N>.pt`에서 이어 갑니다
- 그 옆의 `tc_state.npz`가 마지막 저장과 짝이라 TC 통계도 이어집니다

```bash
N=150000000   # 마지막 체크포인트의 스텝
.venv/Scripts/python.exe -c "import json, sys; n = int(sys.argv[1]); c = json.load(open('outputs/long/run500m.json')); c.update(total_steps=500_000_000 - n, seed=43, output_dir='outputs/long/run500m_from%dM' % (n // 1_000_000)); json.dump(c, open('outputs/long/resume.json', 'w'), indent=2)" $N
nohup .venv/Scripts/python.exe tools/resume.py --checkpoint outputs/long/run500m/step_$N.pt --config outputs/long/resume.json < /dev/null > outputs/long/resume.log 2>&1 & disown
```

- 이어 간 실행은 체크포인트 이름이 0부터 다시 시작합니다. 평가할 때 `--step-offset $N`을 붙입니다

### B4. 평가 (학습이 끝난 뒤)

- 학습한 정책 그대로(1-ply)와 2-ply expectimax를 `tools/search_eval.py`로 잽니다
  - 판은 `evaluate.py`와 같습니다 (시드 2026부터, 최대 20,000수). 1-ply 결과는 `evaluate.py`와 판마다 같습니다
  - 탐색은 학습에 쓰지 않습니다. 평가할 때만 켭니다
- **기본은 100판입니다**
  - 1,000판은 100판 결과를 보고 추가 검토가 필요하다고 판단될 때만 돌립니다. 다른 출력 폴더로 돌립니다

```bash
E=outputs/long/run500m_eval
# 1-ply: 체크포인트 전부, 100판
.venv/Scripts/python.exe tools/search_eval.py outputs/long/run500m --depth 0 --jobs 4 --output $E
# 2-ply: 100M 간격, 100판
for s in 100000000 200000000 300000000 400000000; do
  .venv/Scripts/python.exe tools/search_eval.py outputs/long/run500m/step_$s.pt --depth 1 --jobs 4 --output $E
done
.venv/Scripts/python.exe tools/search_eval.py outputs/long/run500m/final.pt --depth 1 --jobs 4 --output $E
```

- 출력
  - 체크포인트마다 `$E/<스텝>_d<깊이>/`: `evaluate.py`와 같은 파일
  - 표: `$E/curve_d0.csv`, `curve_d1.csv`
  - 이미 끝난 평가는 다시 하지 않습니다
- 탐색을 켜면 32768을 만드는 판이 늘어 20,000수에서 잘리는 판이 생길 수 있습니다 (5절). 표의 `truncated`와 화면에 개수가 나옵니다

### B5. 결과 올리기

- 평가 폴더와 실행 정보만 올립니다. 체크포인트는 올리지 않습니다 (4절)

```bash
mkdir -p results/long500m && cp -r outputs/long/run500m_eval/* results/long500m/
cp outputs/long/commit.txt outputs/long/run500m/config.json outputs/long/run500m/run_info.json results/long500m/
git add results/long500m
git commit -m "result: 500M 1-ply and 2-ply evaluations"
git push -u origin long500m     # B2에서 만든 브랜치. 처음 한 번만 -u, 이후에는 git push
```

### B6. 시간 (어림)

| 작업 | 시간 |
|---|---|
| 학습 500M | 100M당 약 5시간 (팀원 컴퓨터) → 약 25시간 |
| 1-ply 100판 | 체크포인트당 1~2분 (4 프로세스) |
| 2-ply 100판 | 체크포인트당 5~10분 (4 프로세스) |
| (필요할 때) 1,000판 | 위의 약 10배 |

- 2-ply는 12×6r에서 수당 약 0.8 ms (1-ply 약 0.2 ms)를 잰 값과, 판당 1만 수 이상으로 추정한 값입니다

---

## C. btd 장기 실행과 btc 마무리 (500M)

### C1. 목적과 설정

- 질문: 고정 학습률 역순 TD(btd)로 학습한 뒤 btc로 마무리하면, 처음부터 btc만 쓴 B보다 32768 벽을 잘 넘고 점수가 높은가
  - B의 학습 로그: 32768을 만든 구간이 100M마다 1, 9, 7, 10, 14개. 마지막 고비(보드 합 31,744)를 넘어선 시도 중 32768까지 간 비율은 0.1~0.6%로 천천히 오름
  - 가설: TC는 같은 국면에서 오차 부호가 섞일수록 학습률을 줄여, 드물게 오는 후반 국면의 학습이 일찍 굳는다. 고정 학습률로 오래 배운 뒤 TC로 수렴시키면 낫다
  - 근거: Guei (2022) 표 42에서 고정 학습률 TD 90% → TC 10%는 1-ply 32768 20.89%, 처음부터 TC는 0%. 부록 A에서 16384 이후만 학습할 때 고정 학습률 TD는 10번 중 10번, TC는 10번 중 3번 32768에 도달
  - p5m 5M (`nt12x6rs_restart100_*`): btd 56,064, btc 59,022, td 53,595. 마지막 네 점(3.5~5M) 평균은 btd 56.1k, btc 53.9k, td 49.7k (btd와 btc는 판정 보류 범위)
- 실행 2개. 학습 시드 42, **체크포인트 25M마다**, 보드 수집(`ntuple_collect`) 켬

| 이름 | 학습 | 설정 |
|---|---|---|
| C-btd | btd 0~500M | `nt12x6rs_restart100_btd_e48` |
| C-mix | C-btd의 400M에서 btc로 100M 이어 학습 (btd 400M + btc 100M) | `nt12x6rs_restart100_btc_e100`, 이어 학습 시드 43 |

- B와 패턴·작은 tuple·restart가 같고 학습 방식만 다릅니다. B, C-btd, C-mix 모두 총 500M입니다
- 400M에서 가르는 이유 (450M 대신)
  - btc 구간 100M에 마지막 고비 시도가 약 2,300번이라, 통과율 2배 차이를 가려낼 수 있습니다. 50M이면 성공이 5~7번뿐입니다
  - btc 구간의 425 / 450 / 475 / 500M 체크포인트로, btc 50M 시점(450M)도 함께 봅니다
- **평가는 두 단계입니다** (C4)
  - 장기 양상: 25M마다 1-ply 100판으로 B(btc)와 C-btd, C-mix의 곡선을 비교합니다
  - 최종 비교: 500M 체크포인트 3개(B, C-btd, C-mix)만 2-ply·3-ply 100판으로 잽니다. 중간 체크포인트의 탐색 평가는 하지 않습니다
- C-mix의 TC 통계는 0에서 시작합니다. btd는 `tc_state.npz`를 만들지 않기 때문입니다. 모든 가중치가 학습률 1.0에서 출발해, 오차 부호가 엇갈리는 만큼 줄어듭니다
- 디스크: C-btd 체크포인트 20개 약 16 GB, C-mix 체크포인트 4개 약 3 GB + `tc_state.npz` 1.6 GB. 중간 체크포인트는 지우지 않습니다 (B1과 같은 규칙)
- btd, 보드 수집, 3-ply는 `HyN` 브랜치에 있습니다. 실행은 `HyN`에서 새로 만든 브랜치에서 합니다 (C2)

### C2. C-btd 시작 (Git Bash, 저장소 폴더에서)

```bash
git fetch origin
git checkout -b long500m_btd origin/HyN   # 브랜치 이름은 자유. btd, 보드 수집, 3-ply가 있는 커밋에서 시작
git status --short                        # 비어 있어야 함 (3절)
mkdir -p outputs/long
.venv/Scripts/python.exe -c "import json; c = json.load(open('configs/nt12x6rs_restart100_btd_e48.json')); c.update(total_steps=500_000_000, checkpoint_every=25_000_000, seed=42, ntuple_collect=True); json.dump(c, open('outputs/long/btd500m.json', 'w'), indent=2)"
git rev-parse --short HEAD > outputs/long/btd500m_commit.txt
nohup .venv/Scripts/python.exe train.py --config outputs/long/btd500m.json --output outputs/long/btd500m < /dev/null > outputs/long/btd500m.log 2>&1 & disown
```

- 확인: `tail -2 outputs/long/btd500m.log`에 판 기록이 나오면 정상. 첫 체크포인트(25M) 뒤에는 `outputs/long/btd500m/`에 `step_25000000.pt`와 `boards.npz`가 생깁니다
- 같은 컴퓨터에서 다른 학습이나 평가가 돌고 있으면 끝난 뒤 시작합니다. CPU를 나눠 쓰면 둘 다 느려집니다 (C3의 C-mix는 예외)
- 중간에 멈추면 B3과 같은 방법으로 이어 갑니다. 이름만 바꿉니다 (`run500m` → `btd500m`). 마지막 체크포인트 옆의 `boards.npz`도 이어 받습니다

### C3. 400M에서 C-mix 시작

- C-btd의 `step_400000000.pt`가 생기면 시작합니다. C-btd는 멈추지 않고 500M까지 둡니다
  - 같은 컴퓨터에서 둘을 동시에 돌려도 됩니다 (메모리 합계 약 4 GB). 둘이 거의 같이 끝납니다
- 시작 체크포인트를 새 폴더로 복사해서 이어 갑니다. 그 폴더에는 `tc_state.npz`도 `boards.npz`도 없으므로, TC 통계와 보드 수집이 btc 구간만으로 새로 시작합니다

```bash
mkdir -p outputs/long/btd400m_start && cp outputs/long/btd500m/step_400000000.pt outputs/long/btd400m_start/
.venv/Scripts/python.exe -c "import json; c = json.load(open('configs/nt12x6rs_restart100_btc_e100.json')); c.update(total_steps=100_000_000, checkpoint_every=25_000_000, seed=43, ntuple_collect=True, output_dir='outputs/long/btd400m_btc100m'); json.dump(c, open('outputs/long/btd400m_btc100m.json', 'w'), indent=2)"
nohup .venv/Scripts/python.exe tools/resume.py --checkpoint outputs/long/btd400m_start/step_400000000.pt --config outputs/long/btd400m_btc100m.json < /dev/null > outputs/long/btd400m_btc100m.log 2>&1 & disown
```

- 체크포인트 이름은 0부터 다시 셉니다: `step_25000000.pt` = 425M, … , `final.pt` = 500M. 평가할 때 `--step-offset 400000000`을 붙입니다
- 확인: `tail -2 outputs/long/btd400m_btc100m.log`에 판 기록이 나오면 정상

### C4. 평가 (두 실행이 끝난 뒤)

- 도구와 판은 B4와 같습니다 (`tools/search_eval.py`, 시드 2026부터 100판, 최대 20,000수)
- **1단계, 장기 양상: 1-ply, 25M마다**
  - C-btd 체크포인트 20개, C-mix 4개(425 / 450 / 475 / 500M)
  - B는 `results/long500m/curve_d0.csv`에 25M마다 이미 있습니다
- **2단계, 최종 비교: 500M 체크포인트 3개만 2-ply·3-ply**
  - C-btd와 C-mix의 `final.pt`를 2-ply(`--depth 1`)와 3-ply(`--depth 2`)로 잽니다
  - B는 2-ply가 `results/long500m/500M_d1/`에 있어 3-ply만 잽니다. B의 `final.pt`는 B를 돌린 컴퓨터의 `outputs/long/run500m/`에 있습니다(다른 컴퓨터에서 평가하면 복사해 옵니다). `results/long500m_btd/btc500m/`에 결과가 이미 올라와 있으면 건너뜁니다
  - 가장 좋은 체크포인트가 아니라 500M으로 고정해 비교합니다. 고르는 데서 생기는 이득이 섞이지 않습니다

```bash
E=outputs/long/c_eval
# 1단계: 1-ply, 25M마다 (폴더를 주면 step_*.pt와 final.pt 전부)
.venv/Scripts/python.exe tools/search_eval.py outputs/long/btd500m --depth 0 --jobs 4 --output $E/btd500m
.venv/Scripts/python.exe tools/search_eval.py outputs/long/btd400m_btc100m --depth 0 --jobs 4 --step-offset 400000000 --output $E/btd400m_btc100m
# 2단계: 500M 3개, 2-ply와 3-ply
for d in 1 2; do
  .venv/Scripts/python.exe tools/search_eval.py outputs/long/btd500m/final.pt --depth $d --jobs 4 --output $E/btd500m
  .venv/Scripts/python.exe tools/search_eval.py outputs/long/btd400m_btc100m/final.pt --depth $d --jobs 4 --step-offset 400000000 --output $E/btd400m_btc100m
done
.venv/Scripts/python.exe tools/search_eval.py outputs/long/run500m/final.pt --depth 2 --jobs 4 --output $E/btc500m
.venv/Scripts/python.exe tools/wall_stats.py outputs/long/btd500m --output $E/btd500m/wall_stats.csv
.venv/Scripts/python.exe tools/wall_stats.py outputs/long/btd400m_btc100m --output $E/btd400m_btc100m/wall_stats.csv
```

- 판정
  - 1-ply 곡선은 점 하나가 ±7~10% 흔들리므로, 100M 구간마다 네 점(예: 425~500M)의 평균으로 비교합니다. C-mix는 425~500M 평균을 같은 구간의 C-btd, B와 비교합니다
  - 500M 3개의 차이가 10% 안쪽이면 판정을 보류합니다. 더 볼 필요가 있으면 500M 3개만 1-ply·2-ply 1,000판을 다른 출력 폴더로 돌립니다 (`--episodes 1000`). 3-ply 1,000판은 체크포인트당 15~20시간이라 하지 않습니다
- `wall_stats.csv`: 학습 로그(`train_episodes.csv`, `train_updates.csv`)를 100M 구간마다 요약한 표입니다. 보드 합 구간별 학습 수, 마지막 고비 시도 수, 32768을 만든 구간 수, 통과율이 나옵니다. C-mix는 btc 구간 100M이 한 줄입니다. 학습 로그(약 50 MB) 대신 이 표만 올립니다

### C5. 결과 올리기

```bash
mkdir -p results/long500m_btd && cp -r outputs/long/c_eval/* results/long500m_btd/
cp outputs/long/btd500m_commit.txt results/long500m_btd/commit.txt
cp outputs/long/btd500m/config.json outputs/long/btd500m/run_info.json results/long500m_btd/btd500m/
cp outputs/long/btd400m_btc100m/config.json outputs/long/btd400m_btc100m/run_info.json results/long500m_btd/btd400m_btc100m/
git add results/long500m_btd
git commit -m "result: btd 500M and btd 400M + btc 100M, 3-ply at 500M with btc 500M"
git push -u origin long500m_btd     # C2에서 만든 브랜치. 처음 한 번만 -u, 이후에는 git push
```

- git에 올라가지 않는 것: `boards.npz`(`.gitignore`), 학습 로그, 체크포인트
  - `boards.npz`와 학습 로그는 압축해 따로 전달합니다. 다음 실험(16384 이후 구간 학습)의 시작 보드로 씁니다

### C6. 시간 (어림)

| 작업 | 시간 |
|---|---|
| C-btd 500M | 약 20~25시간. btc보다 TC 통계 갱신이 없는 만큼 조금 빠를 것으로 봅니다 |
| C-mix 100M | 약 5시간. C-btd의 400M 이후 동시에 돌리므로 전체 기간은 거의 늘지 않습니다 |
| 1-ply 100판, 25M마다 | 체크포인트당 약 20~40초 (4 프로세스, B 실측). C-btd 20개 + C-mix 4개 합쳐 약 10~15분 |
| 2-ply 100판, 500M 2개 | 체크포인트당 약 2~3분 (B 500M 실측 137초) |
| 3-ply 100판 | 체크포인트당 약 1.5~2시간 (4 프로세스). 3개 약 5~6시간 |

- 3-ply는 12×6r 500M 모델에서 수당 약 30 ms(2-ply의 약 40배, 노트북)를 잰 값입니다. 판당 약 1.2만 수, 그리고 팀원 컴퓨터가 약 1.5배 빠르다고 보고 어림했습니다
- 앞부분은 빈칸이 많아 수당 시간이 더 깁니다 (판 앞 1/3 약 40~47 ms, 뒤 1/3 약 16~28 ms)

### C7. 수집되는 보드 (`boards.npz`)

- 학습 중에 둔 실제 보드입니다. 기록은 전이를 읽기만 해서, 가중치와 난수는 켜든 끄든 같습니다 (테스트로 확인)
- 보드는 지수(0 = 빈칸)로 저장하고, 기록한 학습 수를 함께 둡니다. 종류마다 최근 2만 개와 전체 기록 횟수(`<종류>_seen`)가 들어갑니다

| 종류 | 언제 기록 |
|---|---|
| `tile16384` | 판에서 처음 16384가 생긴 보드 |
| `sum24576`, `sum28672`, `sum30720`, `sum31744` | 보드 합이 16384 + 8192, + 4096, + 2048, + 1024에 처음 닿은 보드 |
| `end` | 보드 합 28,672 이상에서 끝난 판의 마지막 보드 |
| `path` | 32768이 생긴 보드와 그 앞 1,023수 (전부) |

- restart 구간은 시작 보드 뒤의 고비를 다시 지나므로 그때마다 기록합니다. 같은 판에서 다시 해 본 시도이기 때문입니다

### C8. B와 비교할 지표

| 지표 | B (btc) | C-btd | C-mix |
|---|---|---|---|
| **3-ply 100판: 500M** | (C4에서 잼) | | |
| **2-ply 100판: 500M** | 280,258 | | |
| **1-ply 100판: 500M** | 213,942 | | |
| 1-ply 100판, 100M 구간 평균 (25M마다 네 점): 25~100 / 125~200 / 225~300 / 325~400 / 425~500M | 125.7k / 157.5k / 185.5k / 188.2k / 208.1k | | 425~500M만 |
| 32768을 만든 구간 수 (100M마다) | 1 / 9 / 7 / 10 / 14 | | 400~500M만 |
| 마지막 고비 통과율 (100M마다) | 0.1 / 0.4 / 0.3 / 0.4 / 0.6% | | 400~500M만 |

- 그림 두 장으로 보입니다
  - 장기 양상: 1-ply, 25M마다. B와 C-btd는 0~500M, C-mix는 C-btd의 400M 점에서 갈라지는 선
  - 최종 비교: 500M 3개 × 1-ply / 2-ply / 3-ply 막대
- B의 아래 두 줄은 B의 학습 로그에 `tools/wall_stats.py`를 돌린 값입니다 (구간마다 시도 760~2,730번)
- 100판 점수 하나는 ±7~10% 흔들립니다. 3-ply 비교는 같은 100판을 두므로 판 운은 비슷하지만, 10% 안쪽 차이는 판정을 보류합니다
- 통과율은 구간마다 성공이 10개 안팎이라, 2배 이상 차이가 날 때 의미 있는 차이로 봅니다. 400~500M 구간에서 B 0.6%와 C-btd, C-mix를 비교합니다
