# n-tuple 실험 안내

n-tuple 계열 실험을 팀원이 같은 방식으로 돌리고 결과를 모으기 위한 문서입니다. 실험은 두 가지입니다.

- 공통 사항(환경, 설정 파일, 규칙, 결과 올리기, 해석)은 1~5절에 한 번만 적습니다
- 실험별 표준은 A, B에 둡니다
- 이 문서 밖의 별도 실험: DQN·CNN 등 학습 시간이 긴 모델과의 비교 (학습 시간 대비 성능, 학습 시간 대비 도달 스텝)

| | A. 5M 조합 표 (`p5m`) | B. 고점 장기 실행 |
|---|---|---|
| 목적 | 개선 기법 × 학습 방식의 빈칸을 체계적으로 채움 | 최고 설정의 최고점과, 탐색을 쓰면 얼마나 오르는지 |
| 규모 | 40칸 × 5M | 1개 × 500M |
| 학습 시드 | 42 | 42 |
| 체크포인트 | 0.5M마다, 평가 뒤 자동 삭제 | 25M마다, 지우지 않음 |
| 평가 | 체크포인트마다 100판 | 100판, 학습한 정책(1-ply)과 2-ply expectimax |
| 도구 | `tools/exp.py` | `train.py`, `tools/resume.py`, `tools/search_eval.py` |
| 결과 폴더 | `results/p5m/<설정 이름>/` (main) | `results/long500m/` (실행 담당자의 브랜치) |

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
- 올리는 명령은 A6, B5절에 있습니다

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
