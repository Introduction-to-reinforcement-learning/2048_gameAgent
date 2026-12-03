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

## 3. 실행

```bash
git pull
.venv/Scripts/python.exe tools/exp.py run <설정 이름>      # configs/<설정 이름>.json
```

- 커밋하지 않은 코드 변경이 있으면 실행하지 않습니다. 결과에 정확한 커밋을 남기기 위해서입니다
- 한 컴퓨터에서 여러 개를 동시에 돌려도 됩니다. 결과는 같고 속도만 달라집니다
- 중간에 멈췄으면 `results/p5m/<설정 이름>/`을 지우고 다시 실행합니다
- 시험 삼아 짧게 돌려 보기: `tools/exp.py run <설정 이름> --test` (2만 스텝, 결과는 `outputs/exp_test/`)

## 4. 결과 올리기

```bash
git add results/p5m/<설정 이름>
git commit -m "result: <설정 이름>"
git push
```

- `results/p5m/<설정 이름>/`에는 실행에 필요한 파일이 모두 생깁니다. `.gitignore`가 지표 파일만 올라가게 걸러 줍니다

| 올라가는 것 (지표) | 올라가지 않는 것 (각자 컴퓨터에 남김) |
|---|---|
| `curve.csv`: 0.5M마다 평균·중앙값·도달률 | `train/final.pt`, `train/tc_state.npz` (진단용으로 보관) |
| `eval/step_*/`: 체크포인트별 판 단위 결과와 요약 | 그림(`*.png`), 로그(`train_log.txt`, `*.log`) |
| `train/train_episodes.csv`, `train_updates.csv`: 학습 판 기록 | `evaluation_config.json` (컴퓨터의 절대 경로 포함) |
| `meta.json`: 커밋, 버전, CPU, 스텝/초, 시각 | 중간 체크포인트 (평가 뒤 자동 삭제) |

## 5. 모아 보기

```bash
.venv/Scripts/python.exe tools/exp.py table     # results/_summary/ 에 table.md, table.csv, curves.png
```

- 표와 그림은 각자 만들어 봅니다. 여러 명이 고치는 파일을 만들지 않으려고 git에 올리지 않습니다

## 6. 규칙

- **설정 파일 하나 = 실험군 하나.** 설정 파일 이름이 모델의 이름입니다
  - 파일에는 기본값과 다른 값만 적습니다
  - 학습 길이와 시드는 적지 않습니다 (표준이 정함)
- 담당은 팀 안에서 나눕니다. 같은 설정을 두 사람이 돌리지 않게 합니다
- 표를 채우는 동안 기존 설정의 동작을 바꾸는 코드 변경은 하지 않습니다
  - 새 기능은 꺼짐을 기본값으로 추가합니다
  - 동작을 꼭 바꿔야 하면 팀에 알리고 표준 이름(`p5m`)을 바꿉니다

## 7. 해석할 때 주의

- 100판 평가 하나의 표준오차는 평균의 약 3~4%입니다
- 학습 시드가 하나라 시드에 따른 차이(약 6~9%)가 점수에 섞여 있습니다
- 그래서 **15% 미만의 차이는 판정을 보류**합니다. 다중 시드 평가는 지금은 하지 않습니다

## 8. 자원 (5M 한 개, 3~4개 동시 실행 기준)

| 망 | 학습 메모리 | 남는 파일 (`final.pt` + `tc_state.npz`) | 시간 |
|---|---|---|---|
| 17×4, 4×6 | 1 GB 미만 | 1 GB 미만 | 20~30분 |
| 8×6 계열 | 약 1.6 GB | 약 1.6 GB | 30~40분 + 평가 약 10분 |
| 12×6 계열 | 약 2.4 GB | 약 2.4 GB | 35~45분 + 평가 약 10분 |
