# [13] 후속 (b13g) — xArm7 이 내려놓은 뒤 안 놓고 멈출 때의 그리퍼 명령

- 질문: xArm7 이 물체를 내려놓은 뒤 안 놓고 멈출 때, 정책이 내는 그리퍼 명령은 무엇인가.
- 바꾸는 것: 없음. 모델·조건은 b13x 그대로, 평가에 스텝별 기록만 추가. 종류: 평가만 · 기록 추가 + 양성 대조.
- 고정: θ0 와 DART θ*(α*=0.2), 조건 v0 (white / panda), seed 7, libero_10 t3·t4·t6 × 초기 상태 0–4, 5스텝 재계획, CONFIG pi05_libero.
- 실험 문장: 비어 있음 — 사용자가 "그냥 시작해" 지시 (2026-12-08). 예상 결과는 사용자가 노션에 적음 (네 가지 중 하나).
- 잡 148020 (ece-agpu7, A100-SXM4-80GB). `$DART_ROOT` = `/var/tmp/pbs.148020.ECE-util1/dart` → `/dev/shm/introai34_dart_148020` 링크 (/var/tmp 여유 5.2G). **잡 끝에 rm -rf.**
- 러너 `run_b13g.sh {prep|stop1|main}`, 진행 `$DART_ROOT/eval/status_b13g.txt`. 신규: `run_b13g.sh`, `b13g_stop1.py`, `b13g_summary.py`. 수정: `eval_xarm7.py` (기본 off 플래그 1개).

## 0. 코드에서 확인한 것 (프롬프트의 이름 대조)

| 프롬프트 | 실제 | 근거 |
|---|---|---|
| 그리퍼 부호 −1 열기 / +1 닫기 | 같음. `XArm7Gripper.format_action` 은 `current_action = clip(current_action + speed·sign(action), −1, 1)` — 부호만 씀 | `src/libero_xarm7/__init__.py:90-96` |
| 그리퍼 목표값 `env.env.robots[0].gripper.current_action` | 같음. xArm7 은 1차원. **Panda 는 2차원 `(−c, +c)`** (robosuite `PandaGripper.format_action`) → 집계에서는 마지막 원소를 쓴다 (닫기 쪽이 +, 두 로봇 공통) | `robosuite/models/grippers/panda_gripper.py:43-` |
| 그리퍼 벌어짐: xArm7 `X.panda_equiv_gripper_qpos(env)`, Panda obs `robot0_gripper_qpos` | 같음. 둘 다 2차원 `(+q, −q)` → 집계에서는 `|[0]|` (패드 간격/2 + 0.0004, m). 환산 함수는 sim 을 읽기만 함 | `src/libero_xarm7/__init__.py:184-207`, `policy_state` 222-227 과 같은 분기 |
| 손끝 위치 obs `robot0_eef_pos` | 같음 (`policy_state` 가 이미 쓰는 키) | `src/libero_xarm7/__init__.py:227` |

## 1. 기록·정의 (본 평가 데이터 전에 commit — 결과를 보고 바꾸지 않는다)

### 기록 (`eval_xarm7.py --step-log-dir <폴더>`, 기본 off)
- 평가 로직·난수·`env.step` 호출 순서는 그대로. 바뀐 줄: `env.step(action_plan.popleft().tolist())` 를 `act = …popleft().tolist(); env.step(act)` 로 나눈 것 (같은 값·같은 순서) + 기록 (읽기만).
- 에피소드마다 `results/<태그>/steplogs/<태그>_t<task>_ep<ep>.jsonl`. 한 줄 = 정책 스텝 1개의 `env.step` **직후**:
  `t` (대기 제외 스텝 번호) / `chunk_first` / `action` (7) / `grip_target` / `grip_qpos` (2) / `eef_pos` (3). 대기 10스텝은 기록하지 않는다.
- 행 수: 실패 에피소드 = JSONL `steps`, **성공 에피소드 = `steps` + 1** (done 이 난 스텝에서 `t += 1` 전에 `break` — `eval_xarm7.py` 의 루프. 그 스텝도 env.step 은 했으므로 기록함).

### 집계 정의 (`b13g_summary.py` 머리말과 같음)
- 부호 s = sign(action[6]) (>0 닫기, <0 열기), 목표값 g = `grip_target` 마지막 원소, 벌어짐 w = `|grip_qpos[0]|`, 손끝 p.
- 멈춤 구간: 시작 스텝 i 에 대해 "i..i+40 의 모든 스텝에서 |p[j] − p[i]| < 1cm" 이면 i 가 조건 만족. 만족하는 i 가 a..b 로 이어지면 구간 = [a, b+40]. (이어지지 않는 두 묶음은 겹쳐도 따로.)
  — "40스텝 동안 1cm 미만" 을 순 이동이 아니라 **구간 시작점에서 1cm 공 안에 머무름** 으로 읽음 (제자리 왕복을 이동으로 치지 않으려고). 내 해석.
- g[a] > 0 → 쥔 채 멈춤, 아니면 연 채 멈춤.
- 쥔 채 멈춤 분류 (위에서부터): 닫기 유지 = 구간 스텝의 80% 이상 s>0 / 열기인데 안 열림 = s<0 이 13스텝 이상 이어진 곳 (구간 안 첫 번째, 시작 r) 이 있고 max(w[r..끝]) − w[a] < 0.005 /
  열렸는데 팔이 안 움직임 = 그런 곳이 있고 w[k] − w[a] ≥ 0.005 인 첫 k 뒤로 구간이 40스텝 이상 남음 / 부호 흔들림 = 그 밖.
- 에피소드 = 가장 긴 멈춤 구간의 분류 (같은 길이면 먼저 나온 것), 없으면 "멈춤 없음". 구간마다 이동 명령 크기 = 액션 앞 3차원 크기의 평균.
- STOP2 2번: xArm7 두 태그의 "쥔 채 멈춤" 에피소드 중 60% 이상이 한 분류면 그 분류, 아니면 "섞임".
- 시험: 가짜 기록 (scratchpad, 닫기 유지·안 열림·열렸는데 안 움직임·흔들림·멈춤 없음 각 1개) 으로 분류·표·그림이 의도대로 나오는 것 확인.

### STOP1 판정 (`b13g_stop1.py`)
- (c) 를 "닫기 부호가 한 번 나온 뒤 열기 부호가 5스텝 이상 이어진 묶음이 있고, 그 5번째 스텝부터 15스텝 뒤까지 안에 w ≥ 0.8 × (에피소드 최대 w)" 로 읽음. 내 해석.
- 부호 확인: 목표값 g 가 부호를 따라 움직이는 비율 (포화 ±1 제외) 도 같이 찍는다.

## 2. 준비 (θ*(α*=0.2) 는 HF 에 없음 → b13x 방식 그대로 다시 합성)
- `run_b13x.sh` 준비 절을 따름: θ0 (GCS) + HF `oneshot_src`·`oneshot_tgt`·`dart_a0.5` (sha256 대조) → `run_dart_merge.sh 0.2` (공식 CPU) → `compare_merge.py dart_a0.5 dart_a0.2 θ0`.
- 통과 기준: b13x 기록 (EXP_B13X_LOG.md:76) **전체 비 0.4117, cos 0.9333** 과 소수 넷째 자리까지 같음 (|차| ≤ 0.0005). b13x 의 0.5 vs 0.4 확인 (0.807·0.977) 은 dart_a0.4 를 안 쓰므로 생략.

### 준비 실행 (12-08 20:50 → 21:51, `run_b13g.sh prep`)
- 서브모듈 59s, `uv sync --python 3.11` + opencv headless 재설치 522s, HF `oneshot_src`·`oneshot_tgt`·`dart_a0.5` 각 약 6분 (sha256 23/23·20/20·24/24 일치), θ0 12G (GCS, 약 26분 — HF 받기와 겹침).
- 합성 `run_dart_merge.sh 0.2`: 21:27 → 21:49, wall 1317s, peak RSS 44.8GiB, 4.9G, rc 0.
- **비례 확인 (A = HF dart_a0.5, B = 새 dart_a0.2): 전체 비 0.4117, cos 0.9333** (vision 0.409/0.955, vlm 0.413/0.919, expert 0.411/0.951) — b13x 기록과 모듈별 값까지 같음 → 통과.
- 정리: dart_a0.5·oneshot_src·oneshot_tgt 삭제 (HF 에 있음). 남긴 것 θ0, dart_a0.2. `$DART_ROOT` 28G.
- libero venv·OSMesa 는 같은 잡에서 앞서 (oracle t0 check0 재생성 때) 만든 것 그대로: `~/venvs/dart-libero-requirements.txt`, torch 2.1.0a0+32f93b1 이미지 것.

## 3. STOP1 (12-08 21:51 → 21:54, `run_b13g.sh stop1`, 태그 `b13g_s1_dart_t2`)
DART θ*(0.2) · XArm7 · libero_10 t2 × 초기 상태 0–1, 기록·영상 켬. wall 141s.

| 기준 | 결과 |
|---|---|
| (a) 1개 이상 성공, errors 0 | 2/2 성공, errors 0 → 통과 |
| (b) 기록 행 수 = steps | ep0 249행 / steps 248, ep1 220행 / steps 219 — 둘 다 성공이라 +1 (1절 설명대로) → 통과 |
| (c) 닫기 뒤 열기 5스텝 → 15스텝 안에 벌어짐 80% | ep0: 열기 묶음 [91, 199] → 스텝 99 에 43.0mm (최대 44.2mm). ep1: 열기 묶음 [90, 94] → 스텝 102 에 42.9mm (최대 44.0mm) → 통과 |
| (d) 비례 확인 = b13x 값 | 0.4117 / 0.9333 → 통과 |

- 부호 확인: 목표값 (`current_action`) 이 액션 부호를 따라 움직인 비율 1.00 (두 에피소드, 포화 제외), 범위 [−1, 1]. 부호 0 인 스텝 없음. → **−1 열기 / +1 닫기 해석이 실제 기록과 맞음.**
- 벌어짐 (환산 qpos[0]) 범위: ep0 12.7~44.2mm, ep1 6.9~44.0mm.
- → **STOP1 자동 통과**, 본 단계 진행.
