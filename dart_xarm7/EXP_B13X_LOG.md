# [13] 확장 B·C (b13x) — Spatial 에서 만든 DART 를 다른 suite 에서 평가

[13] Baseline v2 (`EXP_B13_LOG.md`, 표 1·2) 의 확장. 표 3 (확장 B, Goal) 은 [13] 에서 등록만 해 두고 돌리지 않았던 것.

- 실험 문장: 빈칸 그대로 — 사용자가 "실험문장 무시하고 바로 시작해줘" 지시 (2026-12-01). 판정은 카드 기준 그대로.
- 질문: Spatial t0 시연 1쌍으로 만든 DART (δ·α* 그대로) 가 다른 종류의 task (Goal, Object, LIBERO-10) 에서도 zero-shot 보다 높은가?
- 바꾸는 것: 평가하는 suite 하나 — Spatial → Goal (등록된 표 3), 이어서 Object·LIBERO-10·남은 task (넓히기).
- 고정: 모델 ([13] 의 θ0, θ*(α*=0.2), 참고 θ*(α=0.4); 새로 고르는 것 없음), 조건 v0, seed 7, 클라이언트 5개, 같은 (task, 초기 상태) 짝 비교.
- 예상: H1 (δ 가 task 종류를 넘어 옮겨짐) 이면 Goal 에서 DART(α*) − zero-shot ≥ +5%p 이고 짝 95% CI 가 0 위 / H2 (Spatial 식 집어 옮기기에만 통함) 면 그 기준 미달 또는 역효과. 크기 예상 +5~15%p (근거 약함).
- 판정 (suite·블록마다, 미리 정한 기준): 대조군 통과 = θ0·Panda ≥ 90% / 지지 = 차이 ≥ +5%p 이고 짝 CI 하한 > 0 / 역효과 = 차이 ≤ −5%p 이고 CI 상한 < 0 /
  효과 없음 = |차이| < 1.5%p / 그 밖 = 판단 불가. zero-shot ≥ 90% = '천장', < 5% = '바닥'. **카드 가설은 Goal 표 3 의 판정으로만** (지지 = H1, 역효과·효과 없음 = H2, 판단 불가는 그대로).

## 0. 사용자 수정 (2026-12-01, 시작 전)

- **모든 평가를 영상 전부 저장** (`--save-all-videos`). 프롬프트 처음 판은 task 마다 1개였으나, "평가 영상은 꼭 다 저장" 을 놓친 것이라 고침.
- **태그가 끝날 때마다 영상을 HF `b13x/videos/<태그>/` 에 올린다** (프롬프트: 블록마다 — 더 자주 올려도 같은 취지. 마지막에 한꺼번에 올리다 실패하면 다 잃음).
- **HF 가 실패하면 아무것도 지우지 않는다.** 러너는 실패를 `$DART_ROOT/eval/b13x_hf_failed.txt` 와 status 에 남기고 계속하며, STOP2·STOPPED 때 보고. 잡을 끝내기 전에 사용자 확인.
- HF 자리 만들기: 사용자가 "예전 체크포인트 (`dart_a0.8`, `dart_a1.0`, 재합성 가능, 개당 약 5GiB) 를 지울지는 네가 정해" 라고 함.
  확인 결과 (12-01 13:4x) **두 체크포인트는 HF 에 없다** (11-27 정리 때 빠짐). HF 는 59.24 GiB (큰 것: `b13f1/a2·a4·a6` 각 14.69 GiB, 루트 `oneshot_src`·`oneshot_tgt`·`dart_a0.5` 각 4.90 GiB).
  영상은 전부 합쳐도 1 GiB 안쪽으로 예상. 막히면 지울 후보를 정하기 전에 보고한다 (러너는 아무것도 지우지 않음).

## 1. 환경 (2026-12-01, 잡 144501.ECE-util1, ece-agpu14, A100-SXM4-80GB)

- 이 잡에서 하던 [16] (b16) 은 사용자 지시로 13:39 에 중단 (`EXP_B16_LOG.md`), [15] (b15) 는 STOP1 2번에 대한 사용자 결정 대기 중 (돌리지 않음). 같은 노드의 다른 평가 없음 → PORT 9100.
- 잡 끝: stime 11-30 20:28:26 + walltime 72:00:00 = **12-03 20:28** (`$DART_ROOT/eval/b13x_job_end.txt`).
- 체크포인트:
  - θ0 (`$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero`): 이 잡에서 [15] 준비 때 받았다가 params 를 지웠음 → 다시 받음 (`maybe_download` 는 폴더만 있으면 받지 않으므로 폴더째 지우고).
  - `dart_a0.4` (`$CK` = `/dev/shm/introai34_dart_144501/ckpts`): **이 잡에서 12-01 01:52 에 합성** ([15] 준비, `run_dart_merge.sh 0.4`, END rc=0). 1단계 단위 시험 기록과 출력 20개가 소수 5자리까지 같음 (EXP_B15_LOG.md 6절).
  - `dart_a0.2` (α*): 없음 → HF `oneshot_src`·`oneshot_tgt` (LFS sha256 대조) 를 받아 `run_dart_merge.sh 0.2` (CPU, 평가와 겹치지 않게).
  - `dart_a0.5`: HF 루트에 다시 올라와 있음 (사용자) → 받아서 비례 확인에 쓰고 지운다.

## 2. 구현 (새 파일만: `run_b13x.sh`, `b13x_prep.py`, `b13x_summary.py`, 이 로그. 기존 파일 무수정, b13_ 결과는 읽기만)

- `run_b13x.sh`: `run_b13.sh` 의 틀 (check·pick 은 그대로 복사, ev/run1/merge/gitc) + run1 에 SUITE 인자. 평가는 `run_eval_model.sh` (서버 `serve_ckpt.py`, 클라이언트 `eval_xarm7.py`) 에
  `SUITE=<suite> EVAL_EXTRA_ARGS=--save-all-videos NCLIENT=5`. 기대 행 수 = task 수 × TRIALS. 최대 스텝은 `eval_xarm7.py` 의 MAX_STEPS 그대로 (goal 300, object 280, 10 520, spatial 220).
- `b13x_prep.py`: 정책 없이 Panda env 와 xArm7 env (eval 과 같은 `OffScreenRenderEnv`, 256px, seed 7) 에 같은 초기 상태를 놓고 (xArm7 은 `X.transfer_init_state`) 대기 10스텝.
- `b13x_summary.py`: `b13_summary.py` 와 같은 통계 (Clopper–Pearson, task 층화 짝 부트스트랩 1만 번 `default_rng(0)`, McNemar 정확 양측), 태그마다 행 수·errors·중복·(task, episode) 집합·robot assert.

## 3. 규칙 — 새 suite 데이터를 보기 전에 정한 것 (프롬프트가 정하지 않은 세부)

- 비례 확인: `dart_a0.4` 는 [13] 의 것을 다시 합성한 것 (이 잡 01:52) 이므로 "새로 합성한 경우" 로 보고 STOP1 (b) 를 적용 —
  `compare_merge.py dart_a0.5 dart_a0.4 θ0` 의 모듈별 줄을 합산한 전체 비 0.807 ± 0.01, cos 0.977 ± 0.01. `dart_a0.2` 는 같은 방식 (A = dart_a0.5) 으로 값만 기록.
- 준비 확인: "시작 장면" = 대기 10스텝 뒤 (정책이 처음 보는 장면). (c) 는 두 env 의 물체 free joint 이름 집합이 같고, 각 물체 위치 차이가 모두 1cm 이내. 대기 10스텝 동안 물체가 움직인 거리는 기록만.
  task 통과 = 초기 상태 0·25 둘 다 (a)(b)(c) 통과. suite 통과 = 10 task 전부.
- 블록 예상 시간 = 태그 3개 × 에피소드 수 × (새 suite 최대 스텝 × 앞 블록의 평균 실행 스텝/최대 스텝 비) × (앞 블록의 wall 초 / 실행 스텝 합) + 태그당 2분.
  첫 블록의 "앞 블록" = 1단계 Goal 태그 4개. 남은 시간 < 예상 × 1.3 이면 그 블록을 시작하지 않고 STOP2.
- 블록의 Panda 비율 규칙은 그 블록의 `_panda` 태그로 (< 70% → xArm7 태그 안 돌림, 70~90% → '대조군 미달, 해석 보류').
- Holm 보정: Goal (표 3 의 DART(α*) − zero-shot)·Object·LIBERO-10 중 실제로 있는 검정만 (몇 개로 보정했는지 표에 적음).
- 표 5 의 Spatial 행: t1·3·5·7 = `b13_panda` / `b13_theta0` / `b13_dart_main` (50회), t0·2·4·6 = `b13_cal_theta0` / `b13_cal_a0.2` (20회, Panda 칸 비움, t0 = '적응 task'), t8·9 = 2단계 `spr` 블록.
- 무효 재실행 `_r2` 는 errors ≠ 0 또는 행 수 불일치에만. 성공률을 보고 다시 돌리지 않는다.

## 4. 예상 소요

- 준비: θ0 받기 약 13분 + HF 3개 약 10분 (준비 확인과 겹침), 준비 확인 약 10분, 합성 0.2 약 25~30분, 비례 확인 2번 약 10분.
- STOP1 20 에피소드 약 5분. 1단계 800 에피소드 약 3~3.5시간. 2단계 약 9~11시간. 합계 약 14~16시간 (잡 끝까지 약 54시간).

## 5. 진행 기록

### 12-01 13:39–13:45 시작
- 13:39 [16] 중단 (사용자 지시), 13:43 사전 등록 commit `e2fe018` (러너·준비 확인·집계·이 로그 머리말; 새 suite 데이터 전). 13:45 러너 시작 (남은 walltime 3,282분).
- 집계 스크립트는 사전 등록 전에 기존 Spatial 결과만으로 한 번 돌려 task 지도의 Spatial 행이 [13] 값과 같게 나오는 것을 확인 (결과 파일은 지우고 commit).

### 12-01 13:45–13:51 준비 확인 (`b13x_prep.py`, 정책 없음) → **세 suite 30 task 모두 통과**
- 모든 task·초기 상태 (0, 25): 빠진 조인트 0, IK 위치 오차 ≤ 1.66e-6 m, 회전 ≤ 5.5e-6 rad, 대기 10스텝 뒤 물체 위치의 Panda–xArm7 차이 0.00 cm (출력 소수 둘째 자리; 물체 2~8개).
  → `libero_goal=OK libero_object=OK libero_10=OK`. task 당 10~15초. 결과 `results/b13x_prep.json`, 시작 장면 `renders/b13x_prep/<suite>_t<k>.png` (30장, 7.7MB).
- 관찰 (기록): 대기 10스텝 동안 물체가 움직인 거리 최대가 두 로봇에서 똑같이 크다 — Goal 7.16 cm (모든 task 같은 장면), Object 3.96 cm, LIBERO-10 0.39~7.24 cm.
  초기 상태 파일의 물체가 살짝 떠 있다가 내려앉는 것으로 보임 (추정, 두 로봇에서 같으므로 비교에는 영향 없음). Spatial 은 재지 않음.
- `renders/` 는 저장소 `.gitignore` 대상이라 시작 장면 그림은 commit 되지 않음 (그래서 13:51 의 준비 확인 commit 이 실패, `b13x_prep.json` 은 스테이징되어 다음 commit 에 들어감). 그림은 결과 페이지·HF 에 따로 올린다.

### 12-01 13:45–14:40 체크포인트·비례 확인·STOP1
- θ0: 13:45 → 14:13 다시 받음 (12G, `/var/tmp`). HF `dart_a0.5` 24/24·`oneshot_src` 23/23·`oneshot_tgt` 20/20 LFS sha256 일치 (hf-xet 끔).
- `dart_a0.4`: 이 잡 12-01 01:52:22 합성 ([15] 준비), merge_config timestamp 11-30 16:52:12 UTC. 그대로 씀.
- **합성 α=0.2: 14:13:15 → 14:34:36 `END rc=0 wall=1281s peak_rss=45.1GiB size=4.9G`** (`run_dart_merge.sh 0.2`, 평가와 겹치지 않음).
- **비례 확인 (A = HF dart_a0.5, B = dart_a0.4): 전체 비 0.8070, cos 0.9770** — [13] 의 0.807·0.977 과 소수 셋째 자리까지 같음 → 통과 (모듈별: vision 0.802/0.982, vlm 0.809/0.972, expert 0.807/0.986).
  이 잡에서 다시 합성한 `dart_a0.4` 가 [13] 의 것과 같은 θ* 라는 직접 근거.
- 비례 기록 (A = HF dart_a0.5, B = dart_a0.2; 값만): 전체 비 0.4117, cos 0.9333 (vision 0.409/0.955, vlm 0.413/0.919, expert 0.411/0.951). 0.2/0.5 = 0.4 에 가깝다.
- 14:37 정리: `dart_a0.5`·`oneshot_src`·`oneshot_tgt` 삭제 (HF 에 있음). 남은 것: θ0 (`/var/tmp`, 여유 16G), `dart_a0.2`·`dart_a0.4` (`/dev/shm`).
- **STOP1** (14:37–14:40): `b13x_s1_dart_sp` (DART α*=0.2, Spatial t1·t3 × 10, 클라이언트 5개, 영상 전부) **20/20** (t1 10, t3 10), errors 0, 189초.
  영상 20개 HF `b13x/videos/b13x_s1_dart_sp` 20/20 크기 일치. → (a) 20 ≥ 17 · (b) 비례 확인 통과 · (c) libero_goal 10 task 통과 (object·10 도 통과) → **STOP1 자동 통과.** commit `ddb0ed5`.
- 14:40:39 1단계 시작 (`b13x_goal_panda`).
