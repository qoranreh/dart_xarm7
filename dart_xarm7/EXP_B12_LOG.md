# [12] DART + ECG — 1단계 로그 (b12)

구현 → STOP1 (단위 시험) → 보정 task 묶음 수집 → 분류기 → STOP2 (AUC 판정). 가이던스를 켠 로봇 평가·w 선택·보고 task 는 이 단계에 없음.

- 실험 문장 (사용자, 2026-11-29): "DART로 가중치를 먼저 옮겨 xArm7에 맞는 행동이 '뽑을 수 있는 범위' 안에 들어오게 한 뒤, 가중치는 고정하고
  ECG(분류기 guidance)로 그 안에서 성공 쪽만 고른다. 성공률이 이미 올라가 있으니 ECG에 필요한 실행 수가 줄어든다."
  → H1/H2 갈림이 문장에 없어 판정은 카드 기준을 그대로 씀.
- 질문: θ*(DART, t0 적응, α=0.4) 가 xArm7 에서 낸 0.5초 행동 묶음(10×7, 정규화 공간)만 보고 그 에피소드의 성공/실패를 가를 수 있나.
- 고정: 보정 task t0·t2·t4·t6 × 초기 상태 0–49 × 2번 (rep1 = 서버 --seed 0, rep2 = --seed 1) = 400 에피소드, 조건 v0, 클라이언트 seed 7, 추론 설정, 분류기 구조·학습 설정.
- 예상: H1 이면 공통 구간 AUC(t=0.1) ≥ 0.60 & 95% CI 하한 > 0.50 / H2 면 0.55 미만이거나 CI 가 0.50 포함.
- 판정 (미리 정한 기준): 신호 있음(H1) = 주 지표 ≥ 0.60 & CI 하한 > 0.50 & task 하나 빼기 AUC 의 CI 하한 > 0.50 인 task ≥ 1 /
  전이 불확실 = 앞 둘만 / 신호 없음(H2) = 주 지표 < 0.55 또는 CI 가 0.50 포함 / 그 밖 = 판단 불가 (더 모아 다시 재지 않음).

## 1. 환경 (2026-11-29, 잡 143760.ECE-util1, ece-agpu4, A100-SXM4-80GB)

- 큐: 프롬프트는 A6000 으로 충분하다고 했으나 A6000 대기가 밀려 사용자가 이 A100 잡에서 하기로 함 ("큐 지침은 무시").
- 저장 공간: `/var/tmp` 여유 5.4G (99%), `/dev/shm` 여유 28G (98%, 다른 사용자 981G). b13 복원 실측 47G 는 한 번에 못 둠.
  → `DART_ROOT -> /dev/shm/introai34_dart_143760` (**잡 끝에 rm -rf**), 체크포인트는 단계적으로 (사용자 승인 "대체안대로 해줘"):
  1. 환경만 먼저 복원 (restore_env.sh 의 repo·osmesa·uv_sync·libero_venv 함수 그대로, θ0·HF 체크포인트 단계는 뺌).
  2. θ0 (fp32 11.58G) 를 받은 뒤 `convert_ckpt_bf16.py` 로 제자리 bf16 변환 (4.9G). DART 로더·서빙 모두 `restore_params(dtype=bfloat16)` 로 읽으므로
     합성 입력은 비트 단위로 같다 (2026-10-07 θ0 로 검증: `bf16_equiv_test.py`). 변환 스크립트가 저장 뒤 다시 읽어 비트 비교.
  3. oneshot_src (4.9G) 는 `/dev/shm`, oneshot_tgt (4.9G) 는 합성 동안만 홈 임시 폴더 `~/b12_tmp_ckpts` (홈 18G → 23G) → 합성 직후 둘 다 삭제 (HF 에 있음).
- HF 루트 `dart_a0.5` 는 11-27 정리 때 빠져 있음 (사용자가 다시 올릴 예정) → 비례 확인은 올라온 뒤에 (러너가 HF 에서 받아 비교 후 삭제).
- 홈 18G (11-29 01:3x `du -sh ~`; `.singularity` 9.2G).

## 2. 구현 (새 파일만; 기존 파일·`$DART_REPO` 의 openpi 원본은 고치지 않음)

| 파일 | 내용 |
|---|---|
| `serve_ecg.py` | `serve_ckpt.py` 와 같은 `create_trained_policy` 경로. A1 `actions_norm` (10×7 float32) 응답 추가, A2 가이던스 (`--clf --w`, 기본 꺼짐), A3 `--seed`. `--selftest <json>` = STOP1 1~5번 |
| `eval_xarm7_chunks.py` | `eval_xarm7.py` 복제 + `--chunks-dir` (에피소드마다 npz) |
| `run_eval_ecg.sh` | `run_eval_model.sh` 복제 (서버·클라이언트 이름, `SERVE_EXTRA_ARGS`, `--chunks-dir` 만 다름) |
| `ecg_clf.py` | 분류기 ℓ_φ(x_t, t) (순수 JAX) + 학습 (5-폴드, task 하나 빼기, 기록용 변형, 최종) |
| `ecg_auc.py` | 점수 계산·AUC·부트스트랩·판정·표·그림 |
| `run_b12.sh` | 러너 (run_b13.sh 틀: H, CK, T0, exp6_env v0, MESA_SHADER_CACHE_DIR 잡 로컬, ev()·check(), 끝난 단계 건너뜀, meta.txt) |

근거 (코드 위치, `$DART_REPO/src/openpi`):
- `policies/policy.py:92-102` — `Policy.infer` 는 `self._sample_actions(...)` 결과 (1×10×32, 정규화 공간) 에서 batch 0 을 꺼내 `_output_transform` 에 넣는다.
  `serve_ecg.EcgPolicy` 는 `policy._sample_actions` 를 감싸 그 반환값을 붙잡고 `[0, :, :7]` 을 `actions_norm` 으로 넣는다. `actions` 는 그대로.
- `serving/websocket_policy_server.py:55-72` — handler 는 async 루프 안에서 `self._policy.infer(obs)` 를 **동기로** 부른다 → 클라이언트가 5개여도 한 번에 하나만 처리, 값이 섞이지 않음.
  `EcgPolicy.infer` 는 호출 전에 붙잡은 값을 비우고 호출 뒤 비어 있지 않은지 assert.
- `models/pi0.py:217-279` — `Pi0.sample_actions`. `serve_ecg._sample_ecg` 는 그 복사본이고 `return x_t + dt * v_t, time + dt` 앞에 가이던스 블록 (v_t 의 앞 7칸만) 과
  걸음별 기록 (‖v‖, ‖δv‖, 상한 여부 — 단위 시험용) 이 들어간 것만 다르다. `type(model).sample_actions_ecg = …` 로 실행 중에 붙이고 `nnx_utils.module_jit` 로 `policy._sample_actions` 에 끼움.
  분류기 가중치·w 는 `policy._sample_kwargs` (`clf`, `w`).
- `policies/policy.py:65,75` — `self._rng = rng or jax.random.key(0)`, 호출마다 split → `--seed` 는 `policy._rng = jax.random.key(seed)` (0 이면 기본과 같음). 웜업 3번도 serve_ckpt.py 와 같음.
- `transforms.py:175-` — 역정규화 `(ã + 1)/2 · (q99 − q01 + 1e-6) + q01`, pi05_libero 는 `extra_delta_transform=False` (`training/config.py:765`) 라 델타 그대로.

`eval_xarm7.py` → `eval_xarm7_chunks.py` diff (전부):

```diff
9a10,12
>   4. [12] ECG (eval_xarm7_chunks.py = eval_xarm7.py 복제): --chunks-dir 를 주면 에피소드마다 npz 하나를 쓴다 —
>      actions_norm (N×10×7, 서버 serve_ecg.py 가 응답에 넣는 정규화 공간 묶음), t_call (N, 호출 시점의 env 스텝 = 대기 10스텝 뺀 값),
>      task_id, episode, success, steps. N = 그 에피소드의 infer 호출 수. 그 밖의 동작은 eval_xarm7.py 와 같다.
55a59
>     chunks_dir: str = ""  # [12] 에피소드별 묶음 npz 를 둘 폴더 (서버가 serve_ecg.py 여야 함)
73a78,79
>     if args.chunks_dir:
>         pathlib.Path(args.chunks_dir).mkdir(parents=True, exist_ok=True)
98a105
>         ep_chunks, ep_tcall = [], []
114c121,125
<                     chunk = client.infer(element)["actions"]
---
>                     resp = client.infer(element)
>                     chunk = resp["actions"]
>                     if args.chunks_dir:
>                         ep_chunks.append(np.asarray(resp["actions_norm"], np.float32))
>                         ep_tcall.append(t - args.num_steps_wait)
129a141,144
>         if args.chunks_dir:
>             np.savez(pathlib.Path(args.chunks_dir) / f"t{task_id}_ep{ep}.npz",
>                      actions_norm=np.stack(ep_chunks) if ep_chunks else np.zeros((0, 10, 7), np.float32),
>                      t_call=np.asarray(ep_tcall, np.int32), task_id=task_id, episode=ep, success=bool(done), steps=rec["steps"])
```

`run_eval_model.sh` → `run_eval_ecg.sh`: 머리말 주석, `serve_ckpt.py` → `serve_ecg.py … ${SERVE_EXTRA_ARGS:-}`, `eval_xarm7.py` → `eval_xarm7_chunks.py --chunks-dir "$EV/chunks"` 세 곳.

## 3. 분석 규칙 — 데이터 수집 전에 정한 것 (프롬프트가 정하지 않은 세부를 여기서 고정, AUC 를 보고 바꾸지 않음)

- 분류기: 프롬프트 구조 그대로 + 평균 내기 전 마지막 LayerNorm (pre-LN 표준). 파라미터 **828,801** (chunk) — 7→128 선형 1,024 + 위치 1,280 + t-MLP 33,024 + 블록 4×198,272 + LN 256 + 머리 129.
  t 임베딩은 openpi `posemb_sincos` 와 같은 식 (min_period 4e-3, max_period 4.0) → 선형·swish·선형. weight decay 는 전 파라미터. 초기화 시드 0.
- 배치 512 = A 256 (라벨 0) + B 256 (라벨 1). A·B 각각 "task 균등 → 그 task 의 묶음 균등" 을 가중 추출로 구현 (그 집합에 묶음이 있는 task 만).
- 검증: 학습 쪽 (task, 초기 상태) 묶음의 10% 를 task 마다 뗀다 (시드 0). 검증 loss = 고정 표본 8×512 (같은 추출 방식, 같은 난수 key). 20,000 스텝까지 돌리고 1,000 스텝마다 본 것 중 최저 지점의 가중치.
- 폴드: task 마다 초기 상태 50개를 섞어 (시드 0) 5개로 고르게. rep1·rep2 는 (task, 초기 상태) 가 같으므로 같은 폴드.
- 점수 ε: `default_rng(12)` 로 묶음마다 1개, 모든 t·모델에서 같은 ε. t_call = infer 호출 시점의 env 스텝 (대기 10스텝 제외, 0·5·10…).
- 공통 구간: task 별 성공 에피소드 `steps` 중앙값 (rep1+rep2 전체) 보다 **작은** t_call 만. 경계는 원자료로 고정 (부트스트랩에서 다시 계산하지 않음).
- AUC: 묶음 단위, 폴드 밖 점수를 task 별로 모아 계산 (동점 0.5). 주 지표 = 판정 대상 task (실패·성공 에피소드 각 8개 이상, 100 에피소드 기준) 의 평균.
- CI: task 안에서 (task, 초기 상태) 50묶음을 복원추출 2,000번 (시드 0), 95% 백분위. 모든 지표가 같은 재표본을 씀. 주 지표 CI = 재표본마다 판정 대상 task 평균.
- 기록용 변형: 과거 40걸음 토큰 = 선형([행동 7, 마스크 1]) + 위치 임베딩 40개, 주의 마스크 없음, 전체 토큰 평균. ① 과거만 ② 과거 40 + 지금 묶음 10 (묶음에만 노이즈).
- 구간별 AUC (t_call 0–39 / 40–79 / 80–119 / 120+) 와 전체 구간 AUC 는 공통 구간 제한 없이 계산 (기록용).

## 4. 진행 기록

### 11-29 01:36–01:50 환경 복원 (체크포인트 제외)
- `scratchpad/b12_restore_env.sh` = restore_env.sh 의 함수 정의를 그대로 읽어 `repo → osmesa(백그라운드) → uv_sync → libero_venv` 만 실행. 상태 파일은 같은 자리 (`$DART_ROOT/logs/restore/status.txt`).
- repo 58s · uv_sync 301s · libero_venv 382s · osmesa 769s, 전부 rc=0. 01:49:52 `ENV_DONE` — 11G 사용 (dart 9.3G, uv-cache 835M, conda-pkgs 377M, osmesa 214M, venvs 39M), `/dev/shm` 여유 18G.
- 평가 venv torch = 이미지 `2.1.0a0+32f93b1` (`/usr/local/lib/python3.10/dist-packages/torch`). dart venv: optax 0.2.4, matplotlib 3.10.3.

### 11-29 01:52–02:02 분석 코드 예행 (가짜 데이터, 로봇·체크포인트 없음)
- `scratchpad/synth_make.py` 로 같은 형식의 가짜 `chunks.npz` 2개 (400 에피소드, 11,271 묶음, 실패 에피소드에만 0번 차원 +0.25) → `ecg_clf.py --max-steps 2000` 18개 학습 → `ecg_auc.py`.
- 끝까지 돎: 표·json·그림 생성, 심은 신호를 찾음 (가짜 데이터 주 지표 0.827 — 실제 결과와 무관). 속도: chunk 모드 1,000 스텝 ≈ 2초, hist 모드 ≈ 5.5초 → 본 실행 18개 ≈ 25분 예상.
- 판정 대상 task 가 없는 task (실패 0) 는 AUC 칸이 "–" 로 나오는 것 확인.

### 11-29 01:53– 러너 `run_b12.sh` (setsid nohup, 진행 `$DART_ROOT/eval/status_b12.txt`)
- 01:53:10 시작. θ0 받기 01:53 → 02:06 (11.58G). bf16 변환 02:06:13 → 02:07:38: `11.58 → 4.90 GiB, 배열 51개 / 값 3.35B, 다른 배열 0개` (`[bf16] OK`), 여유 13G.
- 02:12:49 oneshot_src 63/63 파일 크기 일치 True (4.90G, `/dev/shm`).
- **02:17:32 멈춤 — oneshot_tgt 받기 실패, `/dev/shm` 100% (여유 4K).** 원인: hf-xet (huggingface_hub 0.32.3 + hf-xet 1.1.2) 이 받는 양만큼
  `$HF_HOME/xet` (= `/dev/shm/…/hf-home/xet`) 에 조각 캐시를 한 벌 더 쌓음 (7.5G: src 4.9G + tgt 받던 2.6G). tgt 자체는 홈으로 가고 있었지만 캐시가 `/dev/shm` 을 채움.
  약 5분 (02:12~02:17) 동안 노드 공용 `/dev/shm` 이 가득 찼음 — 다른 사용자 잡에 영향이 있었을 수 있음 (확인 불가).
  조치: 02:18 `hf-home/*` 삭제 (여유 7.5G 로 회복), `run_b12.sh` 의 `hf_env` 에 `HF_HUB_DISABLE_XET=1` 추가 (일반 HTTP, 캐시 사본 없음; `huggingface_hub/utils/_runtime.py:158`).
  b13·b13f1 복원이 47G 였던 것도 같은 캐시가 포함된 값으로 보임 (추정: 체크포인트 3개 14.7G 만큼).
- 02:18:48 다시 띄움. 02:20:55 oneshot_tgt 58/58 "크기 일치 True" → 합성 시작 → **02:21:35 합성 실패 (rc=1, 40초)**:
  `ZSTD_decompressStream() failed: Unknown frame descriptor` (oneshot_tgt 의 `params…/mlp_1.gating_einsum`). 원인: 02:17 에 받다 만 파일이 홈 임시 폴더에
  크기만 채워진 채 (겉보기 4.9G, 실제 3.9G) 남았고, 다시 받을 때 그대로 완료로 처리됨 — `fetch_ckpts_hf.py` 의 대조는 크기만 봄. 합성 출력은 만들어지지 않음.
  조치: `~/b12_tmp_ckpts` 삭제, `run_b12.sh` 에 `hf_sha` (LFS 파일 내용의 sha256 을 HF 메타데이터와 대조) 추가 — src·tgt 모두 합성 전에 확인, tgt 는 항상 빈 폴더에서 받음.
- 02:22:55 다시 띄움. oneshot_src sha256 23/23 일치 → oneshot_tgt 빈 폴더에서 다시 받음 (02:29:36, 58/58 크기 일치, 홈 18G → 23G) → sha256 20/20 일치.
- **합성 α=0.4: 02:30:41 → 02:52:49 `END rc=0 wall=1328s peak_rss=44.5GiB size=4.9G`** (`run_dart_merge.sh 0.4`, 입력 θ0 bf16 / src `/dev/shm` / tgt 홈 임시).
  02:52:55 oneshot_src·oneshot_tgt·`~/b12_tmp_ckpts` 삭제 (홈 18G 로 복귀, `/dev/shm` 여유 7.2G).

### 11-29 02:52–02:54 STOP1 단위 시험 (`serve_ecg.py --selftest`, θ* = dart_a0.4, 관측 = 시드 고정 무작위 이미지 3개, noise = default_rng(0) 10×32)

| # | 항목 | 결과 | 기준 | 판정 |
|---|---|---|---|---|
| 1 | 동등성: serve_ckpt 방식 vs serve_ecg (가이던스 꺼짐) `actions` 최대 차이 | **0** | = 0 | 통과 |
| 2 | 정규화 왕복: `actions_norm` 을 q01/q99 로 역정규화 vs `actions` | **0** (모양 10×7) | ≤ 1e-5 | 통과 |
| 3 | w=0 (무작위 초기화 분류기) vs 꺼짐 | **0.0459** (정규화 공간 0.0460) | ≤ 1e-4 | **미달** |
| 4 | 부호: 가짜 분류기 ℓ = 0번 차원 평균, w=2, noise 10개 | **10/10** 에서 0번 차원 평균 증가, ‖δv‖ − 0.2‖v‖ 최대 1.9e-7, 기록 경로 = 서빙 경로 (차이 0) | ≥ 9/10, ≤ 1e-6 | 통과 |
| 4' | 상한이 걸린 걸음 비율 (기록) | 32% — 걸음별 [1, 1, 1, 0.2, 0, 0, 0, 0, 0, 0] (time 1.0·0.9·0.8 에서 항상, 0.7 에서 20%) | – | – |
| 5 | 지연: 꺼짐 / 켜짐 (진짜 구조 분류기, w=2) | 54.7 / 57.1 ms (×1.04) | 기록 | – |

→ **3번 미달로 러너가 멈춤 (02:54:39 STOPPED). 수집 시작 안 함.**

3번 진단 (`scratchpad/diag_t3*.py`, 02:58–03:10, 같은 θ*·관측·noise, 정규화 공간 앞 7칸 최대 차이):

| 비교 | bf16 가중치 (서빙과 같음) | fp32 로 올려 읽은 가중치 |
|---|---|---|
| 원본 sample_actions 두 번 | 0 | 0 |
| 복사본에서 가이던스 블록만 뺀 것 vs 원본 | **0** | 0 |
| 지금 구현 (v_t 에 δv 더함), w=0 vs 원본 | 0.027 / 0.046 (프로세스마다 다름; 한 프로세스 안에서는 두 번 컴파일해도 같음) | **0** |
| `(x_t + dt·v_t) + dt·δv` 꼴, w=0 vs 원본 | 0.027 (같은 프로세스의 위 값과 같음) | **0** |
| 가이던스 블록 입출력에 `optimization_barrier`, w=0 vs 원본 | 0.046 (같은 프로세스의 위 값과 같음) | – |

크기 비교 (bf16, 같은 관측): w=0 vs 원본 = 최대 0.046 · 평균 0.0012 · 중앙값 0.0007 / 원본 bf16 vs 원본 fp32 (같은 noise) = 최대 1.37 · 평균 0.0097 / noise 만 바꾼 원본끼리 = 최대 1.98 · 평균 0.239.

해석: 복사본 로직은 원본과 같다 (블록을 빼면 0, fp32 에서는 w=0 이 비트 단위로 원본과 같음). bf16 에서만 생기는 차이는 분류기 기울기 계산이 같은 컴파일 단위에 들어가면서
XLA 가 모델 쪽 연산을 다르게 묶어 bf16 반올림이 몇 군데 달라지는 것으로 보임 (추정 — w=0 이면 더해지는 값이 정확히 0 이라 v_t 자체가 달라졌다는 뜻이고, 식 꼴·barrier 를 바꿔도 같음).
크기는 bf16 양자화 자체가 내는 차이의 약 1/8 (평균 기준), noise 를 바꿨을 때의 약 1/200. 다만 **미리 정한 기준 (≤ 1e-4) 은 글자 그대로는 미달** — 기준을 내가 바꾸지 않고 사용자에게 보고.
이번 단계의 수집은 가이던스 꺼짐 (= 원본 sample_actions, 1번에서 serve_ckpt 와 차이 0) 이라 3번과 무관.

### 11-29 03:1x 사용자 결정 ("둘다 진행해 끝까지 알아서 해줘")
1. STOP1 3번 기준을 **"fp32 로 읽은 가중치에서 가이던스 w=0 vs 원본 차이 = 0"** 으로 바꿈 (원래 기준 bf16 ≤ 1e-4 는 미달 0.046 그대로 기록).
   `serve_ecg.py --selftest` 에 fp32 비교 (`t3_fp32_max_diff_norm`) 추가, 첫 결과는 `results/b12_selftest_first.json` 으로 보존.
2. 비례 확인 (HF dart_a0.5 vs dart_a0.4) 은 **건너뜀** — HF 에 dart_a0.5 가 없음. 러너를 `B12_PROP=waive` 로 띄움.
   θ* 가 b13 과 같다는 근거는 간접적: 같은 입력 (HF oneshot_src·tgt sha256 일치, θ0 bf16 변환 비트 동일) + 같은 공식 CPU 합성 스크립트·α (b13f1 에서 재합성이 비트 동일함을 확인) + 아래 수집 성공률이 b13 과 비슷한지 (데이터 확인 (b)).
