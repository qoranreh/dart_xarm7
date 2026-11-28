# [13-후속1] 적응 task 바꾸기 (b13f1) — DART 효과가 적응 task 선택에 얼마나 민감한가

- 질문: DART 효과가 적응 task 선택에 따라 얼마나 달라지나 (t0 가 대표적인 기준선인가).
- 바꾸는 것: 적응 task 하나 — t0 / t2 / t4 / t6 (각각 시연 1쌍 → 원샷 FT 2번 → DART).
- 고정: α=0.4, 보고 task t1·t3·t5·t7 × 초기 상태 0–49, 조건 v0 (white, panda), seed 7, FT 설정 (run_oneshot_ft.sh), 평가 프로토콜 — 나머지는 [13] b13 과 같음.
- 예상: H1 (둔감) = 네 모델 모두 zero-shot 보다 +5%p 이상 (짝 95% CI 하한 > 0) 이고 최고−최저 < 14%p / H2 (민감) = 최고−최저 ≥ 14%p.
- 망하면 보이는 신호: 새 task 의 xArm7 재타깃 시연이 실패 → FT (약 12.5시간) 전에 STOP1 에서 확인.
- 실험 문장: 사용자 지시 "실험문장 건너뛰어" (2026-11-27 18:4x). 직전에 요청한 표 3 (Goal, 확장 B) 은 사용자가 취소.
- 사용자 결정 (프롬프트): HF 용량 한도로 체크포인트를 다른 잡으로 못 옮기므로 FT·합성·평가를 같은 A100 잡에서 이어서 ("A100 은 80GB 단계만" 의 예외).

## 규칙 (프롬프트) 과 구현 세부 (데이터 보기 전에 정함)

- 새 파일만: `run_b13f1.sh`, `run_oneshot_ft_ak.sh`, `run_dart_merge_ak.sh`, `b13f1_summary.py`, 이 로그 (+ 결과 `results/b13f1_*`). 기존 파일 무수정.
- `run_oneshot_ft_ak.sh <K> [N]` = `run_oneshot_ft_a5.sh` 복제. 바꾼 것: K·N 인자, OUT=`ckpts/a<K>`, LOGDIR=`logs/oneshot_ft_a<K>`, DATA (`DATA_DIR`),
  t5 전용 확인의 일반화 (프레임 수 = npz 길이, 태스크 문장 = npz 의 task, npz = 이 잡의 `$DART_ROOT/demos/a<K>` — HF 받기 없음), HF 경로 `b13f1/a<K>/oneshot_*`,
  로그 복사 경로 `logs/oneshot_ft_a<K>`, K=5 거부 (a5 경로·로그 보호). **학습 구간 (export 줄 ~ run_one 함수 31줄) 은 run_oneshot_ft.sh 와 diff 0** (아래 전체 diff).
  N (시연 번호) 인자를 더한 것은 프롬프트의 시연 선택 규칙 (demo_0~4) 때문.
- `run_dart_merge_ak.sh <K> <α>` = `run_dart_merge_a5.sh` 복제, K 인자와 CK·OUT·LOG 경로만 a<K> (로그 `logs/dart_a<K>_a<α>.log`). 합성 명령 구간은 run_dart_merge.sh 와 같음.
- 시연 선택 (STOP1 (a), 고정 규칙): demo_0 부터, Panda 재생 (`success_at_end`) 과 xArm7 재타깃 (`xarm_success_at_end`) 이 둘 다 끝에서 성공하는 첫 번호.
  스크립트가 오류로 죽어 summary 가 없으면 "시연 실패" 로 치지 않고 멈춤 (다음 번호로 넘어가지 않음). 쓴 번호·실패한 번호는 `results/b13f1_demos.txt`.
- 데이터 확인 (STOP1 (b)): 위 두 성공 + env_meta white/panda + 두 데이터셋 프레임 수 = npz 길이, episodes 1, fps 10, features = t0 tgt 데이터셋과 동일,
  robot_type (panda / xarm7), 태스크 문장 = 평가 프롬프트 (b13 보정 평가 기록의 task 문장, eval_xarm7.py 가 쓰는 그대로). ±1 클립 스텝 수 기록.
- 데이터셋 위치: **홈 여유 < 200MB** (11-27 18:4x, 홈에 200MB·250MB 쓰기 시험 → 둘 다 쿼터 초과, 시험 파일은 지움) → 규칙대로 `$DART_ROOT/data/lerobot/a<K>` (휘발).
- 무효 처리·r2·check·pick·run1 은 run_b13.sh 와 같음. 합성·평가·FT·시연 생성은 서로 안 겹침 (`quiet()` 가 기다림). HF 업로드만 겹칠 수 있음.
- FT 확인: `ALL_DONE rc=0` + src·tgt 모두 마지막 100스텝 평균 loss (900~990, 로그된 10개) ≤ 0.005. 아니면 멈춤.
- 남은 잡 시간: 시작 때 21시간 (나), K 마다 시작 전 (남은 K 수 × 330분). `$DART_ROOT/eval/b13f1_job_end.txt` 가 없으면 잡 시작 ≈11-27 18:30 + 72h 로 가정 (컨테이너에서 qstat 불가).
- 기록용 (통과 기준 없음): t0 재합성 vs b13 잡의 dart_a0.4 비트 비교 (`/dev/shm/introai34_dart_142850` 이 남아 있으면), K 마다 δ_t0 vs δ_tK 모듈별 비교.
- 짝 부트스트랩은 b13 과 같은 해석 (task 층화). ② 는 McNemar p 에 Holm (3개). Cochran Q 는 DART 네 모델 × 200쌍. 판정 규칙은 b13f1_summary.py 머리말.
- 시험: b13f1_summary.py 를 가짜 결과로 (Cochran Q 가 조건 2개일 때 McNemar 카이제곱과 같음, Holm [0.01,0.04,0.03] → [0.03,0.06,0.06] 확인),
  러너의 data_check (15/15 통과)·시연 번호 추출·loss 기준 (0.0061 → 멈춤) 을 가짜 파일로 돌려 봄.

## 0. 환경 (2026-11-27, 잡 143242.ECE-util1, ece-agpu7, A100-SXM4-80GB, CPU 6)

- 준비 **(나) 새 A100 잡**: b13 잡 142850 은 끝남 (`/var/tmp/pbs.142850…` 없음). 같은 노드라 `/dev/shm/introai34_dart_142850` (72G) 은 남아 있음 — 기록용 비트 비교에만 읽고 지우지 않음 (사용자 확인 대기).
- `/var/tmp` 여유 4.4G → `DART_SHM=/dev/shm/introai34_dart_143242` (/dev/shm 여유 382G). restore_env.sh 머리말 그대로 18:45:19 시작. **잡 끝에 rm -rf**.
- 홈 27,907 MiB, 여유 < 200MB (위). git: GitHub main 보다 1커밋 앞 (cada7d4), 원격에만 있는 커밋 없음.
- 저장 공간 예상: 복원 ~47G + 새 체크포인트 10개 (t0 재합성 1 + K 마다 3) × 4.9G + FT 중 fp32 11.6G ≈ 110G → 여유 충분.

## run_oneshot_ft.sh → run_oneshot_ft_ak.sh 전체 diff


```diff
--- run_oneshot_ft.sh	2026-10-10 16:43:55.334069035 +0900
+++ run_oneshot_ft_ak.sh	2026-11-27 18:50:23.102491237 +0900
@@ -1,24 +1,31 @@
 #!/usr/bin/env bash
-# θ0(pi05_libero) one-shot full FT 2회를 순차 실행: source(Panda 데모) → target(xArm7 데모, MimicGen+회전 제한).
+# [13-후속1 b13f1] run_oneshot_ft_a5.sh 복제 — 적응 task K·시연 번호 N 을 인자로 받고 DATA·OUT·LOGDIR 만 a<K> 로 바꿈. 학습 설정은 한 글자도 안 바꿈
+#   (run_one 함수와 export 줄은 run_oneshot_ft.sh 와 같음 — diff 는 EXP_B13F1_LOG.md).
+# 사용: run_oneshot_ft_ak.sh <K> [N=0]   데이터셋 위치는 DATA_DIR (기본 ~/hayeon/dart_xarm7/data/lerobot/a<K>; 홈 여유가 없으면 러너가 $DART_ROOT/data/lerobot/a<K> 를 줌)
+# 추가 (a5 와 같음): 시작 때 데이터 meta/info.json·method 기록, 러닝마다 bf16 변환 후 HF 백업 (b13f1/a<K>/oneshot_{src,tgt}/).
+#   a5 의 t5 전용 확인 (137 프레임, "ramekin", HF a5/demos 받기) 은 일반화: 프레임 수 = npz 길이, 태스크 문장 = npz 의 task, npz = 이 잡의 $DART_ROOT/demos/a<K>.
+# 원본 설명: θ0(pi05_libero) one-shot full FT 2회를 순차 실행: source(Panda 데모) → target(xArm7 데모, MimicGen+회전 제한).
 # 각 러닝이 끝나면 params 를 bf16 으로 변환 (DART·서빙은 bf16 으로 읽으므로 결과 동일, 디스크 11.6G → 4.9G).
 #
 # 실행 (GPU 컨테이너, 터미널과 분리):
-#   setsid nohup bash ~/hayeon/dart_xarm7/run_oneshot_ft.sh > /dev/null 2>&1 < /dev/null &
-# 진행 상황: $DART_ROOT/logs/oneshot_ft/status.txt, 러닝별 로그 같은 폴더 (끝나면 ~/hayeon/dart_xarm7/logs/oneshot_ft/ 로 복사)
+#   setsid nohup bash ~/hayeon/dart_xarm7/run_oneshot_ft_ak.sh 2 0 > /dev/null 2>&1 < /dev/null &
+# 진행 상황: $DART_ROOT/logs/oneshot_ft_a<K>/status.txt (끝나면 ~/hayeon/dart_xarm7/logs/oneshot_ft_a<K>/ 로 복사)
 #
 # OOM 대응 순서 (사용자 지정): XLA mem fraction 0.9 → 0.95 → batch 축소(32). EMA 는 config 에서 이미 꺼짐(ema_decay=None),
 # gradient checkpointing 은 이미 켜짐(gemma/siglip nn.remat nothing_saveable). 그래도 OOM 이면 중단.
 set -uo pipefail
 source ~/hayeon/dart_xarm7/env.sh
 cd "$DART_REPO"
+K=${1:?적응 task 번호 K}; N=${2:-0}
+[ "$K" = 5 ] && { echo "K=5 는 a5 (실험 4-후속3) 경로·로그와 겹침 — run_oneshot_ft_a5.sh 를 쓸 것"; exit 2; }
 
-OUT=$DART_ROOT/ckpts
-LOGDIR=$DART_ROOT/logs/oneshot_ft
+OUT=$DART_ROOT/ckpts/a$K
+LOGDIR=$DART_ROOT/logs/oneshot_ft_a$K
 mkdir -p "$OUT" "$LOGDIR"
 STATUS=$LOGDIR/status.txt
-DATA=$HOME/hayeon/dart_xarm7/data/lerobot
-DATA_SRC=$DATA/libero_spatial_t0_demo_0_src_panda
-DATA_TGT=$DATA/libero_spatial_t0_demo_0_tgt_xarm7_retarget_rotclip
+DATA=${DATA_DIR:-$HOME/hayeon/dart_xarm7/data/lerobot/a$K}
+DATA_SRC=$DATA/libero_spatial_t${K}_demo_${N}_src_panda
+DATA_TGT=$DATA/libero_spatial_t${K}_demo_${N}_tgt_xarm7_retarget_rotclip
 
 export OPENPI_SAVE_TRAIN_STATE=0                       # params/assets 만 저장 (checkpoints.py 수정분)
 export JAX_COMPILATION_CACHE_DIR=$DART_ROOT/jax-cache  # 기본값 ~/.cache/jax 는 홈 쿼터 위험 (train.py 수정분)
@@ -53,8 +60,81 @@
   log "$name OOM 대응 단계를 모두 썼는데도 실패 — 중단"; return 1
 }
 
-log "=== one-shot FT 시작 (job $PBS_JOBID, $(hostname)) ==="
-run_one src "$DATA_SRC" && run_one tgt "$DATA_TGT"
-rc=$?
-mkdir -p ~/hayeon/dart_xarm7/logs/oneshot_ft && cp "$LOGDIR"/*.log "$LOGDIR"/status.txt ~/hayeon/dart_xarm7/logs/oneshot_ft/ 2>/dev/null
+# ---- 이하 a5 추가분 (학습 설정과 무관: 데이터 확인·loss 요약·HF 백업) ----
+DEMOS=$DART_ROOT/demos/a$K   # STOP1 원본 npz·summary (이 잡의 run_b13f1.sh STOP1 (a) 가 만든 것)
+hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 "$@"; }
+
+fetch_demos() {  # a5 는 HF 에서 받았지만 b13f1 은 이 잡에서 만든 npz 를 씀 — 있는지만 확인
+  [ -f "$DEMOS/libero_spatial_t${K}_demo_${N}_XArm7_retarget_rotq.npz" ] && [ -f "$DEMOS/libero_spatial_t${K}_demo_${N}_Panda.npz" ] && return 0
+  echo "npz 없음: $DEMOS/libero_spatial_t${K}_demo_${N}_{Panda,XArm7_retarget_rotq}.npz" >> "$LOGDIR/data_check.log"; return 1
+}
+
+check_data() {  # check_data <src|tgt> <데이터셋> <npz 경로(확장자 없이)> <summary json> — info.json·method 를 로그에 남기고 t<K> demo_<N> 데모와 같은지 확인
+  .venv/bin/python - "$@" "t${K}_demo_${N}" >> "$LOGDIR/data_check.log" 2>&1 <<'EOF'
+import io, json, pathlib, sys
+import numpy as np, pyarrow.parquet as pq
+from PIL import Image
+role, data, demo, summ_path, tagkey = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
+info = json.loads((data / "meta/info.json").read_text())
+tasks = [json.loads(l)["task"] for l in (data / "meta/tasks.jsonl").read_text().splitlines() if l.strip()]
+z, summ = np.load(demo + ".npz"), json.load(open(summ_path))
+print(f"[info.json {role}] {json.dumps(info, ensure_ascii=False)}")
+print(f"[data] {role} DATA={data}")
+print(f"[data] {role} meta/info.json: robot_type={info['robot_type']} total_frames={info['total_frames']} episodes={info['total_episodes']} "
+      f"fps={info['fps']} features={list(info['features'])} | tasks.jsonl={tasks}")
+if role == "tgt":
+    print(f"[data] {role} npz={pathlib.Path(demo).name}.npz env_meta={z['env_meta']} | method: {summ['method']}")
+    assert str(z["env_meta"]) == "XARM7_COLOR=white, XARM7_DYNAMICS=panda", f"npz 조건 {z['env_meta']} != v0"
+    assert summ["xarm_success_at_end"] and summ["frames"] == len(z["actions"])
+else:
+    print(f"[data] {role} npz={pathlib.Path(demo).name}.npz method: Panda 재생 (hdf5 {summ['demo']} 액션 그대로) | Panda {summ['Panda']}")
+    assert summ["Panda"]["success_at_end"]
+assert tagkey in str(data) and info["total_frames"] == len(z["actions"]) and info["total_episodes"] == 1, \
+    f"{tagkey} / frames {info['total_frames']} vs npz {len(z['actions'])} / episodes {info['total_episodes']}"
+assert tasks == [str(z["task"])], f"태스크 문장 {tasks} != npz {z['task']}"
+t = pq.read_table(next((data / "data/chunk-000").glob("*.parquet"))).to_pydict()
+img = np.stack([np.array(Image.open(io.BytesIO(x["bytes"]))) for x in t["image"]])
+assert np.array_equal(img, z["image"]), "데이터셋 이미지 != npz 이미지"
+assert np.array_equal(np.array(t["actions"], np.float32), z["actions"].astype(np.float32)), "데이터셋 액션 != npz 액션"
+print(f"[data] {role} OK — 데이터셋 이미지·액션 {len(img)} 프레임 = {pathlib.Path(demo).name}.npz")
+EOF
+  local rc=$?
+  grep "^\[data\] $1 " "$LOGDIR/data_check.log" | tail -4 | while read -r l; do log "$l"; done
+  [ $rc -eq 0 ] || log "[data] $1 확인 실패 rc=$rc — $LOGDIR/data_check.log"
+  return $rc
+}
+
+loss_summary() {  # loss_summary <src|tgt> — 성공한 시도의 로그에서 step 0 → 990, 로그된 900~990 스텝 10개 평균 (v0 ONESHOT_FT.md 와 같은 정의)
+  local lg; lg=$(ls -t "$LOGDIR/$1"_mem*_bs*.log | head -1)
+  log "$1 LOSS $(awk -F'loss=' '/^Step [0-9]+:/{split($1,a," "); s=a[2]+0; split($2,b,","); l=b[1]+0; if(s==0) f=l; if(s==990) e=l; if(s>=900){n++; t+=l}}
+    END{printf "step0=%.4f step990=%.4f last100_mean(900~990, n=%d)=%.4f", f, e, n, (n ? t/n : 0)}' "$lg") ($(basename "$lg"))"
+}
+
+hf_backup() {  # hf_backup <src|tgt> <step_dir> — HF 비공개 저장소 b13f1/a<K>/oneshot_<src|tgt>/ 로 올리고 파일 수·크기 대조 (백그라운드로 부름). 용량 초과면 기록만
+  local hl=$LOGDIR/${1}_hf_upload.log
+  hf_env .venv/bin/python ~/hayeon/dart_xarm7/upload_folder_hf.py "$2" "b13f1/a$K/oneshot_$1" "(13-후속1 b13f1 θ_$1, t$K demo_$N, bf16)" >> "$hl" 2>&1
+  log "$1 HF 백업 rc=$?: $(grep "^b13f1/a$K/oneshot_$1:" "$hl" | tail -1)$(grep -o 'Private storage limit reached' "$hl" | head -1)"
+}
+
+log "=== [b13f1 a$K] one-shot FT 시작 (job $PBS_JOBID, $(hostname), t$K demo_$N, DATA=$DATA) | ckpt 위치 $(readlink -f "$OUT") 여유 $(free_gb)G, /var/tmp 여유 $(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)G ==="
+# dart_oneshot_ft.patch (저장·로그 3곳) 가 적용돼 있어야 v0 와 같은 설정. restore_env.sh 는 적용하지 않으므로 확인 (없으면 train_state ~23GiB 저장, JAX 캐시가 홈으로).
+git -C "$DART_REPO" apply --reverse --check ~/hayeon/dart_xarm7/patches/dart_oneshot_ft.patch 2>/dev/null ||
+  { log "dart_oneshot_ft.patch 미적용 — 학습 안 함 (cd \$DART_REPO && git apply ~/hayeon/dart_xarm7/patches/dart_oneshot_ft.patch)"; exit 2; }
+log "dart_oneshot_ft.patch 적용 확인 | 저장소 $(git -C "$DART_REPO" rev-parse --short HEAD), 수정 파일: $(git -C "$DART_REPO" diff --name-only | tr '\n' ' ')"
+fetch_demos || { log "STOP1 npz 없음 — 중단 ($LOGDIR/data_check.log)"; exit 2; }
+check_data src "$DATA_SRC" "$DEMOS/libero_spatial_t${K}_demo_${N}_Panda" "$DEMOS/libero_spatial_t${K}_demo_${N}_summary.json" &&
+  check_data tgt "$DATA_TGT" "$DEMOS/libero_spatial_t${K}_demo_${N}_XArm7_retarget_rotq" "$DEMOS/libero_spatial_t${K}_demo_${N}_XArm7_retarget_rotq_summary.json" ||
+  { log "데이터 확인 실패 — 학습 안 함"; exit 2; }
+[ "${DRY_RUN:-0}" = 1 ] && { log "DRY_RUN — 데이터 확인만, 학습 안 함"; exit 0; }
+UPLOADS=()
+rc=0
+for r in src tgt; do
+  data=$DATA_SRC; [ $r = tgt ] && data=$DATA_TGT
+  run_one $r "$data" || { rc=$?; break; }
+  loss_summary $r
+  hf_backup $r "$OUT/oneshot_$r/pi05_libero_oneshotft/original/999" &
+  UPLOADS+=($!)
+done
+[ ${#UPLOADS[@]} -gt 0 ] && wait "${UPLOADS[@]}"
+mkdir -p ~/hayeon/dart_xarm7/logs/oneshot_ft_a$K && cp "$LOGDIR"/*.log "$LOGDIR"/status.txt ~/hayeon/dart_xarm7/logs/oneshot_ft_a$K/ 2>/dev/null
 log "=== ALL_DONE rc=$rc ==="
```

학습 구간 확인: `diff <(sed -n "/^export OPENPI_SAVE_TRAIN_STATE/,/OOM 대응 단계를 모두 썼는데도 실패/p" run_oneshot_ft.sh) <(… run_oneshot_ft_ak.sh)` → 차이 없음 (31줄).

### 러너 수정 (2026-11-27 19:2x, 보고 task 평가 전)

- 첫 실행 (18:56) 이 복원 확인에서 멈춤: `hf_ckpts END rc=1` — oneshot_src 63/63·oneshot_tgt 58/58 은 크기 일치 True, **dart_a0.5 는 HF 에 없음** (`_hf_stage/dart_a0.5` 없음).
  HF 저장소가 73.94 → 44.63 GiB (lastModified 11-27 17:55 KST) — 루트 dart_a0.5·dart_a0.8·dart_a1.0, v1~v3/oneshot_tgt 가 빠짐 (사용자 정리로 보임).
- b13f1 은 dart_a0.5 를 쓰지 않음 (HF 에서 쓰는 것은 oneshot_src·oneshot_tgt, t0 는 다시 합성) → 복원 확인을 repo·osmesa·uv_sync·libero_venv·theta0 rc=0 + oneshot_src·oneshot_tgt 크기 일치 True 로 바꿈. 결과·분석과 무관.

## STOP1 — 시연 쌍 t2·t4·t6, 데이터 확인, 기준 재현

- 러너 재실행 19:15:35 (잡 143242, ece-agpu7). 패치 적용 (git diff sha256 df7b581f = 패치 파일, a5 와 같음). 남은 잡 시간 4274분 ≥ 1260분 (잡 끝 미확인 → 11-30 18:30 가정, 사용자 답 없음 → 기본 72h).
  저장 공간 /dev/shm 여유 341G (사용 42G).
- **(a)(b) 시연 쌍** (19:15 → 19:29, env.sh + client_env.sh, exp6_env v0, OMP/OPENBLAS 1, 데이터셋 `$DART_ROOT/data/lerobot/a<K>`):

| K | 쓴 시연 | 실패한 번호 | Panda 첫 성공 | xArm7 첫 성공 | 프레임 (src = tgt = npz) | ±1 클립 | 확인 | 시간 |
|---|---|---|---|---|---|---|---|---|
| t2 (테이블 가운데) | demo_0 | 없음 | 92 | 85 | 103 | 11스텝 | 15/15 | 200s |
| t4 (서랍 안) | demo_1 | demo_0 (xArm7 재타깃 끝에서 실패) | 110 | 107 | 142 | 36스텝 | 15/15 | 351s |
| t6 (쿠키 상자 옆) | demo_1 | demo_0 (Panda 재생 끝에서 실패) | 125 | 120 | 137 | 28스텝 | 15/15 | 252s |

  확인 15개 = Panda success_at_end, xArm7 xarm_success_at_end, env_meta 'XARM7_COLOR=white, XARM7_DYNAMICS=panda', 두 데이터셋 각각 프레임 = npz 길이·episodes 1·fps 10·features = t0 tgt·robot_type·task 문장 = 평가 프롬프트.
  기록 `results/b13f1_demos.txt`. 참고: t0 (b13) 은 98 프레임, a5 (t5) 는 137 프레임·±1 클립 10스텝.
- **t0 재합성** `run_dart_merge.sh 0.4` 19:29:05 → 19:51:01 END rc=0 (1316s, peak RSS 44.7GiB).
- **기록용 비트 비교** (`compare_merge.py <b13 잡 142850 의 dart_a0.4> <이번 dart_a0.4> θ0`): **3.35B 원소 100.0000% 비트 동일** → CPU 합성은 결정적.
  b13f1_dart_t0 는 b13_dart_a0.4 와 같은 가중치 (STOP1 (c) 의 차이는 평가 잡음만). 결과 `results/b13f1_t0_remerge_vs_b13.txt`.
- 비교 뒤 `/dev/shm/introai34_dart_142850` (72G) 삭제 (사용자 승인 "어 지워줘") — /dev/shm 여유 336G → 408G.
- **(c) 기준 재현** (19:52:37 → 21:13:38, run_eval_model.sh SUITE=libero_spatial TASKS="1 3 5 7" TRIALS=50 NCLIENT=5, 둘 다 200행·errors 0):

| 태그 | 성공 /200 | t1 t3 t5 t7 (/50) | 기준 | b13 (잡 142850) | wall |
|---|---|---|---|---|---|
| b13f1_theta0 (zero-shot 행) | **100** (50.0%) | 34 26 12 28 | 76~124 | 100 (35 29 8 28) | 2617s |
| b13f1_dart_t0 (t0 행, 비트 동일 가중치) | **137** (68.5%) | 49 50 8 30 | 115~163 | 139 (48 50 8 33) | 2244s |

- **STOP1 자동 통과** (21:13:38): (a)(b) 세 task 모두 demo_0~1 안에서 유효한 쌍·확인 15/15, (c) 두 태그 200행·errors 0·범위 안. git commit c704ccc.
  같은 가중치를 다시 평가한 차이 (b13 대비 zero-shot 0, DART_t0 −2) 는 task 별로 ±4 안쪽 — 이번 평가 잡음의 크기 참고값.
- 21:13:38 본 단계 시작: FT a2 (t2 demo_0, 103 프레임 = npz, 데이터 확인 OK).

## 본 단계 — K = 2, 4, 6

### K = 2 (t2 테이블 가운데, demo_0) — 2026-11-27 21:13 → 11-28 02:38, 잡 143242 (ece-agpu7)

| 단계 | 결과 |
|---|---|
| FT src (`run_oneshot_ft_ak.sh 2 0`) | 21:13:40 → 23:22:49 rc=0 (7749s, 7.5 s/step), loss step0 0.0032 → step990 0.0017, **마지막 100스텝 평균 0.0018** |
| FT tgt | 23:23:26 → 01:29 rc=0, loss step0 0.0785 → step990 0.0022, **마지막 100스텝 평균 0.0021** |
| FT 확인 | ALL_DONE rc=0, 둘 다 ≤ 0.005 (기존 t0 0.0018 / 0.0022~0.0023 과 같은 수준) |
| HF 백업 | `b13f1/a2/oneshot_src` 71/71·`oneshot_tgt` 72/72 크기 일치 True (HF 정리 뒤라 성공) |
| 합성 (`run_dart_merge_ak.sh 2 0.4`) | 01:35:58 → 01:58:05 END rc=0 (1327s, peak RSS 44.7GiB) |
| 벡터 비교 (A = δ_t0, B = δ_t2, α=0.4) | 전체 ‖δ_t2‖/‖δ_t0‖ 1.017, **cos 0.035** · vision 1.051 / 0.037 · VLM 1.007 / 0.029 · expert 1.007 / 0.048 (비트 동일 34.5%) |
| 평가 b13f1_dart_t2 | 01:59:11 → 02:38:14, **129/200 = 64.5%** (t1 49 · t3 42 · t5 4 · t7 34), errors 0, 2343s |
| commit | 16a5bd8 |

- δ_t0·δ_t2 는 크기가 거의 같고 방향은 거의 직교 (cos 0.03) — a0al 의 δ_t0 vs δ_t5 (cos 0.02~0.04) 와 같은 모양.
- 02:38:20 FT a4 시작 (t4 demo_1). 합성 HF 백업: HF b13f1/a2/dart_a0.4 rc=0: b13f1/a2/dart_a0.4: 로컬 35 / 원격 35 파일, 크기 일치 True, 4.90 GiB (02:50).

### K = 4 (t4 서랍 안, demo_1) — 11-28 02:38 → 07:52, 잡 143242 (ece-agpu7)

| 단계 | 결과 |
|---|---|
| FT src (`run_oneshot_ft_ak.sh 4 1`) | 02:38:20 → 04:40:31 rc=0 (7328s, 7.2 s/step), loss step0 0.0163 → step990 0.0023, **마지막 100스텝 평균 0.0022** |
| FT tgt | 04:41 → 06:43 rc=0, loss step0 0.1259 → step990 0.0024, **마지막 100스텝 평균 0.0024** |
| FT 확인 | ALL_DONE rc=0, 둘 다 ≤ 0.005. src step0 이 t0·t2 (0.003대) 보다 높음 — 서랍 task 라 θ0 에게 처음부터 덜 익숙한 것으로 보임, 끝은 같은 수준 |
| HF 백업 | `b13f1/a4/oneshot_src` 70/70·`oneshot_tgt` 72/72 크기 일치 True |
| 합성 (`run_dart_merge_ak.sh 4 0.4`) | 06:49:51 → 07:11:56 END rc=0 (1325s, peak RSS 45.2GiB) |
| 벡터 비교 (A = δ_t0, B = δ_t4) | 전체 ‖δ_t4‖/‖δ_t0‖ 1.059, **cos 0.021** · vision 1.060 / 0.021 · VLM 1.059 / 0.013 · expert 1.059 / 0.045 (비트 동일 34.2%) |
| 평가 b13f1_dart_t4 | 07:13:00 → 07:52:02, **137/200 = 68.5%** (t1 41 · t3 50 · t5 6 · t7 40), errors 0, 2342s |
| commit | 538fd5c |

- 07:52:03 FT a6 시작 (t6 demo_1).

### K = 6 (t6 쿠키 상자 옆, demo_1) — 11-28 07:52 → 13:12, 잡 143242 (ece-agpu7)

| 단계 | 결과 |
|---|---|
| FT src (`run_oneshot_ft_ak.sh 6 1`) | 07:52 → 09:54:09 rc=0 (7324s), loss step0 0.0041 → step990 0.0015, **마지막 100스텝 평균 0.0019** |
| FT tgt | 09:54 → 11:56:40 rc=0 (7316s), loss step0 0.1300 → step990 0.0018, **마지막 100스텝 평균 0.0021** |
| FT 확인 | ALL_DONE rc=0, 둘 다 ≤ 0.005 |
| HF 백업 | `b13f1/a6/oneshot_src` 64/64·`oneshot_tgt` 69/69·`dart_a0.4` 36/36 크기 일치 True. a4 `dart_a0.4` 35/35 (07:57) |
| 합성 (`run_dart_merge_ak.sh 6 0.4`) | 12:03:25 → 12:25:31 END rc=0 (1326s, peak RSS 45.0GiB) |
| 벡터 비교 (A = δ_t0, B = δ_t6) | 전체 ‖δ_t6‖/‖δ_t0‖ 1.053, **cos 0.022** · vision 1.069 / 0.024 · VLM 1.053 / 0.016 · expert 1.032 / 0.038 (비트 동일 34.2%) |
| 평가 b13f1_dart_t6 | 12:26:35 → 13:11:59, **97/200 = 48.5%** (t1 20 · t3 49 · t5 1 · t7 27), errors 0, 2724s |
| commit | 252c634 (t6), ca21e2c (집계) · 영상 HF `b13f1/videos` 20/20 크기 일치 True · 13:18:21 ALL_DONE |

## STOP2 (2026-11-28 13:2x)

집계 `b13f1_summary.py` → `results/b13f1_table.md`, `results/b13f1_summary.json` (5행 모두 200행·errors 0·중복 없음, r2 없음).

| 행 (보고 task, 200회) | 시연 | t1 t3 t5 t7 (/50) | 평균 % (95% CI) | ① − zero-shot (짝 CI, p) | ① 판정 | ② − t0 (짝 CI, Holm p) |
|---|---|---|---|---|---|---|
| zero-shot θ0 | – | 34 26 12 28 | 50.0 (42.9–57.1) | – | – | – |
| DART 적응 t0 | demo_0 | 49 50 8 30 | 68.5 (61.6–74.9) | +18.5 (+11.0~+26.5, 3.8e-5) | 지지 | – |
| DART 적응 t2 | demo_0 | 49 42 4 34 | 64.5 (57.4–71.1) | +14.5 (+7.0~+22.5, 0.0011) | 지지 | −4.0 (−10.5~+2.5, 0.6) |
| DART 적응 t4 | demo_1 | 41 50 6 40 | 68.5 (61.6–74.9) | +18.5 (+12.0~+25.5, 4.5e-6) | 지지 | 0.0 (−5.5~+5.5, 1) |
| DART 적응 t6 | demo_1 | 20 49 1 27 | **48.5** (41.4–55.7) | −1.5 (−8.5~+5.5, 0.81) | 판단 불가 | **−20.0** (−27.0~−13.0, 2.2e-6) |

- 네 모델 묶음: 평균 62.5%, **최고−최저 20.0%p** (t0·t4 68.5 / t6 48.5), Cochran Q = 41.58, p = 4.9e-9 (자유도 3).
- 모듈별 cos(δ_t0, δ_tK) (vision · VLM · expert): t2 0.037 · 0.029 · 0.048 / t4 0.021 · 0.013 · 0.045 / t6 0.024 · 0.016 · 0.038. 노름비 1.01~1.07.

1. **판정** (미리 정한 기준 그대로): **민감 (H2)** — 최고−최저 20.0%p ≥ 14%p. (둔감 H1 은 ① 에서 t6 가 판단 불가라 첫 조건부터 불충족.)
2. **예상 대조**: 카드는 두 경우만 정의함 → 결과는 H2 쪽. [13] b13 과는 어긋남 없음: zero-shot 100/200 (b13 100), DART_t0 137/200 (b13 139, 같은 가중치), 모든 행에서 t5 가 가장 낮음.
   쓴 시연: t2 demo_0, t4 demo_1 (demo_0 xArm7 재타깃 실패), t6 demo_1 (demo_0 Panda 재생 실패). HF 백업: 체크포인트 9개·영상 20개 모두 성공.
3. **사후 관찰 (판정에 안 씀)**:
   - 범위는 t6 하나가 만듦: t0·t2·t4 끼리는 64.5~68.5% (4.0%p, ② 의 Holm p 0.6·1). 즉 t0 는 셋 중 하나로는 대표적이지만, 적응 task 를 무작위로 고르면 1/4 확률로 DART 이득이 사라질 수 있음.
   - t6 의 손해는 t1 (zero-shot 만 성공 17쌍 vs t6 만 3쌍, t0 DART 는 성공·t6 는 실패 29쌍) 과 t5 (12 vs 1) 에 몰림. t3 는 모든 적응에서 크게 오름 (+32~+48%p) — t6 만의 특징은 t1 하락.
   - t1 초기 상태 0 영상 (프레임 6장): t6 DART 는 그릇 쪽으로 가다가 왼쪽으로 지나쳐 팔을 뻗은 채 220스텝을 다 씀 (잘못된 그릇을 집는 것은 아님). t0 DART 는 같은 장면에서 100스텝에 성공. 에피소드 1개라 실패 유형으로 일반화하지 않음.
   - δ 방향 (전체 cos) 은 t4 (0.021) 와 t6 (0.022) 가 거의 같음 → 이 지표로는 어느 적응 task 가 나쁠지 미리 알 수 없음.
   - 한계: 적응 task 마다 FT 쌍 1개·시연 1개 — t6 의 낮은 값이 task 때문인지 그 시연 (demo_1) 때문인지 이 실험으로는 못 가름.

## 정리 (2026-11-28)

- 결과 페이지 (아티팩트, 비공개): https://claude.ai/artifact/5R5hqkPcYqXMLbP1KTTNjf — 판정, 성공률·네 DART 범위 그림, 짝 비교 ①②, 적응 task 별 재료 (시연·FT loss·δ), 예상 대조, 보고 task ep0 영상 20개.
- 11-28 14:3x 사용자 지시 "Shm 지우고 잡 끝내줘": 러너·평가 로그 묶음 → HF `b13f1/logs_job143242/b13f1_logs_job143242.tar.gz` 1/1 크기 일치 True (159KB),
  `/dev/shm/introai34_dart_143242` (91G) 삭제 (/dev/shm 여유 363G → 453G), 잡 143242 종료. 남은 일: git push (로그인 노드).
