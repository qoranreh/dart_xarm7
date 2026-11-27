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

## STOP1 — 시연 쌍 t2·t4·t6, 데이터 확인, 기준 재현

## 본 단계 — K = 2, 4, 6

## STOP2

### 러너 수정 (2026-11-27 19:2x, 보고 task 평가 전)

- 첫 실행 (18:56) 이 복원 확인에서 멈춤: `hf_ckpts END rc=1` — oneshot_src 63/63·oneshot_tgt 58/58 은 크기 일치 True, **dart_a0.5 는 HF 에 없음** (`_hf_stage/dart_a0.5` 없음).
  HF 저장소가 73.94 → 44.63 GiB (lastModified 11-27 17:55 KST) — 루트 dart_a0.5·dart_a0.8·dart_a1.0, v1~v3/oneshot_tgt 가 빠짐 (사용자 정리로 보임).
- b13f1 은 dart_a0.5 를 쓰지 않음 (HF 에서 쓰는 것은 oneshot_src·oneshot_tgt, t0 는 다시 합성) → 복원 확인을 repo·osmesa·uv_sync·libero_venv·theta0 rc=0 + oneshot_src·oneshot_tgt 크기 일치 True 로 바꿈. 결과·분석과 무관.
