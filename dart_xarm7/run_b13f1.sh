#!/usr/bin/env bash
# [13-후속1 b13f1] 적응 task 바꾸기: t0 / t2 / t4 / t6 각각의 시연 1쌍 → 원샷 FT 2번 → DART α=0.4 → 보고 task (t1 t3 t5 t7 × 0–49) 평가.
# 나머지 (조건 v0, seed 7, FT 설정, 평가 프로토콜) 는 [13] b13 과 같음. 러너 틀은 run_b13.sh.
# 준비 (나) 새 잡: restore_env.sh 끝 대기 → dart_oneshot_ft.patch 적용 → 남은 시간·저장 공간 확인
#   → STOP1 (a)(b) 시연 쌍 t2 t4 t6 (demo_0 부터, Panda 재생·xArm7 재타깃 둘 다 성공하는 첫 번호) + 데이터 확인
#   → 합성 t0 α=0.4 (run_dart_merge.sh) → STOP1 (c) 기준 재현 b13f1_theta0 · b13f1_dart_t0 → 자동 통과 판정
# 본 단계: K = 2 4 6 순서로 FT 2번 (run_oneshot_ft_ak.sh) → 합성 (run_dart_merge_ak.sh K 0.4) → 벡터 비교 (기록용)
#   → 평가 b13f1_dart_t<K> → git commit · HF 백업 시도 → 다음 K.   끝: b13f1_summary.py → 영상 HF → commit → STOP2 에서 멈춤.
# 전부 순차: FT 중에는 합성·평가 안 함, 합성과 평가도 안 겹침 (HF 업로드만 겹칠 수 있음).
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b13f1.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b13f1.txt. 끝난 단계 (summary.txt·END rc=0·ALL_DONE rc=0·chosen_demo.txt) 는 건너뜀 → 다시 띄우면 이어서.
# 잡 끝 시각을 알면 $DART_ROOT/eval/b13f1_job_end.txt 에 'YYYY-MM-DD HH:MM' 한 줄 (없으면 잡 시작 ≈2026-11-27 18:30 + coss_agpu 기본 72h 로 가정).
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
T0=$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero
LIBERO_PY=$DART_ROOT/venvs/dart-libero/bin/python   # client_env.sh 와 같은 값 (demo_env 인자로 쓰려고 메인 셸에도 둠)
KS="2 4 6"; REP="1 3 5 7"; ALPHA=0.4
DATA_BASE=$DART_ROOT/data/lerobot   # 데이터셋 a<K>: 홈 여유 < 200MB (11-27 18:4x 200MB 쓰기 시험에서 쿼터 초과) → 규칙대로 $DART_ROOT 아래
OLD142850=/dev/shm/introai34_dart_142850   # b13 잡 잔여 (있으면 t0 재합성의 비트 동일 여부만 기록)
JOB_END_DEFAULT="2026-11-30 18:30"         # 가정: 잡 시작 ≈11-27 18:30 + 72h
NEED_START_MIN=1260; NEED_PER_K_MIN=330    # 공통 2 (나) 21시간 / K 하나 ≈ FT 4.2h + 합성·비교 0.5h + 평가 0.7h
ST=$DART_ROOT/eval/status_b13f1.txt; RL=$DART_ROOT/eval/run_b13f1.log; mkdir -p "$(dirname "$ST")" "$L" "$DATA_BASE"
exec 9> "$DART_ROOT/eval/run_b13f1.lock"; flock -n 9 || { echo "run_b13f1.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 "$@"; }
free_g() { df -BG --output=avail "$(readlink -f "$DART_ROOT")" | tail -1 | tr -dc 0-9; }
BUSY="[e]val_xarm7.py|[s]erve_ckpt.py|[d]omain_arithmetic|[c]ompare_merge|[m]ake_demo_pair|[m]ake_retarget_demo|[c]onvert_to_lerobot|[s]cripts/train.py"
quiet() { while ps -eo args | grep -qE "$BUSY"; do sleep 30; done; }   # 합성·평가·FT·시연 생성이 하나도 안 돌 때까지
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
UPS=""
JE=$DART_ROOT/eval/b13f1_job_end.txt
rem_min() { local e; e=$(head -1 "$JE" 2>/dev/null); [ -n "$e" ] || e=$JOB_END_DEFAULT; echo $(( ($(date -d "$e" +%s) - $(date +%s)) / 60 )); }
rem_src() { [ -s "$JE" ] && echo "잡 끝 $(head -1 "$JE")" || echo "잡 끝 미확인 → $JOB_END_DEFAULT 로 가정"; }

up_videos() {  # b13f1 평가 영상 전부 → HF b13f1/videos/<태그>/, 파일 수·크기 대조 (사용자 상시 지시)
  local VS=$DART_ROOT/b13f1_videos n=0 d t
  for d in "$DART_ROOT"/eval/b13f1_*/videos; do
    ls "$d"/*.mp4 > /dev/null 2>&1 || continue
    t=$(basename "$(dirname "$d")"); mkdir -p "$VS/$t"; ln -f "$d"/*.mp4 "$VS/$t/"; n=$(( n + $(ls "$d"/*.mp4 | wc -l) ))
  done
  [ "$n" -gt 0 ] || { log "영상 없음 — HF 업로드 안 함"; return 0; }
  ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$VS" b13f1/videos "(b13f1 평가 영상, 기본값 = task 마다 ep0)" ) > $L/b13f1_hf_videos.log 2>&1
  log "HF b13f1/videos rc=$? (영상 $n개): $(grep '^b13f1/videos:' $L/b13f1_hf_videos.log | tail -1)$(grep -o 'Private storage limit reached' $L/b13f1_hf_videos.log | head -1)"
}
gitc() {  # gitc <메시지> <경로...> — results 만 (logs/ 는 .gitignore)
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; [ -n "$UPS" ] && wait $UPS 2>/dev/null; up_videos; log "=== [b13f1] STOPPED ==="; exit 0; }

check() {  # check <태그> <기대 행 수> → "OK …" 또는 "BAD …" 한 줄 (run_b13.sh 와 같음)
  /usr/bin/python3 - "$H/results/$1" "$2" <<'PY'
import collections, glob, json, sys
d, n = sys.argv[1], int(sys.argv[2])
r = [json.loads(l) for f in sorted(glob.glob(f"{d}/client*.jsonl")) for l in open(f) if l.strip()]
keys = collections.Counter((x["task_id"], x["episode"]) for x in r)
err = [x["error"] for x in r if x.get("error")]
dup = sum(c - 1 for c in keys.values() if c > 1)
msg = f"rows={len(r)}/{n} errors={len(err)} dup={dup} success={sum(x['success'] for x in r)}"
if err:
    msg += f" first_err={sorted(set(err))[0][:160]!r}"
print(("OK " if len(r) == n and not err and dup == 0 else "BAD ") + msg)
PY
}
pick() { [ -e "$H/results/${1}_r2/summary.txt" ] && echo "${1}_r2" || echo "$1"; }  # 유효한 쪽 (r2 가 있으면 r2)
succ() { /usr/bin/python3 -c "import glob,json,sys; print(sum(json.loads(l)['success'] for f in glob.glob(sys.argv[1]+'/client*.jsonl') for l in open(f) if l.strip()))" "$H/results/$1"; }
run1() {  # run1 <태그> <config> <dir> <robot> <tasks> <trials> <메모> (run_b13.sh 와 같음, 기다리는 프로세스만 늘림)
  local tag=$1 cfg=$2 dir=$3 robot=$4 tasks=$5 trials=$6 note=$7 R=$H/results/$1 t0 rc
  [ -e "$R/summary.txt" ] && { log "EVAL $tag 이미 있음 — 건너뜀"; return 0; }
  quiet
  log "EVAL $tag start (config=$cfg robot=$robot tasks=[$tasks] × $trials${note:+ · $note})"
  mkdir -p "$R"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_ckpt config=%s dir=%s\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$cfg" "$dir"
    printf 'robot=%s suite=libero_spatial tasks=%s trials=%s nclient=5 seed=7 videos=default(ep0) MESA_SHADER_CACHE_DIR=local\n' "$robot" "$tasks" "$trials"
    [ -n "$note" ] && printf 'note=%s\n' "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_CKPT_INFO="$cfg:$dir" TAG=$tag CONFIG=$cfg DIR=$dir ROBOT=$robot SUITE=libero_spatial TASKS="$tasks" TRIALS=$trials NCLIENT=5 \
    bash $H/run_eval_model.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개"
}
ev() {  # ev <태그> <config> <dir> <robot> <tasks> <trials> [메모] — 무효면 <태그>_r2 로 1번만 (원본 보존, 일부만 다시 돌리지 않음)
  local tag=$1 n=$(( $(wc -w <<< "$5") * $6 )) c
  run1 "$1" "$2" "$3" "$4" "$5" "$6" "${7:-}"
  c=$(check "$tag" $n); [[ $c == OK* ]] && return 0
  log "무효 $tag: $c → 태그 전체를 ${tag}_r2 로 1번만 다시 (원본 보존)"
  run1 "${tag}_r2" "$2" "$3" "$4" "$5" "$6" "${7:+$7 · }r2 (원본 $tag 무효: $c)"
  c=$(check "${tag}_r2" $n); [[ $c == OK* ]] || stop "${tag}_r2 도 무효: $c"
}
summ() {  # summ <compare_merge 출력> — 모듈별 줄을 합산해 전체 ‖δ_B‖/‖δ_A‖, cos (run_a0al.sh 와 같은 방식)
  /usr/bin/python3 - "$1" <<'PY'
import math, re, sys
a2 = b2 = ab = d2 = 0.0; rows = []
for l in open(sys.argv[1]):
    m = re.match(r"\s+(vision|vlm|expert)\s+([\d.]+) \| ([\d.]+) \| ([-\d.]+) \| ([\d.eE+-]+) \|", l)
    if m:
        name, rd, r, c, na = m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
        nb = r * na; a2 += na * na; b2 += nb * nb; ab += c * na * nb; d2 += (rd * na) ** 2
        rows.append(f"{name} 비 {r:.3f} cos {c:.3f}")
if len(rows) != 3:
    print(f"모듈 줄 {len(rows)}개 — 파싱 실패"); sys.exit()
bit = re.search(r"비트 단위 동일 ([\d.]+)%", open(sys.argv[1]).read())
print(f"전체 비(B/A) {math.sqrt(b2 / a2):.4f} cos {ab / math.sqrt(a2 * b2):.4f} 상대차 {math.sqrt(d2 / a2):.4f} | " + " / ".join(rows)
      + (f" | 비트 동일 {bit.group(1)}%" if bit else ""))
PY
}

# ---- STOP1 (a)(b): 시연 쌍 하나 (규칙: demo_0 부터, Panda 재생·xArm7 재타깃 둘 다 끝에서 성공하는 첫 번호) ----
demo_env() {  # EXP_A5_LOG.md 2절과 같은 환경: env.sh + client_env.sh, exp6_env v0, OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; source $H/client_env.sh; cd $H; "$@" )
}
demo_pair() {  # demo_pair <K> → $DART_ROOT/demos/a<K>/chosen_demo.txt (N=… failed=…) + 데이터셋 $DATA_BASE/a<K>
  local K=$1 D=$DART_ROOT/demos/a$1 NPZ=$DART_ROOT/demos/spatial_t${1}_hdf5_demo0-4.npz n tag chosen="" failed="" t0
  [ -s "$D/chosen_demo.txt" ] && { log "시연 a$K 이미 있음: $(cat "$D/chosen_demo.txt")"; return 0; }
  mkdir -p "$D" "$L/b13f1_demos"; quiet; t0=$(date +%s)
  [ -s "$NPZ" ] || demo_env $LIBERO_PY $H/fetch_hdf5_demo.py --task "$K" --demos 0-4 > "$L/b13f1_demos/a${K}_fetch.log" 2>&1 ||
    stop "t$K hdf5 받기 실패 ($L/b13f1_demos/a${K}_fetch.log)"
  for n in 0 1 2 3 4; do
    tag=libero_spatial_t${K}_demo_$n
    # 스크립트가 오류로 죽어 summary 가 없으면 '시연 실패' 가 아니라 실행 오류 → 다음 번호로 넘어가지 않고 멈춤
    demo_env $LIBERO_PY $H/make_demo_pair.py --robots Panda --task "$K" --demo demo_$n --hdf5-npz "$NPZ" --out "$D" > "$L/b13f1_demos/a${K}_panda_demo$n.log" 2>&1
    [ -s "$D/${tag}_summary.json" ] || stop "t$K demo_$n Panda 재생 스크립트 오류 ($L/b13f1_demos/a${K}_panda_demo$n.log)"
    if ! /usr/bin/python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['Panda']['success_at_end'] else 1)" "$D/${tag}_summary.json"; then
      failed="$failed demo_$n(Panda)"; log "시연 t$K demo_$n: Panda 재생 끝에서 실패 → 다음 번호"; continue; fi
    demo_env $LIBERO_PY $H/make_retarget_demo.py --rot-clip quantile --task "$K" --demo demo_$n --hdf5-npz "$NPZ" --out "$D" > "$L/b13f1_demos/a${K}_retarget_demo$n.log" 2>&1
    [ -s "$D/${tag}_XArm7_retarget_rotq_summary.json" ] || stop "t$K demo_$n xArm7 재타깃 스크립트 오류 ($L/b13f1_demos/a${K}_retarget_demo$n.log)"
    if ! /usr/bin/python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['xarm_success_at_end'] else 1)" "$D/${tag}_XArm7_retarget_rotq_summary.json"; then
      failed="$failed demo_$n(xArm7)"; log "시연 t$K demo_$n: xArm7 재타깃 끝에서 실패 → 다음 번호"; continue; fi
    chosen=$n; break
  done
  [ -n "$chosen" ] || stop "t$K: demo_0~4 모두 실패 ($failed)"
  ( cd "$DART_REPO" && uv run python $H/convert_to_lerobot.py --demos "$D" --tag "libero_spatial_t${K}_demo_$chosen" --out "$DATA_BASE/a$K" \
      --pairs "Panda:src_panda,XArm7_retarget_rotq:tgt_xarm7_retarget_rotclip" ) > "$L/b13f1_demos/a${K}_convert.log" 2>&1 ||
    stop "t$K 데이터셋 변환 실패 ($L/b13f1_demos/a${K}_convert.log)"
  echo "N=$chosen failed=${failed# } wall=$(( $(date +%s) - t0 ))s" > "$D/chosen_demo.txt"
  log "시연 a$K: demo_$chosen 사용 (실패: ${failed:- 없음}), $(( $(date +%s) - t0 ))s"
}
data_check() {  # data_check <K> → STOP1 (b) 한 줄 + DC_OK/DC_FAIL. 평가 프롬프트는 b13 보정 평가 기록 (eval_xarm7.py 가 쓴 task 문장)
  local K=$1 N; N=$(sed -n 's/^N=\([0-9]\).*/\1/p' "$DART_ROOT/demos/a$K/chosen_demo.txt")
  /usr/bin/python3 - "$K" "$N" "$DART_ROOT/demos/a$K" "$DATA_BASE/a$K" "$H/data/lerobot/libero_spatial_t0_demo_0_tgt_xarm7_retarget_rotclip" "$H/results/b13_cal_theta0" <<'PY'
import glob, json, pathlib, sys
import numpy as np
K, N, D, DS, REF, CAL = int(sys.argv[1]), int(sys.argv[2]), *map(pathlib.Path, sys.argv[3:])
tag = f"libero_spatial_t{K}_demo_{N}"
prompt = {json.loads(l)["task_id"]: json.loads(l)["task"] for f in glob.glob(f"{CAL}/client*.jsonl") for l in open(f)}[K]
ps, xs = json.load(open(D / f"{tag}_summary.json")), json.load(open(D / f"{tag}_XArm7_retarget_rotq_summary.json"))
zp, zx = np.load(D / f"{tag}_Panda.npz"), np.load(D / f"{tag}_XArm7_retarget_rotq.npz")
ref = json.load(open(REF / "meta/info.json"))
ok = [("Panda success_at_end", ps["Panda"]["success_at_end"]), ("xArm7 xarm_success_at_end", xs["xarm_success_at_end"]),
      ("env_meta white/panda", str(zx["env_meta"]) == "XARM7_COLOR=white, XARM7_DYNAMICS=panda")]
fr = {}
for role, z, rt in (("src_panda", zp, "panda"), ("tgt_xarm7_retarget_rotclip", zx, "xarm7")):
    info = json.load(open(DS / f"{tag}_{role}/meta/info.json"))
    tasks = [json.loads(l)["task"] for l in open(DS / f"{tag}_{role}/meta/tasks.jsonl") if l.strip()]
    fr[role] = info["total_frames"]
    ok += [(f"{role} 프레임 {info['total_frames']} = npz {len(z['actions'])}", info["total_frames"] == len(z["actions"])),
           (f"{role} episodes 1", info["total_episodes"] == 1), (f"{role} fps 10", info["fps"] == 10),
           (f"{role} features = t0 tgt", info["features"] == ref["features"]), (f"{role} robot_type {info['robot_type']}", info["robot_type"] == rt),
           (f"{role} task = 평가 프롬프트", tasks == [prompt])]
bad = [k for k, v in ok if not v]
print(f"t{K} demo_{N}: Panda 첫 성공 {ps['Panda']['first_success_step']} · xArm7 첫 성공 {xs['xarm_first_success_step']} · 프레임 {fr} · "
      f"±1 클립 {xs['steps_with_clipped_action']}스텝 · env_meta '{zx['env_meta']}' · task '{prompt}' · 확인 {len(ok) - len(bad)}/{len(ok)}"
      + (f" · 미달 {bad}" if bad else ""))
print("DC_OK" if not bad else "DC_FAIL")
PY
}

# ---- 합성·FT 단계 함수 ----
merge0() {  # t0 재합성 (준비 (나)): run_dart_merge.sh 0.4 → $CK/dart_a0.4
  local lg=$L/dart_a$ALPHA.log
  if grep -q "END rc=0" "$lg" 2>/dev/null && [ -d "$CK/dart_a$ALPHA/params" ]; then log "MERGE t0 α=$ALPHA 이미 완료 — 건너뜀"; return 0; fi
  quiet; log "MERGE t0 α=$ALPHA start (run_dart_merge.sh, free $(free_g)G)"
  bash $H/run_dart_merge.sh "$ALPHA"
  log "MERGE t0 α=$ALPHA $(tail -1 "$lg")"
  grep -q "END rc=0" "$lg" || stop "t0 합성 실패 ($lg)"
}
merge_k() {  # merge_k <K> — run_dart_merge_ak.sh K 0.4 → $CK/a<K>/dart_a0.4
  local K=$1 lg=$L/dart_a${1}_a$ALPHA.log
  if grep -q "END rc=0" "$lg" 2>/dev/null && [ -d "$CK/a$K/dart_a$ALPHA/params" ]; then log "MERGE a$K α=$ALPHA 이미 완료 — 건너뜀"; return 0; fi
  quiet; log "MERGE a$K α=$ALPHA start (run_dart_merge_ak.sh, free $(free_g)G)"
  bash $H/run_dart_merge_ak.sh "$K" "$ALPHA"
  log "MERGE a$K α=$ALPHA $(tail -1 "$lg")"
  grep -q "END rc=0" "$lg" || stop "a$K 합성 실패 ($lg)"
}
ft() {  # ft <K> <N> — FT 2번 (run_oneshot_ft_ak.sh), ALL_DONE rc=0 과 마지막 100스텝 평균 loss ≤ 0.005 (src·tgt) 확인
  local K=$1 N=$2 st=$L/oneshot_ft_a$1/status.txt r v
  if ! { grep "ALL_DONE" "$st" 2>/dev/null | tail -1 | grep -q "rc=0" && [ -d "$CK/a$K/oneshot_tgt/pi05_libero_oneshotft/original/999/params" ]; }; then
    quiet; log "FT a$K start (t$K demo_$N, DATA_DIR=$DATA_BASE/a$K, free $(free_g)G, 남은 잡 $(rem_min)분)"
    DATA_DIR=$DATA_BASE/a$K bash $H/run_oneshot_ft_ak.sh "$K" "$N" >> "$RL" 2>&1
  else log "FT a$K 이미 완료 — 건너뜀"; fi
  grep -E " (src|tgt) (DONE|LOSS|HF)|ALL_DONE|중단|실패|OOM" "$st" | tail -8 | sed 's/^[0-9-]* [0-9:]* //' | while read -r l; do log "FT a$K | $l"; done
  grep "ALL_DONE" "$st" 2>/dev/null | tail -1 | grep -q "rc=0" || stop "FT a$K 실패 ($st)"
  for r in src tgt; do
    v=$(grep " $r LOSS " "$st" | tail -1 | grep -oE 'last100_mean\(900~990, n=[0-9]+\)=[0-9.]+' | sed 's/.*=//')
    [ -n "$v" ] && awk -v v="$v" 'BEGIN{exit !(v + 0 <= 0.005)}' || stop "FT a$K $r 마지막 100스텝 평균 loss '${v:-없음}' > 0.005"
  done
  log "FT a$K 확인: ALL_DONE rc=0, 마지막 100스텝 평균 loss src·tgt ≤ 0.005"
}
cmpk() {  # cmpk <K> — 벡터 비교 (기록용, 통과 기준 없음): A = t0 dart_a0.4, B = a<K> dart_a0.4 → results/b13f1_compare_t<K>.txt
  local K=$1 f=$L/b13f1_compare_t$1.txt
  [ -s "$H/results/b13f1_compare_t$K.txt" ] && { log "벡터 비교 t$K 이미 있음"; return 0; }
  quiet
  ( cd "$DART_REPO" && JAX_PLATFORMS=cpu .venv/bin/python $H/compare_merge.py "$CK/dart_a$ALPHA" "$CK/a$K/dart_a$ALPHA" "$T0" ) > "$f" 2>&1
  grep -q "^  expert " "$f" && cp "$f" "$H/results/b13f1_compare_t$K.txt"
  log "벡터 비교 (A=δ_t0, B=δ_t$K, 둘 다 α=$ALPHA): $(summ "$f")"
}
hf_dart() {  # hf_dart <K> — $CK/a<K>/dart_a0.4 → HF b13f1/a<K>/dart_a0.4 (용량 초과로 실패하면 기록만, HF 에서 아무것도 안 지움)
  local K=$1 dst=b13f1/a$1/dart_a$ALPHA
  ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$CK/a$K/dart_a$ALPHA" "$dst" "(b13f1 θ*_t$K α=$ALPHA)" ) > $L/b13f1_hf_a${K}_dart.log 2>&1
  log "HF $dst rc=$?: $(grep "^$dst:" $L/b13f1_hf_a${K}_dart.log | tail -1)$(grep -o 'Private storage limit reached' $L/b13f1_hf_a${K}_dart.log | head -1)"
}

log "=== [b13f1] 시작 (job $PBS_JOBID, $(hostname), $GPU, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT -> $(readlink -f $DART_ROOT)) ==="

# ---- 준비 (나): 복원 끝 대기·확인 ----
RS=$L/restore/status.txt
until grep -qE "ALL_DONE|중단" "$RS" 2>/dev/null; do sleep 30; done
for s in repo osmesa uv_sync libero_venv theta0; do
  grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 실패: $(grep " $s END" "$RS" | tail -1)"
done
log "준비 (나) 새 잡 — 복원 완료: $(grep ALL_DONE "$RS" | tail -1 | sed 's/^[0-9-]* [0-9:]* //')"
# b13f1 이 HF 에서 쓰는 것은 oneshot_src·oneshot_tgt 뿐 (t0 는 다시 합성). restore_env.sh 가 기본으로 받는 dart_a0.5 는 안 씀 —
# 11-27 HF 정리 때 저장소에서 빠져 hf_ckpts 가 rc=1 로 끝난 경우가 있어, 필요한 두 개의 '크기 일치 True' 만 확인한다.
for n in oneshot_src oneshot_tgt; do
  l=$(grep "^$n → " $L/restore/hf_ckpts.log | tail -1); log "HF $l"; [[ $l == *"크기 일치 True"* ]] || stop "HF $n 받기·대조 실패"
done
grep -q " hf_ckpts END rc=0 " "$RS" || log "참고: 복원 hf_ckpts rc≠0 — $(grep -o "No such file or directory: '[^']*_hf_stage/[^']*'" $L/restore/hf_ckpts.log | head -1) (dart_a0.5 가 HF 에 없음, b13f1 은 안 씀)"
for d in "$T0" "$CK/oneshot_src/pi05_libero_oneshotft/original/999" "$CK/oneshot_tgt/pi05_libero_oneshotft/original/999"; do
  [ -d "$d/params" ] || stop "체크포인트 없음 $d"; done

# ---- 공통 1: dart_oneshot_ft.patch (restore 는 적용 안 함) ----
P=$H/patches/dart_oneshot_ft.patch
if git -C "$DART_REPO" apply --reverse --check "$P" 2>/dev/null; then log "dart_oneshot_ft.patch 이미 적용돼 있음"
else git -C "$DART_REPO" apply "$P" || stop "dart_oneshot_ft.patch 적용 실패"; log "dart_oneshot_ft.patch 적용"; fi
log "패치 확인: 저장소 $(git -C "$DART_REPO" rev-parse --short HEAD), 수정 파일 $(git -C "$DART_REPO" diff --name-only | tr '\n' ' '), git diff sha256 $(git -C "$DART_REPO" diff | sha256sum | cut -c1-8) / 패치 파일 $(sha256sum < "$P" | cut -c1-8)"

# ---- 공통 2: 남은 잡 시간·저장 공간 ----
[ "$(rem_min)" -ge "$NEED_START_MIN" ] || stop "남은 잡 시간 $(rem_min)분 < ${NEED_START_MIN}분 ($(rem_src)) — 시작 안 함"
log "남은 잡 시간 $(rem_min)분 ≥ ${NEED_START_MIN}분 ($(rem_src))"
log "저장 공간: $(readlink -f $DART_ROOT) 여유 $(free_g)G, 지금 사용 $(du -sh "$(readlink -f $DART_ROOT)" | cut -f1) | 더 쓸 것 ≈ 새 체크포인트 10개 × 4.9G + FT 중 fp32 11.6G ≈ 61G | /var/tmp 여유 $(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)G | 노드 RAM 여유 $(free -g | awk '/Mem:/{print $7}')G"
[ "$(free_g)" -ge 75 ] || stop "저장 공간 부족 ($(free_g)G < 75G)"

# ---- STOP1 (a)(b): t2 t4 t6 시연 쌍 + 데이터 확인 ----
DC_ALL=1
for K in $KS; do
  demo_pair $K
  DC=$(data_check $K)
  log "STOP1 (b) $(echo "$DC" | head -1)"
  echo "$DC" | tail -1 | grep -q DC_OK || DC_ALL=0
done
{ echo "# [13-후속1 b13f1] STOP1 (a)(b) 시연 선택 (규칙: demo_0 부터, Panda 재생·xArm7 재타깃 둘 다 끝에서 성공하는 첫 번호) — 잡 $PBS_JOBID"
  for K in $KS; do echo "t$K $(cat "$DART_ROOT/demos/a$K/chosen_demo.txt")"; echo "t$K $(data_check $K | head -1)"; done; } > "$H/results/b13f1_demos.txt"
[ "$DC_ALL" = 1 ] || stop "STOP1 (b) 데이터 확인 미달 — results/b13f1_demos.txt"

# ---- 준비 (나): t0 재합성 + (기록용) b13 잡의 dart_a0.4 와 비트 비교 ----
merge0
if [ -d "$OLD142850/ckpts/dart_a$ALPHA/params" ] && [ ! -s "$H/results/b13f1_t0_remerge_vs_b13.txt" ]; then
  quiet
  ( cd "$DART_REPO" && JAX_PLATFORMS=cpu .venv/bin/python $H/compare_merge.py "$OLD142850/ckpts/dart_a$ALPHA" "$CK/dart_a$ALPHA" "$T0" ) > $L/b13f1_t0_remerge_vs_b13.txt 2>&1
  grep -q "^  expert " $L/b13f1_t0_remerge_vs_b13.txt && cp $L/b13f1_t0_remerge_vs_b13.txt "$H/results/b13f1_t0_remerge_vs_b13.txt"
  log "t0 재합성 vs b13 잡 142850 의 dart_a$ALPHA (기록용): $(grep -m1 '비트 단위 동일' $L/b13f1_t0_remerge_vs_b13.txt)"
fi

# ---- STOP1 (c): 기준 재현 (이 잡의 zero-shot · t0 행) ----
ev b13f1_theta0  pi05_libero "$T0"             XArm7 "$REP" 50 "zero-shot 행 (b13: 100/200)"
ev b13f1_dart_t0 pi05_libero "$CK/dart_a$ALPHA" XArm7 "$REP" 50 "t0 행 = 적응 task t0 demo_0, α=$ALPHA (b13: 139/200)"
Z=$(succ "$(pick b13f1_theta0)"); D0=$(succ "$(pick b13f1_dart_t0)")
log "STOP1 (c): b13f1_theta0 $Z/200 (기준 76~124, b13 100) · b13f1_dart_t0 $D0/200 (기준 115~163, b13 139) [$(pick b13f1_theta0) $(pick b13f1_dart_t0)]"
[ "$Z" -ge 76 ] && [ "$Z" -le 124 ] && [ "$D0" -ge 115 ] && [ "$D0" -le 163 ] || stop "STOP1 (c) 기준 재현 미달"
log "STOP1 자동 통과 ((a)(b) 세 task 시연·데이터 확인 통과, (c) 두 태그 200행·errors 0·범위 안) → 본 단계"
gitc "[13-후속1] b13f1: STOP1 — 시연 t2·t4·t6, 기준 재현 (잡 $PBS_JOBID, $(hostname))" \
  $H/results/b13f1_demos.txt $H/results/b13f1_theta0* $H/results/b13f1_dart_t0* $(ls $H/results/b13f1_t0_remerge_vs_b13.txt 2>/dev/null)

# ---- 본 단계: K = 2 4 6, 한 task 씩 끝까지 ----
i=0; nk=$(wc -w <<< "$KS")
for K in $KS; do
  N=$(sed -n 's/^N=\([0-9]\).*/\1/p' "$DART_ROOT/demos/a$K/chosen_demo.txt")
  need=$(( (nk - i) * NEED_PER_K_MIN )); i=$((i + 1))
  if [ ! -e "$H/results/b13f1_dart_t$K/summary.txt" ] && [ "$(rem_min)" -lt "$need" ]; then
    stop "t$K 시작 전 남은 잡 시간 $(rem_min)분 < 남은 K 에 필요한 ${need}분 ($(rem_src))"; fi
  ft "$K" "$N"
  merge_k "$K"
  cmpk "$K"
  ev b13f1_dart_t$K pi05_libero "$CK/a$K/dart_a$ALPHA" XArm7 "$REP" 50 "적응 task t$K demo_$N, α=$ALPHA"
  gitc "[13-후속1] b13f1: 적응 task t$K (demo_$N) FT·합성·평가 (잡 $PBS_JOBID, $(hostname))" \
    $H/results/b13f1_dart_t$K* $(ls $H/results/b13f1_compare_t$K.txt 2>/dev/null)
  hf_dart "$K" & UPS="$UPS $!"   # 프롬프트 5번: commit 다음 HF 시도 (다음 K 의 FT 와 겹쳐도 됨 — 네트워크·CPU 1개)
done

# ---- 집계 → STOP2 에서 멈춤 ----
/usr/bin/python3 $H/b13f1_summary.py > $L/b13f1_summary.log 2>&1 || stop "b13f1_summary.py 실패 (assert): $(tail -1 $L/b13f1_summary.log)"
log "집계: $(grep -E '^(판정|범위|Cochran)' $L/b13f1_summary.log | tr '\n' ' ')"
wait $UPS 2>/dev/null; UPS=""
up_videos
gitc "[13-후속1] b13f1: 집계 표·판정 (잡 $PBS_JOBID, $(hostname))" $H/results/b13f1_table.md $H/results/b13f1_summary.json
log "=== [b13f1] ALL_DONE ==="
