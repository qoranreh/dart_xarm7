#!/usr/bin/env bash
# [16] (b16) 논문 정의로 되돌리기 — 분류기가 "몸 차이" (θ* 가 Panda 에서 성공한 묶음 대 xArm7 에서 성공한 묶음) 를 배우면 안 본 task 에서도 가르나,
#   그 점수가 xArm7 의 성공과 같은 방향인가. 가이던스는 켜지 않는다.
# 순서: 준비 확인 (환경, θ* 출력 대조) → 코드 git commit (데이터 보기 전) → STOP1 Panda 시험 주행 (t0 × 10) → Panda 수집 600 에피소드
#       → ecg_body.py main (분류기 시드 3개 × 5-폴드·task 하나 빼기·최종, 라벨 섞기) → git commit → 영상 HF → STOP2 에서 멈춤.
# 평가 틀은 run_b12.sh 와 같다 (run_eval_ecg.sh = serve_ecg.py + eval_xarm7_chunks.py, exp6_env v0, 클라이언트 5개 seed 7, 영상 기본값, 렌더 캐시 잡 로컬,
#   묶음 chunks.npz, 무효 태그는 <태그>_r2 로 1번만). 다른 것은 ROBOT=Panda 뿐. 모든 수집은 NCLIENT=5·TRIALS=50 ([14]: 바뀌면 같은 초기 상태 번호라도 장면이 다름).
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b16.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b16.txt. 끝난 태그 (summary.txt 있음) 와 학습한 가중치 ($DART_ROOT/b16/clf) 는 건너뜀.
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
ALPHA=0.4; TH=$CK/dart_a$ALPHA
CLFN=$H/results/b12_clf_final.npz
CAL="0 2 4 6"; REP="1 3 5 7"
PER_TAG_MIN=40
ST=$DART_ROOT/eval/status_b16.txt; RL=$DART_ROOT/eval/run_b16.log; mkdir -p "$(dirname "$ST")" "$L" "$DART_ROOT/b16"
exec 9> "$DART_ROOT/eval/run_b16.lock"; flock -n 9 || { echo "run_b16.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 "$@"; }
py() { ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMF:-0.3} .venv/bin/python "$@" ); }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)

up_videos() {  # b16 평가 영상 전부 → HF b16/videos/<태그>/ (사용자 상시 지시)
  local VS=$DART_ROOT/b16_videos n=0 d t
  for d in "$DART_ROOT"/eval/b16_*/videos; do
    ls "$d"/*.mp4 > /dev/null 2>&1 || continue
    t=$(basename "$(dirname "$d")"); mkdir -p "$VS/$t"; ln -f "$d"/*.mp4 "$VS/$t/"; n=$(( n + $(ls "$d"/*.mp4 | wc -l) ))
  done
  [ "$n" -gt 0 ] || { log "영상 없음 — HF 업로드 안 함"; return 0; }
  ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$VS" b16/videos "(b16 평가 영상, 기본값 = task 마다 ep0)" ) > $L/b16_hf_videos.log 2>&1
  log "HF b16/videos rc=$? (영상 $n개): $(grep '^b16/videos:' $L/b16_hf_videos.log | tail -1)$(grep -o 'Private storage limit reached' $L/b16_hf_videos.log | head -1)"
}
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; up_videos; log "=== [b16] STOPPED ==="; exit 0; }
remain_min() {
  local JE=$DART_ROOT/eval/b16_job_end.txt b
  if [ -s "$JE" ]; then echo $(( ( $(date -d "$(head -1 "$JE")" +%s) - $(date +%s) ) / 60 )); return; fi
  b=$(stat -c %W "/var/tmp/pbs.$PBS_JOBID" 2>/dev/null || echo 0)
  [ "$b" -gt 0 ] && echo $(( ( b + 72 * 3600 - $(date +%s) ) / 60 )) || echo 99999
}
need() { local rem; rem=$(remain_min); [ "$rem" -ge "$1" ] || stop "남은 walltime ${rem}분 < 필요 $1분 — $2 시작 안 함"; log "남은 walltime ${rem}분 ≥ 필요 $1분 → $2"; }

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
pick() { [ -e "$H/results/${1}_r2/summary.txt" ] && echo "${1}_r2" || echo "$1"; }
pack() {  # pack <태그> <기대 에피소드 수> — 에피소드별 npz 를 results/<태그>/chunks.npz 하나로 (압축). jsonl 과 대조. → "OK …" / "BAD …"
  /usr/bin/python3 - "$DART_ROOT/eval/$1/chunks" "$H/results/$1" "$2" <<'PY'
import glob, json, os, sys
import numpy as np
cd, rd, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = {(x["task_id"], x["episode"]): x for f in sorted(glob.glob(f"{rd}/client*.jsonl")) for x in map(json.loads, filter(str.strip, open(f)))}
fs = sorted(glob.glob(f"{cd}/t*_ep*.npz"))
bad, X, tc, ei, tid, epi, suc, stp = [], [], [], [], [], [], [], []
eps = []
for f in fs:
    z = np.load(f)
    eps.append((int(z["task_id"]), int(z["episode"]), z))
for i, (t, e, z) in enumerate(sorted(eps, key=lambda x: x[:2])):
    a, c, s, st = z["actions_norm"], z["t_call"], bool(z["success"]), int(z["steps"])
    r = rows.get((t, e))
    calls = -(-(st + (1 if s else 0)) // 5)  # 실행한 정책 스텝 수 (성공이면 steps+1) 를 5 로 올림
    if r is None or bool(r["success"]) != s or int(r["steps"]) != st: bad.append(f"t{t}ep{e}: jsonl 불일치")
    if a.shape != (len(c), 10, 7) or a.dtype != np.float32: bad.append(f"t{t}ep{e}: 모양 {a.shape} {a.dtype}")
    if not np.array_equal(c, 5 * np.arange(len(c))): bad.append(f"t{t}ep{e}: t_call 이 5 간격 아님")
    if len(c) != calls: bad.append(f"t{t}ep{e}: N={len(c)} ≠ 호출 수 {calls} (steps {st}, success {s})")
    if not np.isfinite(a).all(): bad.append(f"t{t}ep{e}: nan/inf")
    X.append(a); tc.append(c); ei.append(np.full(len(c), i)); tid.append(t); epi.append(e); suc.append(s); stp.append(st)
if len(fs) != n or len(rows) != n: bad.append(f"npz {len(fs)}개 / jsonl {len(rows)}행 ≠ {n}")
if bad:
    print("BAD " + "; ".join(bad[:5]) + (f" … 외 {len(bad) - 5}" if len(bad) > 5 else "")); sys.exit()
out = f"{rd}/chunks.npz"
np.savez_compressed(out, actions_norm=np.concatenate(X).astype(np.float32), t_call=np.concatenate(tc).astype(np.int16),
                    ep_index=np.concatenate(ei).astype(np.int32), task_id=np.array(tid, np.int16), episode=np.array(epi, np.int16),
                    success=np.array(suc, bool), steps=np.array(stp, np.int16))
print(f"OK episodes={len(fs)} chunks={sum(map(len, tc))} success={sum(suc)} shape=N×10×7 t_call=5씩 success=jsonl 일치 → {out} ({os.path.getsize(out) / 2**20:.2f} MB)")
PY
}
run1() {  # run1 <태그> <robot> <tasks> <trials> <nclient> <서버 추가 인자> <메모>
  local tag=$1 robot=$2 tasks=$3 trials=$4 nc=$5 sx=$6 note=$7 R=$H/results/$1 t0 rc
  [ -e "$R/summary.txt" ] && { log "EVAL $tag 이미 있음 — 건너뜀"; return 0; }
  log "EVAL $tag start (θ*=dart_a$ALPHA robot=$robot tasks=[$tasks] × $trials, nclient=$nc, 서버 serve_ecg.py ${sx//$H\/results\//}${note:+ · $note})"
  mkdir -p "$R"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_ecg config=pi05_libero dir=%s args=%s\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$TH" "$sx"
    printf 'client=eval_xarm7_chunks robot=%s suite=libero_spatial tasks=%s trials=%s nclient=%s seed=7 videos=default(ep0) MESA_SHADER_CACHE_DIR=local\n' "$robot" "$tasks" "$trials" "$nc"
    [ -n "$note" ] && printf 'note=%s\n' "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_CKPT_INFO="pi05_libero:$TH" TAG=$tag CONFIG=pi05_libero DIR=$TH ROBOT=$robot SUITE=libero_spatial TASKS="$tasks" TRIALS=$trials NCLIENT=$nc \
    SERVE_EXTRA_ARGS="$sx" bash $H/run_eval_ecg.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 서버: $(grep -o 'ECG guidance [A-Z]*.*' $DART_ROOT/eval/$tag/server.log | head -1 | sed "s#$H/results/##") | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개"
}
ev() {  # ev <태그> <robot> <tasks> <trials> <nclient> <서버 추가 인자> [메모]
  local tag=$1 n=$(( $(wc -w <<< "$3") * $4 )) c p
  run1 "$1" "$2" "$3" "$4" "$5" "$6" "${7:-}"
  c=$(check "$tag" $n)
  if [[ $c != OK* ]]; then
    log "무효 $tag: $c → 태그 전체를 ${tag}_r2 로 1번만 다시 (원본 보존)"
    run1 "${tag}_r2" "$2" "$3" "$4" "$5" "$6" "${7:+$7 · }r2 (원본 $tag 무효: $c)"
    c=$(check "${tag}_r2" $n); [[ $c == OK* ]] || stop "${tag}_r2 도 무효: $c"
    tag=${tag}_r2
  fi
  [ -e "$H/results/$tag/chunks.npz" ] && return 0
  p=$(pack "$tag" $n); log "묶음 $tag: $p"
  [[ $p == OK* ]] || stop "묶음 확인 미달 ($tag): $p"
}
bytask() {  # bytask <태그...> → "t<k> 성공/전체 길이중앙값(성공) …" 한 줄 + 성공 20 미만 task 목록 (마지막 줄)
  /usr/bin/python3 - "$H/results" "$@" <<'PY'
import glob, json, sys
import numpy as np
R, tags = sys.argv[1], sys.argv[2:]
rows = [json.loads(l) for t in tags for f in sorted(glob.glob(f"{R}/{t}/client*.jsonl")) for l in open(f) if l.strip()]
out, low = [], []
for k in sorted({r["task_id"] for r in rows}):
    rk = [r for r in rows if r["task_id"] == k]
    s = [r["steps"] for r in rk if r["success"]]
    out.append(f"t{k} {len(s)}/{len(rk)} (성공 길이 중앙값 {np.median(s) if s else float('nan'):.0f})")
    if len(s) < 20:
        low.append(f"t{k}")
print(" · ".join(out))
print("LOW " + " ".join(low))
PY
}

log "=== [b16] 시작 (job $PBS_JOBID, $(hostname), $GPU, θ*=t0 적응 α=$ALPHA, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT=$DART_ROOT, 남은 walltime $(remain_min)분) ==="

# ---- 준비 1. 환경·θ* ----
RS=$L/restore/status.txt
for s in repo uv_sync libero_venv osmesa; do grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 없음/실패"; done
[ -d "$TH/params" ] || stop "θ* 없음 ($TH) — EXP_B15_LOG.md 6절 순서로 다시 만들 것"
TL=$L/b16_theta.log
# 이 GPU 의 bf16 추론은 실행 (프로세스) 마다 조금씩 다르다 (12-01 13:1x 확인: 같은 코드·같은 체크포인트로 4번 중 2번은 20/20 정확히 일치, 2번은 최대 0.001~0.022 차이).
# 가중치가 다르면 20개가 소수 5자리까지 맞을 수 없으므로, 3번까지 돌려 한 번이라도 20/20 이면 같은 θ* 로 본다 (모든 시도를 기록).
: > "$TL"
for i in 1 2 3; do
  MEMF=0.4 py $H/ecg_body.py theta --dir "$TH" > "$TL.$i" 2>&1
  log "θ* 출력 대조 시도 $i: $(grep '^THETA θ' "$TL.$i" | sed 's/^THETA //')"
  if grep -q "^THETA_OK" "$TL.$i"; then cp "$TL.$i" "$TL"; break; fi
done
log "θ* $TH (합성: $(grep 'END rc=0' $L/dart_a0.4.log | tail -1 | sed 's/^[0-9-]* [0-9:]* //'))"
grep -q "^THETA_OK" "$TL" || stop "θ* 출력 대조 미달 (3번 모두 20/20 아님)"

# ---- 준비 2. 코드를 데이터 보기 전에 git commit ----
gitc "[16] (b16): ecg_body.py·러너·로그 — 데이터 보기 전 (잡 $PBS_JOBID, $(hostname))" $H/ecg_body.py $H/run_b16.sh $H/EXP_B16_LOG.md

# ---- STOP1. θ* 를 Panda 에서 (t0 × 10, 가이던스 꺼짐) ----
ev b16_s1_panda_t0 Panda 0 10 5 "--seed 0" "STOP1 Panda 시험 주행"
T1=$(pick b16_s1_panda_t0); S1=$(check "$T1" 10 | sed -n 's/.*success=\([0-9]*\).*/\1/p')
log "STOP1: $T1 성공 ${S1:-?}/10 (기준 ≥ 7), $(check "$T1" 10) | 묶음: $(tail -1 "$ST" | grep -o 'OK episodes.*' | head -1)"
[ -n "$S1" ] && [ "$S1" -ge 7 ] || stop "STOP1 미달: θ* 가 Panda t0 에서 ${S1:-?}/10 (< 7) — A 를 만들 수 없음"
gitc "[16] (b16): STOP1 Panda 시험 주행 (잡 $PBS_JOBID, $(hostname))" $H/results/b16_s1_panda_t0*
log "STOP1 통과 → Panda 수집"

# ---- Panda 수집 600 에피소드 (NCLIENT=5, TRIALS=50) ----
need $(( 3 * PER_TAG_MIN + 10 )) "Panda 수집"
ev b16_cal_panda_rep1 Panda "$CAL" 50 5 "--seed 0" "보정 task, 가이던스 꺼짐 (b12_cal_dart 와 같은 경로)"
ev b16_cal_panda_rep2 Panda "$CAL" 50 5 "--seed 1" "보정 task, 가이던스 꺼짐 (b12_cal_dart 와 같은 경로)"
ev b16_rep_panda_rep1 Panda "$REP" 50 5 "--seed 0 --clf $CLFN --w 0" "보고 task, w=0 (b12g_rep_w0 와 같은 경로)"
BC=$(bytask $(pick b16_cal_panda_rep1) $(pick b16_cal_panda_rep2)); BR=$(bytask $(pick b16_rep_panda_rep1))
XC=$(bytask b12_cal_dart_rep1 b12_cal_dart_rep2 | head -1); XR=$(bytask b12g_rep_w0_rep1 b12g_rep_w0_rep2 | head -1)
log "수집 Panda 보정: $(echo "$BC" | head -1) | xArm7 보정: $XC"
log "수집 Panda 보고: $(echo "$BR" | head -1) | xArm7 보고: $XR"
gitc "[16] (b16): Panda 수집 600 에피소드 (θ*, 잡 $PBS_JOBID, $(hostname))" $H/results/b16_cal_panda_rep* $H/results/b16_rep_panda_rep*
LOW="$(echo "$BC" | sed -n 's/^LOW *//p') $(echo "$BR" | sed -n 's/^LOW *//p')"
[ -z "${LOW// /}" ] || stop "Panda 성공 에피소드가 20개 미만인 task: $LOW"
log "수집 확인 통과 (태그마다 200행·errors 0, task 마다 Panda 성공 ≥ 20)"

# ---- 분류기·지표 ----
ML=$L/b16_main.log
log "분류기 학습·평가 시작 (ecg_body.py main; 학습 시드 3개 × (5-폴드 5 + task 하나 빼기 4 + 최종 1 + 라벨 섞기 5) = 45회, 1회 약 40s → 약 35분)"
py $H/ecg_body.py main --out "$DART_ROOT/b16/clf" > "$ML" 2>&1 || stop "ecg_body.py main 실패 ($ML): $(tail -1 "$ML")"
log "학습 $(grep -c '^\[clf\] .*best step' "$ML")회 (이번 실행)"
log "$(grep '^VERDICT' "$ML")"
gitc "[16] (b16): 몸 차이 분류기 지표 1·2, 판정 (잡 $PBS_JOBID, $(hostname))" $H/results/b16_auc.json $H/results/b16_auc.md $H/results/b16_train_log.json $H/results/b16_scores.npz
up_videos
log "=== [b16] STOP2 — 여기서 멈춤 ==="
