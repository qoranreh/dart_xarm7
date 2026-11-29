#!/usr/bin/env bash
# [12] DART + ECG 2단계 (b12g): 분류기 가이던스를 켜면 θ*(t0 적응, α=0.4) 의 보고 task 성공률이 오르나.
# 순서: 준비 확인 (θ*·분류기 sha256) → STOP1-A 단위 시험 (b12g_summary.py unit) → 코드 git commit (데이터 보기 전)
#       → STOP1-B 보고 task 대조군 w=0 × 2 (t1 t3 t5 t7 × 0–49, --seed 0 / 1) + 보고 task AUC (최종 분류기 그대로)
#       → 고르기: 보정 task (t0 t2 t4 t6 × 0–49, --seed 0) w=0 + 후보 (all·low × w) → b12g_summary.py select → git commit
#       → 본 평가: 고른 (식, w) 로 보고 task × 2 → b12g_summary.py final → git commit → 영상 HF 백업 → STOP2 에서 멈춤.
# 대조군은 "가이던스 꺼짐" 이 아니라 같은 경로의 w=0 (--clf 최종 분류기 --w 0). 식 all = --t-max 1.0 (기본), low = --t-max 0.5.
# 보고 task 결과로는 아무것도 고르지 않는다. 분류기는 다시 학습하지 않는다. 결과 태그는 전부 b12g_.
# 평가 틀은 run_b12.sh 와 같다 (run_eval_ecg.sh, exp6_env v0, 클라이언트 5개 seed 7, 영상 기본값, 렌더 캐시 잡 로컬, 묶음 chunks.npz,
#   무효 태그는 원본을 두고 <태그>_r2 로 1번만). 단계 시작 전에 남은 walltime 을 보고 모자라면 단계 경계에서 멈춘다.
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b12g.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b12g.txt. 끝난 태그 (summary.txt 있음) 는 건너뜀 → 중간에 죽으면 다시 띄우면 이어서.
# 잡 끝 시각을 알면 $DART_ROOT/eval/b12g_job_end.txt 에 'YYYY-MM-DD HH:MM' 한 줄 (없으면 잡 폴더 생성 시각 + 72h 로 봄).
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
ALPHA=0.4; TH=$CK/dart_a$ALPHA
CLFN=$H/results/b12_clf_final.npz
CAL="0 2 4 6"; REP="1 3 5 7"
PER_TAG_MIN=40                               # 200 에피소드 한 태그 (1단계 실측 2101~2181s + 서버 기동)
ST=$DART_ROOT/eval/status_b12g.txt; RL=$DART_ROOT/eval/run_b12g.log; mkdir -p "$(dirname "$ST")" "$L" "$DART_ROOT/b12g"
exec 9> "$DART_ROOT/eval/run_b12g.lock"; flock -n 9 || { echo "run_b12g.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 "$@"; }
free_g() { df -BG --output=avail "$(readlink -f "$DART_ROOT")" | tail -1 | tr -dc 0-9; }
py() { ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMF:-0.1} .venv/bin/python "$@" ); }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)

up_videos() {  # b12g 평가 영상 전부 → HF b12g/videos/<태그>/ (사용자 상시 지시)
  local VS=$DART_ROOT/b12g_videos n=0 d t
  for d in "$DART_ROOT"/eval/b12g_*/videos; do
    ls "$d"/*.mp4 > /dev/null 2>&1 || continue
    t=$(basename "$(dirname "$d")"); mkdir -p "$VS/$t"; ln -f "$d"/*.mp4 "$VS/$t/"; n=$(( n + $(ls "$d"/*.mp4 | wc -l) ))
  done
  [ "$n" -gt 0 ] || { log "영상 없음 — HF 업로드 안 함"; return 0; }
  ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$VS" b12g/videos "(b12g 평가 영상, 기본값 = task 마다 ep0)" ) > $L/b12g_hf_videos.log 2>&1
  log "HF b12g/videos rc=$? (영상 $n개): $(grep '^b12g/videos:' $L/b12g_hf_videos.log | tail -1)$(grep -o 'Private storage limit reached' $L/b12g_hf_videos.log | head -1)"
}
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; up_videos; log "=== [b12g] STOPPED ==="; exit 0; }
remain_min() {  # 잡 남은 시간 (분). 잡 끝 파일이 없으면 잡 폴더 생성 시각 + 72h (coss_agpu 기본)
  local JE=$DART_ROOT/eval/b12g_job_end.txt b
  if [ -s "$JE" ]; then echo $(( ( $(date -d "$(head -1 "$JE")" +%s) - $(date +%s) ) / 60 )); return; fi
  b=$(stat -c %W "/var/tmp/pbs.$PBS_JOBID" 2>/dev/null || echo 0)
  [ "$b" -gt 0 ] && echo $(( ( b + 72 * 3600 - $(date +%s) ) / 60 )) || echo 99999
}
need() {  # need <분> <단계 이름> — 모자라면 단계 경계에서 멈춤
  local rem; rem=$(remain_min)
  [ "$rem" -ge "$1" ] || stop "남은 walltime ${rem}분 < 필요 $1분 — $2 시작 안 함"
  log "남은 walltime ${rem}분 ≥ 필요 $1분 → $2"
}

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
run1() {  # run1 <태그> <tasks> <trials> <nclient> <서버 추가 인자> <메모>
  local tag=$1 tasks=$2 trials=$3 nc=$4 sx=$5 note=$6 R=$H/results/$1 t0 rc
  [ -e "$R/summary.txt" ] && { log "EVAL $tag 이미 있음 — 건너뜀"; return 0; }
  while ps -eo args | grep -qE "[d]omain_arithmetic|[c]ompare_merge"; do sleep 30; done
  log "EVAL $tag start (θ*=dart_a$ALPHA robot=XArm7 tasks=[$tasks] × $trials, 서버 serve_ecg.py ${sx//$H\/results\//}${note:+ · $note})"
  mkdir -p "$R"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_ecg config=pi05_libero dir=%s args=%s\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$TH" "$sx"
    printf 'client=eval_xarm7_chunks robot=XArm7 suite=libero_spatial tasks=%s trials=%s nclient=%s seed=7 videos=default(ep0) MESA_SHADER_CACHE_DIR=local\n' "$tasks" "$trials" "$nc"
    [ -n "$note" ] && printf 'note=%s\n' "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_CKPT_INFO="pi05_libero:$TH" TAG=$tag CONFIG=pi05_libero DIR=$TH ROBOT=XArm7 SUITE=libero_spatial TASKS="$tasks" TRIALS=$trials NCLIENT=$nc \
    SERVE_EXTRA_ARGS="$sx" bash $H/run_eval_ecg.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 서버: $(grep -o 'ECG guidance ON.*' $DART_ROOT/eval/$tag/server.log | head -1 | sed "s#$H/results/##") | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개"
}
ev() {  # ev <태그> <tasks> <trials> <nclient> <서버 추가 인자> [메모] — 무효면 <태그>_r2 로 1번만 (원본 보존). 유효하면 묶음을 chunks.npz 로.
  local tag=$1 n=$(( $(wc -w <<< "$2") * $3 )) c p
  run1 "$1" "$2" "$3" "$4" "$5" "${6:-}"
  c=$(check "$tag" $n)
  if [[ $c != OK* ]]; then
    log "무효 $tag: $c → 태그 전체를 ${tag}_r2 로 1번만 다시 (원본 보존)"
    run1 "${tag}_r2" "$2" "$3" "$4" "$5" "${6:+$6 · }r2 (원본 $tag 무효: $c)"
    c=$(check "${tag}_r2" $n); [[ $c == OK* ]] || stop "${tag}_r2 도 무효: $c"
    tag=${tag}_r2
  fi
  [ -e "$H/results/$tag/chunks.npz" ] && return 0
  p=$(pack "$tag" $n); log "묶음 $tag: $p"
  [[ $p == OK* ]] || stop "묶음 확인 미달 ($tag): $p"
}
inrange() {  # inrange <태그> <기대 행 수> <하한> <상한> — 성공 수가 범위 밖이면 멈춤
  local t; t=$(pick "$1"); local s; s=$(check "$t" "$2" | sed -n 's/.*success=\([0-9]*\).*/\1/p')
  if [ -n "$s" ] && [ "$s" -ge "$3" ] && [ "$s" -le "$4" ]; then log "확인 $t: 성공 $s/$2 (기대 $3~$4) 통과"; else stop "확인 미달 $t: 성공 ${s:-?}/$2 (기대 $3~$4)"; fi
}

log "=== [b12g] 시작 (job $PBS_JOBID, $(hostname), $GPU, θ*=t0 적응 α=$ALPHA, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT -> $(readlink -f $DART_ROOT), 여유 $(free_g)G, 남은 walltime $(remain_min)분) ==="

# ---- 준비 1·2. θ* 와 분류기 ----
[ -d "$TH/params" ] || stop "θ* 없음 ($TH) — EXP_B12_LOG.md 의 복원·합성 순서로 다시 만들 것"
SH=$H/results/b12g_theta_sha256.txt
if [ ! -s "$SH" ]; then
  ( cd "$TH" && find params assets -type f | LC_ALL=C sort | xargs sha256sum ) > "$SH.tmp" && mv "$SH.tmp" "$SH"
fi
log "θ* $TH: 파일 $(wc -l < "$SH")개, $(du -sh "$TH/params" | cut -f1), params+assets 묶음 sha256 = $(sha256sum < "$SH" | cut -c1-64) (파일별: results/b12g_theta_sha256.txt), 합성 로그: $(tail -1 $L/dart_a$ALPHA.log 2>/dev/null)"
( cd ~/hayeon && git diff --quiet 5b0506f -- dart_xarm7/results/b12_clf_final.npz ) || stop "분류기 b12_clf_final.npz 가 커밋 5b0506f 의 것과 다름"
log "분류기 $CLFN = 커밋 5b0506f 의 것 (git diff 없음), sha256 = $(sha256sum "$CLFN" | cut -c1-64)"

# ---- STOP1-A. 단위 시험 (로봇 없음) ----
UJ=$H/results/b12g_unit.json; UL=$L/b12g_unit.log; OLD=$DART_ROOT/b12g/serve_ecg_9dee950.py
( cd ~/hayeon && git show 9dee950:dart_xarm7/serve_ecg.py ) > "$OLD" || stop "수정 전 serve_ecg.py (9dee950) 를 꺼내지 못함"
if [ ! -s "$UJ" ] || ! grep -q "^U_" "$UL" 2>/dev/null; then
  log "STOP1-A 단위 시험 시작 (b12g_summary.py unit; 수정 전 코드 = 커밋 9dee950)"
  MEMF=0.5 py $H/b12g_summary.py unit --dir "$TH" --old "$OLD" --out "$UJ" > "$UL" 2>&1 || stop "단위 시험 실행 실패 ($UL): $(tail -1 "$UL")"
fi
log "STOP1-A: $(grep '^UNIT ' "$UL" | sed 's/^UNIT //')"
grep '^UNIT4 ' "$UL" | sed 's/^UNIT4 //' | while read -r l; do log "STOP1-A 4: $l"; done
grep -q "^U_OK" "$UL" || stop "STOP1-A 미달"
CANDS=$(/usr/bin/python3 -c "
import json; [print(c['form'], c['w'], c['t_max'], c['tag']) for c in json.load(open('$UJ'))['candidates']]")
NC=$(wc -l <<< "$CANDS")
log "후보 $NC개: $(grep '^CANDS ' "$UL" | sed 's/^CANDS //')"

# ---- 준비 3. 코드·단위 시험을 데이터 보기 전에 git commit ----
gitc "[12] ECG 2단계 (b12g): serve_ecg.py --t-max, 러너·집계, STOP1-A 단위 시험 — 데이터 보기 전 (잡 $PBS_JOBID, $(hostname))" \
  $H/serve_ecg.py $H/run_b12g.sh $H/b12g_summary.py $H/EXP_B12G_LOG.md $UJ $SH

# ---- STOP1-B. 보고 task 대조군 (같은 경로의 w=0) + 보고 task AUC ----
if [ ! -e "$H/results/b12g_rep_w0_rep2/chunks.npz" ] && [ ! -e "$H/results/b12g_rep_w0_rep2_r2/chunks.npz" ]; then need $(( 2 * PER_TAG_MIN + 10 )) "STOP1-B 보고 task 대조군"; fi
ev b12g_rep_w0_rep1 "$REP" 50 5 "--seed 0 --clf $CLFN --w 0" "대조군 w=0"
inrange b12g_rep_w0_rep1 200 115 163
ev b12g_rep_w0_rep2 "$REP" 50 5 "--seed 1 --clf $CLFN --w 0" "대조군 w=0"
inrange b12g_rep_w0_rep2 200 115 163
py $H/b12g_summary.py auc --tags b12g_rep_w0_rep1 b12g_rep_w0_rep2 --out $H/results/b12g_rep_auc.json > $L/b12g_auc.log 2>&1 || stop "보고 task AUC 계산 실패 ($L/b12g_auc.log): $(tail -1 $L/b12g_auc.log)"
log "STOP1-B: $(grep '^REP_AUC ' $L/b12g_auc.log | sed 's/^REP_AUC //')"
gitc "[12] ECG 2단계 (b12g): STOP1-B 보고 task 대조군 w=0 × 2, 보고 task AUC (잡 $PBS_JOBID, $(hostname))" $H/results/b12g_rep_w0_rep* $H/results/b12g_rep_auc.json
grep -q "^AUC_OK" $L/b12g_auc.log || stop "STOP1-B 미달: 보고 task AUC 의 CI 하한 ≤ 0.50 — 분류기가 보고 task 로 옮겨가지 않음. 보정 task 평가를 계속할지는 사용자가 정함"
log "STOP1 자동 통과 → 고르기"

# ---- 고르기: 보정 task, w=0 + 후보 ----
TODO=0; for t in b12g_cal_w0 $(awk '{print $4}' <<< "$CANDS"); do [ -e "$H/results/$t/summary.txt" ] || TODO=$((TODO + 1)); done
[ "$TODO" -gt 0 ] && need $(( TODO * PER_TAG_MIN + 10 )) "고르기 (남은 태그 $TODO개)"
ev b12g_cal_w0 "$CAL" 50 5 "--seed 0 --clf $CLFN --w 0" "대조군 w=0"
inrange b12g_cal_w0 200 138 186
while read -r form w tm tag <&3; do
  ev "$tag" "$CAL" 50 5 "--seed 0 --clf $CLFN --w $w --t-max $tm" "식 $form w=$w"
done 3<<< "$CANDS"
py $H/b12g_summary.py select > $L/b12g_select.log 2>&1 || stop "b12g_summary.py select 실패 ($L/b12g_select.log): $(tail -1 $L/b12g_select.log)"
grep '^| `' $L/b12g_select.log | while read -r l; do log "고르기: $l"; done
log "고르기: $(grep '^SELECTED ' $L/b12g_select.log)"
gitc "[12] ECG 2단계 (b12g): 보정 task 후보 $NC개 + w=0, (식, w) 고름 — 본 평가 전 (잡 $PBS_JOBID, $(hostname))" \
  $H/results/b12g_cal_* $H/results/b12g_select.json
grep -q "^SEL_OK" $L/b12g_select.log || stop "고르기 자동 통과 기준 미달 (고른 후보 < w=0 이거나 t2+t6 가 5 넘게 낮음) — 본 평가 안 함"
read -r SF SW STM <<< "$(/usr/bin/python3 -c "
import json; s = json.load(open('$H/results/b12g_select.json'))['selected']; print(s['form'], format(s['w'], 'g'), s['t_max'])")"
case "$SF" in all|low) ;; *) stop "고른 후보 읽기 실패 ('$SF' '$SW' '$STM')" ;; esac
log "고르기 자동 통과 → 본 평가 (식 $SF, w=$SW, --t-max $STM)"

# ---- 본 평가: 보고 task, 고른 (식, w) ----
if [ ! -e "$H/results/b12g_rep_sel_rep2/chunks.npz" ] && [ ! -e "$H/results/b12g_rep_sel_rep2_r2/chunks.npz" ]; then need $(( 2 * PER_TAG_MIN + 10 )) "본 평가"; fi
ev b12g_rep_sel_rep1 "$REP" 50 5 "--seed 0 --clf $CLFN --w $SW --t-max $STM" "고른 후보: 식 $SF w=$SW"
ev b12g_rep_sel_rep2 "$REP" 50 5 "--seed 1 --clf $CLFN --w $SW --t-max $STM" "고른 후보: 식 $SF w=$SW"
py $H/b12g_summary.py final > $L/b12g_final.log 2>&1 || stop "b12g_summary.py final 실패 ($L/b12g_final.log): $(tail -1 $L/b12g_final.log)"
log "본 평가: $(grep '^VERDICT ' $L/b12g_final.log)"
gitc "[12] ECG 2단계 (b12g): 보고 task 본 평가 (식 $SF, w=$SW) 표·판정 (잡 $PBS_JOBID, $(hostname))" \
  $H/results/b12g_rep_sel_rep* $H/results/b12g_table.md $H/results/b12g_summary.json
up_videos
log "=== [b12g] STOP2 — 여기서 멈춤 ==="
