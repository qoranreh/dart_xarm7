#!/usr/bin/env bash
# [15] (b15) 미는 대신 고르기 — θ*(t0 적응, α=0.4) 가 낸 후보 묶음 8개 중 "그 task 에서 배운 분류기" 점수가 가장 높은 것을 실행 (평가만).
# 순서: 준비 확인 (θ* sha256, 환경) → 관문 A1 (로봇 없음, [14] 의 기록용 값) → STOP1 단위 시험 (serve_bon.py --selftest) → 코드 git commit
#       → 수집 (통과 task 마다 b15_col_t<K>_rep1..4, --seed 10..13, --n 1, 분류기 없음) → 분류기 (task 마다 하나, 초기 상태 0–24) + 관문 A2 (25–49)
#       → 관문 B 시험 주행 (b15_pilot_t<K>, --n 8, 초기 상태 0–4) → 본 평가 (b15_t<K>_n1_rep1..4 / _n8_rep1..4, --seed 0..3) → b15_summary.py final → STOP2.
# 대조군은 같은 서버 (serve_bon.py) 의 N=1. t1·t3 는 돌리지 않는다. 결과 태그는 전부 b15_. 평가 틀은 run_b12g.sh 와 같다
#   (exp6_env v0, 클라이언트 5개 seed 7, 영상 기본값, 렌더 캐시 잡 로컬, 묶음 chunks.npz, 무효 태그는 <태그>_r2 로 1번만).
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b15.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b15.txt. 끝난 태그 (summary.txt 있음) 는 건너뜀. 잡 끝 시각을 알면 $DART_ROOT/eval/b15_job_end.txt 에 'YYYY-MM-DD HH:MM'.
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
ALPHA=0.4; TH=$CK/dart_a$ALPHA
PER_TAG_MIN=12                               # 50 에피소드 한 태그 (200 에피소드 = 34~41분 실측의 1/4 + 서버 기동)
ST=$DART_ROOT/eval/status_b15.txt; RL=$DART_ROOT/eval/run_b15.log; mkdir -p "$(dirname "$ST")" "$L" "$DART_ROOT/b15"
exec 9> "$DART_ROOT/eval/run_b15.lock"; flock -n 9 || { echo "run_b15.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 "$@"; }
py() { ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMF:-0.1} .venv/bin/python "$@" ); }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)

up_videos() {  # b15 평가 영상 전부 → HF b15/videos/<태그>/ (사용자 상시 지시)
  local VS=$DART_ROOT/b15_videos n=0 d t
  for d in "$DART_ROOT"/eval/b15_*/videos; do
    ls "$d"/*.mp4 > /dev/null 2>&1 || continue
    t=$(basename "$(dirname "$d")"); mkdir -p "$VS/$t"; ln -f "$d"/*.mp4 "$VS/$t/"; n=$(( n + $(ls "$d"/*.mp4 | wc -l) ))
  done
  [ "$n" -gt 0 ] || { log "영상 없음 — HF 업로드 안 함"; return 0; }
  ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$VS" b15/videos "(b15 평가 영상, 기본값 = task 마다 ep0)" ) > $L/b15_hf_videos.log 2>&1
  log "HF b15/videos rc=$? (영상 $n개): $(grep '^b15/videos:' $L/b15_hf_videos.log | tail -1)$(grep -o 'Private storage limit reached' $L/b15_hf_videos.log | head -1)"
}
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; up_videos; log "=== [b15] STOPPED ==="; exit 0; }
remain_min() {
  local JE=$DART_ROOT/eval/b15_job_end.txt b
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
pack() {  # pack <태그> <기대 에피소드 수> — 에피소드별 npz 를 results/<태그>/chunks.npz 하나로 (압축). jsonl 과 대조. bon_scores·bon_pick 이 있으면 같이. → "OK …" / "BAD …"
  /usr/bin/python3 - "$DART_ROOT/eval/$1/chunks" "$H/results/$1" "$2" <<'PY'
import glob, json, os, sys
import numpy as np
cd, rd, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = {(x["task_id"], x["episode"]): x for f in sorted(glob.glob(f"{rd}/client*.jsonl")) for x in map(json.loads, filter(str.strip, open(f)))}
fs = sorted(glob.glob(f"{cd}/t*_ep*.npz"))
bad, X, tc, ei, tid, epi, suc, stp, BS, BP = [], [], [], [], [], [], [], [], [], []
eps = []
for f in fs:
    z = np.load(f)
    eps.append((int(z["task_id"]), int(z["episode"]), z))
for i, (t, e, z) in enumerate(sorted(eps, key=lambda x: x[:2])):
    a, c, s, st = z["actions_norm"], z["t_call"], bool(z["success"]), int(z["steps"])
    r = rows.get((t, e))
    calls = -(-(st + (1 if s else 0)) // 5)
    if r is None or bool(r["success"]) != s or int(r["steps"]) != st: bad.append(f"t{t}ep{e}: jsonl 불일치")
    if a.shape != (len(c), 10, 7) or a.dtype != np.float32: bad.append(f"t{t}ep{e}: 모양 {a.shape} {a.dtype}")
    if not np.array_equal(c, 5 * np.arange(len(c))): bad.append(f"t{t}ep{e}: t_call 이 5 간격 아님")
    if len(c) != calls: bad.append(f"t{t}ep{e}: N={len(c)} ≠ 호출 수 {calls}")
    if not np.isfinite(a).all(): bad.append(f"t{t}ep{e}: nan/inf")
    if "bon_scores" in z.files:
        if len(z["bon_scores"]) != len(c) or len(z["bon_pick"]) != len(c): bad.append(f"t{t}ep{e}: bon 길이 불일치")
        BS.append(z["bon_scores"]); BP.append(z["bon_pick"])
    X.append(a); tc.append(c); ei.append(np.full(len(c), i)); tid.append(t); epi.append(e); suc.append(s); stp.append(st)
if len(fs) != n or len(rows) != n: bad.append(f"npz {len(fs)}개 / jsonl {len(rows)}행 ≠ {n}")
if BS and len(BS) != len(X): bad.append("bon_scores 가 일부 에피소드에만 있음")
if bad:
    print("BAD " + "; ".join(bad[:5]) + (f" … 외 {len(bad) - 5}" if len(bad) > 5 else "")); sys.exit()
out = f"{rd}/chunks.npz"
extra = {"bon_scores": np.concatenate(BS).astype(np.float32), "bon_pick": np.concatenate(BP).astype(np.int16)} if BS else {}
np.savez_compressed(out, actions_norm=np.concatenate(X).astype(np.float32), t_call=np.concatenate(tc).astype(np.int16),
                    ep_index=np.concatenate(ei).astype(np.int32), task_id=np.array(tid, np.int16), episode=np.array(epi, np.int16),
                    success=np.array(suc, bool), steps=np.array(stp, np.int16), **extra)
print(f"OK episodes={len(fs)} chunks={sum(map(len, tc))} success={sum(suc)}" + (f" bon_scores={extra['bon_scores'].shape}" if BS else "") + f" → {out} ({os.path.getsize(out) / 2**20:.2f} MB)")
PY
}
run1() {  # run1 <태그> <tasks> <trials> <nclient> <서버 추가 인자> <메모>
  local tag=$1 tasks=$2 trials=$3 nc=$4 sx=$5 note=$6 R=$H/results/$1 t0 rc
  [ -e "$R/summary.txt" ] && { log "EVAL $tag 이미 있음 — 건너뜀"; return 0; }
  while ps -eo args | grep -qE "[d]omain_arithmetic|[c]ompare_merge"; do sleep 30; done
  log "EVAL $tag start (θ*=dart_a$ALPHA robot=XArm7 tasks=[$tasks] × $trials, 서버 serve_bon.py ${sx//$H\/results\//}${note:+ · $note})"
  mkdir -p "$R"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_bon config=pi05_libero dir=%s args=%s\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$TH" "$sx"
    printf 'client=eval_xarm7_chunks robot=XArm7 suite=libero_spatial tasks=%s trials=%s nclient=%s seed=7 videos=default(ep0) MESA_SHADER_CACHE_DIR=local\n' "$tasks" "$trials" "$nc"
    [ -n "$note" ] && printf 'note=%s\n' "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_CKPT_INFO="pi05_libero:$TH" TAG=$tag CONFIG=pi05_libero DIR=$TH ROBOT=XArm7 SUITE=libero_spatial TASKS="$tasks" TRIALS=$trials NCLIENT=$nc \
    SERVE_EXTRA_ARGS="$sx" bash $H/run_eval_bon.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 서버: $(grep -o 'BON: .*' $DART_ROOT/eval/$tag/server.log | head -1 | sed "s#$H/results/##") | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개"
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
succ() { check "$(pick "$1")" "$2" | sed -n 's/.*success=\([0-9]*\).*/\1/p'; }
passlist() { sed -n 's/^PASS *//p' "$1" | tail -1; }

log "=== [b15] 시작 (job $PBS_JOBID, $(hostname), $GPU, θ*=t0 적응 α=$ALPHA, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT=$DART_ROOT, 남은 walltime $(remain_min)분) ==="

# ---- 준비: 환경·θ* ----
RS=$L/restore/status.txt
for s in repo uv_sync libero_venv osmesa; do grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 없음/실패"; done
TS=$L/theta_restore_status.txt
until grep -qE "=== THETA_(DONE|MISMATCH) ===" "$TS" 2>/dev/null || ! pgrep -f b15_theta_restore.sh > /dev/null; do sleep 30; done  # 복원이 도는 동안 기다림
grep -q "THETA_DONE" "$TS" || stop "θ* 복원 실패: $(tail -1 "$TS")"
[ -d "$TH/params" ] || stop "θ* 없음 ($TH)"
log "θ*: $(grep 'θ\* 확인' "$TS" | tail -1 | sed 's/^[0-9-]* [0-9:]* //') | 합성: $(grep 'MERGE α=0.4 2' "$TS" | tail -1 | sed 's/^[0-9-]* [0-9:]* MERGE α=0.4 //')"

# ---- 관문 A1 (로봇 없음, 가장 먼저) ----
py $H/b15_summary.py a1 > $L/b15_a1.log 2>&1 || stop "관문 A1 계산 실패 ($L/b15_a1.log): $(tail -1 $L/b15_a1.log)"
grep '^A1 ' $L/b15_a1.log | while read -r l; do log "관문 $l"; done
grep -q "^A1_OK" $L/b15_a1.log || { gitc "[15] (b15): 관문 A1 미달 기록" $H/results/b15_gateA1.json $H/EXP_B15_LOG.md; stop "관문 A1 미달: 두 task 모두 AUC < 0.55"; }
TASKS_A1=$(passlist $L/b15_a1.log); log "관문 A1 통과 task: $TASKS_A1"

# ---- STOP1 단위 시험 (로봇 없음) ----
SJ=$H/results/b15_selftest.json; SL=$L/b15_selftest.log
if [ ! -s "$SJ" ]; then
  log "STOP1 단위 시험 시작 (serve_bon.py --selftest, 분류기 = b12_clf_final.npz)"
  MEMF=0.7 py $H/serve_bon.py --config pi05_libero --dir "$TH" --clf $H/results/b12_clf_final.npz --selftest "$SJ" > "$SL" 2>&1 || stop "단위 시험 실행 실패 ($SL): $(tail -1 "$SL")"
fi
S1=$(/usr/bin/python3 - "$SJ" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"1 N=1 동등 max|Δactions| bf16 {r['t1_max_diff_actions_bf16']:.3g} (난수 경로 {r['t1_max_diff_actions_bf16_rngpath']:.3g}) ({'통과' if r['t1_pass'] else '미달'}) · "
      f"2 배치 일치 fp32 {r['t2_max_diff_fp32']:.3g} (bf16 {r['t2_max_diff_bf16']:.3g}; 후보끼리 최소 차이 {r['t2_min_pairwise_sep_fp32']:.3g}) ({'통과' if r['t2_pass'] else '미달'}) · "
      f"3 채점 일치 {r['t3_max_diff_scores']:.3g}, pick=argmax {r['t3_pick_is_argmax']} ({'통과' if r['t3_pass'] else '미달'}) · 4 지연 N=1 {r['t4_ms_n1']:.0f} ms / N=8 {r['t4_ms_n8']:.0f} ms")
print("S_OK" if r["pass_all"] else "S_FAIL")
PY
)
log "STOP1 단위 시험: $(echo "$S1" | head -1)"
echo "$S1" | tail -1 | grep -q S_OK || stop "STOP1 단위 시험 미달"
N8MS=$(/usr/bin/python3 -c "import json; print(round(json.load(open('$SJ'))['t4_ms_n8']))")
[ "$N8MS" -le 1000 ] || log "주의: N=8 호출당 지연 ${N8MS} ms > 1초"
log "STOP1 자동 통과 → 수집. 예상 (태그 50 에피소드 ≈ ${PER_TAG_MIN}분, N=8 은 호출당 ${N8MS} ms): task 당 수집 4태그 + 본 평가 8태그 + 시험 주행 ≈ $(( 13 * PER_TAG_MIN ))분"
gitc "[15] (b15): serve_bon.py·러너·집계, eval_xarm7_chunks.py bon 저장, 관문 A1·STOP1 — 데이터 보기 전 (잡 $PBS_JOBID, $(hostname))" \
  $H/serve_bon.py $H/run_eval_bon.sh $H/run_b15.sh $H/b15_summary.py $H/eval_xarm7_chunks.py $H/EXP_B15_LOG.md $H/results/b15_gateA1.json $SJ

# ---- 수집 (관문 A1 을 통과한 task 만): task 당 200 에피소드, --n 1, 분류기 없음 ----
TASKS_COL=""
for K in $TASKS_A1; do
  need $(( 4 * PER_TAG_MIN + 5 )) "수집 t$K"
  for r in 1 2 3 4; do ev b15_col_t${K}_rep$r "$K" 50 5 "--seed $(( 9 + r )) --n 1" "수집 (분류기 없음)"; done
  tot=0; for r in 1 2 3 4; do tot=$(( tot + $(succ b15_col_t${K}_rep$r 50) )); done
  case $K in 5) lo=15; hi=65 ;; 7) lo=105; hi=155 ;; *) lo=0; hi=200 ;; esac
  if [ "$tot" -ge "$lo" ] && [ "$tot" -le "$hi" ]; then log "수집 t$K: 성공 $tot/200 (기대 $lo~$hi) 통과"; TASKS_COL="$TASKS_COL $K"; else stop "수집 t$K: 성공 $tot/200 이 기대 $lo~$hi 밖"; fi
done
gitc "[15] (b15): 수집 (task$TASKS_COL, 각 200 에피소드, N=1) (잡 $PBS_JOBID, $(hostname))" $H/results/b15_col_*

# ---- 분류기 (task 마다 하나) + 관문 A2 ----
MEMF=0.3 py $H/b15_summary.py clf --tasks $TASKS_COL --out "$DART_ROOT/b15/clf" > $L/b15_clf.log 2>&1 || stop "분류기 학습 실패 ($L/b15_clf.log): $(tail -1 $L/b15_clf.log)"
grep '^CLF ' $L/b15_clf.log | while read -r l; do log "분류기·관문 A2 $l"; done
gitc "[15] (b15): task 별 분류기 + 관문 A2 (잡 $PBS_JOBID, $(hostname))" $H/results/b15_clf_t*.npz $H/results/b15_clf.json
grep -q "^A2_OK" $L/b15_clf.log || stop "관문 A2 미달: 통과한 task 없음"
TASKS_A2=$(passlist $L/b15_clf.log); log "관문 A2 통과 task: $TASKS_A2"

# ---- 관문 B: 시험 주행 (초기 상태 0–4, --n 8) ----
for K in $TASKS_A2; do
  ev b15_pilot_t$K "$K" 5 5 "--seed 0 --clf $H/results/b15_clf_t$K.npz --n 8" "관문 B 시험 주행"
done
py $H/b15_summary.py gateb --tasks $TASKS_A2 > $L/b15_gateb.log 2>&1 || stop "관문 B 계산 실패 ($L/b15_gateb.log): $(tail -1 $L/b15_gateb.log)"
grep '^GATEB ' $L/b15_gateb.log | while read -r l; do log "관문 B $l"; done
gitc "[15] (b15): 관문 B 시험 주행 — 본 평가 전 (잡 $PBS_JOBID, $(hostname))" $H/results/b15_pilot_* $H/results/b15_gateB.json
grep -q "^B_OK" $L/b15_gateb.log || stop "관문 B 미달: 고를 여지가 없음 (통과한 task 없음)"
TASKS_B=$(passlist $L/b15_gateb.log); log "관문 B 통과 task: $TASKS_B → 본 평가"

# ---- 본 평가 (관문을 모두 통과한 task 만): task 당 N=1 4태그 + N=8 4태그 ----
for K in $TASKS_B; do
  need $(( 8 * PER_TAG_MIN + 10 )) "본 평가 t$K"
  for r in 1 2 3 4; do
    ev b15_t${K}_n1_rep$r "$K" 50 5 "--seed $(( r - 1 )) --clf $H/results/b15_clf_t$K.npz --n 1" "대조군 N=1"
    ev b15_t${K}_n8_rep$r "$K" 50 5 "--seed $(( r - 1 )) --clf $H/results/b15_clf_t$K.npz --n 8" "N=8 (점수 최고를 실행)"
  done
done
py $H/b15_summary.py final --tasks $TASKS_B > $L/b15_final.log 2>&1 || stop "b15_summary.py final 실패 ($L/b15_final.log): $(tail -1 $L/b15_final.log)"
log "본 평가: $(grep '^VERDICT ' $L/b15_final.log)"
gitc "[15] (b15): 본 평가 (task $TASKS_B, N=1 대 N=8) 표·판정 (잡 $PBS_JOBID, $(hostname))" $H/results/b15_t*_n1_rep* $H/results/b15_t*_n8_rep* $H/results/b15_table.md $H/results/b15_summary.json
up_videos
log "=== [b15] STOP2 — 여기서 멈춤 ==="
