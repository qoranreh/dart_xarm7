#!/usr/bin/env bash
# [13] 확장 B·C (b13x) — Spatial t0 시연 1쌍으로 만든 DART (δ·α* 그대로) 를 다른 suite 에서 평가. 학습 없음, 새로 고르는 것 없음.
# 순서: 사전 등록 commit → 준비 (체크포인트 확인·필요하면 θ0 받기·dart_a<α*> 합성·비례 확인, 준비 확인 b13x_prep.py) → STOP1 (b13x_s1_dart_sp, Spatial t1·t3 × 10)
#       → 1단계 Goal 표 3 (t1 t3 t5 t7 × 50, 태그 4개) → 집계·commit → 2단계 넓히기 (블록 goalr → spr → obj → l10, task 당 20회) → STOP2 에서 멈춤.
# run_b13.sh 의 틀 (ev/run1/check/pick/merge/gitc, exp6_env v0, MESA 캐시 잡 로컬, summary.txt 가 있으면 건너뜀, 무효 태그는 <태그>_r2 로 1번만) + run1 에 SUITE 인자.
# 사용자 수정 (2026-12-01): 모든 평가를 영상 전부 저장 (--save-all-videos). 태그가 끝날 때마다 영상을 HF b13x/videos/<태그>/ 에 올린다.
#   HF 가 실패하면 아무것도 지우지 않고 기록만 하고 계속한다 (보고는 STOP2·STOPPED 때; 잡을 끝내기 전에 사용자 확인).
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b13x.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b13x.txt. 잡 끝 시각: $DART_ROOT/eval/b13x_job_end.txt ('YYYY-MM-DD HH:MM').
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
T0=$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero
AS=$(sed -n 's/^alpha_star=//p' $H/results/b13_alpha_choice.txt)
TH=$CK/dart_a$AS; TH04=$CK/dart_a0.4
ST=$DART_ROOT/eval/status_b13x.txt; RL=$DART_ROOT/eval/run_b13x.log; HFF=$DART_ROOT/eval/b13x_hf_failed.txt
mkdir -p "$(dirname "$ST")" "$L"
exec 9> "$DART_ROOT/eval/run_b13x.lock"; flock -n 9 || { echo "run_b13x.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 "$@"; }
free_g() { df -BG --output=avail "$(readlink -f "$1")" | tail -1 | tr -dc 0-9; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
hf_report() { [ -s "$HFF" ] && log "HF 업로드 실패 기록 ($(wc -l < "$HFF")건, 아무것도 지우지 않음): $(tr '\n' ';' < "$HFF")" || log "HF 업로드 실패 없음"; }
stop() { log "멈춤: $*"; hf_report; log "=== [b13x] STOPPED ==="; exit 0; }
up_tag() {  # up_tag <태그> — 그 태그의 영상 전부 → HF b13x/videos/<태그>/ (파일 수·크기 대조). 실패하면 2번 더 (60초 뒤), 그래도 실패면 기록만 (아무것도 지우지 않음)
  local t=$1 V=$DART_ROOT/eval/$1/videos n i
  n=$(ls "$V"/*.mp4 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { log "HF $t: 영상 없음"; return 0; }
  for i in 1 2 3; do
    ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$V" "b13x/videos/$t" "(b13x $t 영상 전부)" ) > $L/b13x_hf_$t.log 2>&1
    if grep -q "^b13x/videos/$t: .*크기 일치 True" $L/b13x_hf_$t.log; then
      log "HF b13x/videos/$t: 영상 $n개 올림 ($(grep "^b13x/videos/$t:" $L/b13x_hf_$t.log | tail -1 | sed "s#^b13x/videos/$t: ##"))"; return 0
    fi
    [ "$i" -lt 3 ] && sleep 60
  done
  echo "$(date '+%F %T') $t ($n개): $(tail -1 $L/b13x_hf_$t.log | cut -c1-200)$(grep -o 'Private storage limit reached' $L/b13x_hf_$t.log | head -1)" >> "$HFF"
  log "HF $t 실패 (3번) — 영상은 $V 에 그대로 둠, 아무것도 지우지 않음: $(tail -1 $L/b13x_hf_$t.log | cut -c1-160)"
  return 1
}

hf_sha() {  # hf_sha <로컬 폴더> <HF 폴더> — LFS 파일 내용의 sha256 을 HF 메타데이터와 대조 (크기만 맞고 내용이 빈 파일을 잡는다) → "OK n/n" / "BAD …"
  ( cd "$DART_REPO" && hf_env .venv/bin/python - "$1" "$2" <<'PY'
import hashlib, pathlib, sys
from huggingface_hub import HfApi
loc, pre = pathlib.Path(sys.argv[1]), sys.argv[2]
ok, bad = 0, []
for s in HfApi().model_info("qoranreh/dart-xarm7-oneshot", files_metadata=True).siblings:
    if not s.rfilename.startswith(pre + "/") or s.lfs is None:
        continue
    want = s.lfs["sha256"] if isinstance(s.lfs, dict) else s.lfs.sha256
    h, f = hashlib.sha256(), loc / s.rfilename[len(pre) + 1:]
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() == want: ok += 1
    else: bad.append(f.name)
print(("OK " if ok and not bad else "BAD ") + f"sha256 일치 {ok}/{ok + len(bad)}" + (f" 불일치 {bad[:3]}" if bad else ""))
PY
  ) 2>&1 | tail -1
}
check() {  # check <태그> <기대 행 수> → "OK …" 또는 "BAD …" 한 줄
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
run1() {  # run1 <태그> <config> <dir> <robot> <suite> <tasks> <trials> <메모>
  local tag=$1 cfg=$2 dir=$3 robot=$4 suite=$5 tasks=$6 trials=$7 note=$8 R=$H/results/$1 t0 rc
  [ -e "$R/summary.txt" ] && { log "EVAL $tag 이미 있음 — 건너뜀"; return 0; }
  while ps -eo args | grep -qE "[d]omain_arithmetic|[c]ompare_merge"; do sleep 30; done
  log "EVAL $tag start (config=$cfg robot=$robot suite=$suite tasks=[$tasks] × $trials, nclient=5, --save-all-videos${note:+ · $note})"
  mkdir -p "$R"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_ckpt config=%s dir=%s\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$cfg" "$dir"
    printf 'robot=%s suite=%s tasks=%s trials=%s nclient=5 seed=7 videos=all (--save-all-videos) MESA_SHADER_CACHE_DIR=local\n' "$robot" "$suite" "$tasks" "$trials"
    [ -n "$note" ] && printf 'note=%s\n' "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_EXTRA_ARGS=--save-all-videos EVAL_CKPT_INFO="$cfg:$dir" TAG=$tag CONFIG=$cfg DIR=$dir ROBOT=$robot SUITE=$suite TASKS="$tasks" TRIALS=$trials NCLIENT=5 \
    bash $H/run_eval_model.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개"
}
ev() {  # ev <태그> <config> <dir> <robot> <suite> <tasks> <trials> [메모] — 기대 행 수 = task 수 × TRIALS. 무효면 <태그>_r2 로 1번만 (원본 보존). 끝나면 영상 HF.
  local tag=$1 n=$(( $(wc -w <<< "$6") * $7 )) c
  run1 "$1" "$2" "$3" "$4" "$5" "$6" "$7" "${8:-}"
  c=$(check "$tag" $n)
  if [[ $c != OK* ]]; then
    up_tag "$tag"
    log "무효 $tag: $c → 태그 전체를 ${tag}_r2 로 1번만 다시 (원본 보존)"
    run1 "${tag}_r2" "$2" "$3" "$4" "$5" "$6" "$7" "${8:+$8 · }r2 (원본 $tag 무효: $c)"
    c=$(check "${tag}_r2" $n); up_tag "${tag}_r2"
    [[ $c == OK* ]] || stop "${tag}_r2 도 무효: $c"
  else
    up_tag "$tag"
  fi
}
succ() { check "$(pick "$1")" "$2" | sed -n 's/.*success=\([0-9]*\).*/\1/p'; }
merge() {  # merge <α> — 공식 CPU 경로. 평가가 돌고 있으면 기다림 (합성·평가 동시 금지)
  local a=$1 lg=$L/dart_a$1.log
  if grep -q "END rc=0" "$lg" 2>/dev/null && [ -d "$CK/dart_a$a/params" ]; then log "MERGE α=$a 이미 완료 — 건너뜀 ($(tail -1 "$lg" | cut -c1-120))"; return 0; fi
  while ps -eo args | grep -qE "[e]val_xarm7.py|[s]erve_ckpt.py|[s]erve_ecg.py"; do sleep 30; done
  log "MERGE α=$a start (ckpts 여유 $(free_g "$CK")G)"
  bash $H/run_dart_merge.sh "$a"
  log "MERGE α=$a $(tail -1 "$lg")"
  grep -q "END rc=0" "$lg" || stop "합성 α=$a 실패 ($lg)"
}
cmp_parse() {  # cmp_parse <compare_merge 출력> — run_b13.sh 와 같은 방식으로 모듈별 줄을 합산 → "전체 비 … cos …" 한 줄 + "R=<비> C=<cos>"
  /usr/bin/python3 - "$1" <<'PY'
import math, re, sys
a2 = b2 = ab = 0.0; rows = []
for l in open(sys.argv[1]):
    m = re.match(r"\s+(vision|vlm|expert)\s+([\d.]+) \| ([\d.]+) \| ([-\d.]+) \| ([\d.eE+-]+) \|", l)
    if m:
        name, r, c, na = m.group(1), float(m.group(3)), float(m.group(4)), float(m.group(5))
        nb = r * na; a2 += na * na; b2 += nb * nb; ab += c * na * nb; rows.append(f"{name} 비 {r:.3f} cos {c:.3f}")
if len(rows) != 3:
    print(f"모듈 줄 {len(rows)}개 — 파싱 실패"); print("R=nan C=nan"); sys.exit()
ratio, cos = math.sqrt(b2 / a2), ab / math.sqrt(a2 * b2)
print(f"전체 비 {ratio:.4f} cos {cos:.4f} | " + " / ".join(rows))
print(f"R={ratio:.4f} C={cos:.4f}")
PY
}
remain_min() { echo $(( ( $(date -d "$(head -1 "$DART_ROOT/eval/b13x_job_end.txt")" +%s) - $(date +%s) ) / 60 )); }
steps_rate() {  # steps_rate <태그...> → "<스텝당 초> <평균 스텝/최대 스텝>" (wall 합 / 스텝 합; 대기 10스텝 제외)
  /usr/bin/python3 - "$H/results" "$@" <<'PY'
import glob, json, re, sys
R, tags = sys.argv[1], sys.argv[2:]
MAX = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
wall = steps = frac = n = 0
for t in tags:
    m = open(f"{R}/{t}/meta.txt").read()
    wall += int(re.search(r"wall=(\d+)s", m).group(1))
    suite = re.search(r"suite=(\S+)", m).group(1)
    for f in glob.glob(f"{R}/{t}/client*.jsonl"):
        for l in open(f):
            x = json.loads(l); steps += x["steps"] + 1; frac += (x["steps"] + 1) / MAX[suite]; n += 1
print(f"{wall / max(steps, 1):.4f} {frac / max(n, 1):.4f}")
PY
}

log "=== [b13x] 시작 (job $PBS_JOBID, $(hostname), $GPU, α*=$AS, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT=$DART_ROOT, 남은 walltime $(remain_min)분) ==="
RS=$L/restore/status.txt
for s in repo uv_sync libero_venv osmesa; do grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 없음/실패"; done
case "$AS" in 0.2|0.4|0.6|0.8|1.0) ;; *) stop "α* 읽기 실패 ('$AS')" ;; esac

# ---- 사전 등록: 스크립트·규칙·로그 머리말을 새 suite 데이터가 생기기 전에 ----
gitc "[13] 확장 B·C (b13x): 러너·준비 확인·집계·로그 머리말 — 사전 등록 (새 suite 데이터 전, 잡 $PBS_JOBID, $(hostname))" \
  $H/run_b13x.sh $H/b13x_prep.py $H/b13x_summary.py $H/EXP_B13X_LOG.md

# ---- 준비 1. 체크포인트: 받기 (네트워크) 는 뒤에서, 그동안 준비 확인 (CPU) ----
(
  if [ ! -d "$T0/params" ]; then
    rm -rf "$T0" "$T0.lock"   # maybe_download 는 폴더만 있으면 받지 않는다 → params 없이 남은 폴더를 지우고 받음
    echo "$(date '+%F %T') θ0 받기 시작" >> $L/b13x_ckpt.log
    ( cd "$DART_REPO" && uv run python -c "from openpi.shared import download as d; print(d.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))" ) >> $L/b13x_ckpt.log 2>&1
  fi
  NEED="dart_a0.5"; [ -d "$TH/params" ] || NEED="oneshot_src oneshot_tgt dart_a0.5"
  for nm in $NEED; do
    D=$CK/$nm; case $nm in oneshot_*) D=$CK/$nm/pi05_libero_oneshotft/original/999 ;; esac
    [ -d "$D/params" ] && continue
    rm -rf "$CK/_hf_stage"
    ( cd "$DART_REPO" && hf_env .venv/bin/python $H/fetch_ckpts_hf.py "$CK" $nm ) >> $L/b13x_ckpt.log 2>&1
  done
  echo "$(date '+%F %T') CKPT_FETCH_DONE" >> $L/b13x_ckpt.log
) &
FETCH=$!

# ---- 준비 3. 준비 확인 (정책 없음, CPU) ----
PJ=$H/results/b13x_prep.json; PL=$L/b13x_prep.log
if ! grep -q "^PREP " "$PL" 2>/dev/null; then
  log "준비 확인 시작 (b13x_prep.py: libero_goal·libero_object·libero_10 × task 0–9 × 초기 상태 0·25)"
  ( source $H/client_env.sh; export LP_NUM_THREADS=2 OMP_NUM_THREADS=2; exec $LIBERO_PY $H/b13x_prep.py ) > "$PL" 2>&1 || stop "준비 확인 실행 실패 ($PL): $(tail -1 "$PL")"
fi
grep -E "^libero_(goal|object|10) t[0-9]" "$PL" | while read -r l; do log "준비 확인 $l"; done
log "준비 확인: $(grep '^PREP ' "$PL")"
gitc "[13] 확장 (b13x): 준비 확인 (정책 없음) 결과·시작 장면 (잡 $PBS_JOBID, $(hostname))" $PJ $H/renders/b13x_prep
GOAL_OK=$(grep -q "^PREP .*libero_goal=OK" "$PL" && echo 1 || echo 0)
OBJ_OK=$(grep -q "^PREP .*libero_object=OK" "$PL" && echo 1 || echo 0)
L10_OK=$(grep -q "^PREP .*libero_10=OK" "$PL" && echo 1 || echo 0)

# ---- 준비 1 (이어서). 체크포인트 확인·합성·비례 확인 ----
wait $FETCH
grep -q CKPT_FETCH_DONE $L/b13x_ckpt.log || stop "체크포인트 받기 실패 ($L/b13x_ckpt.log)"
[ -d "$T0/params" ] || stop "θ0 없음 ($T0)"
log "θ0: $T0 ($(du -sh "$T0/params" | cut -f1); $(ls -ld --time-style=+%F\ %T "$T0/params" | awk '{print $6, $7}'))"
log "dart_a0.4: $TH04 ($(du -sh "$TH04/params" | cut -f1); 합성 $(grep 'END rc=0' $L/dart_a0.4.log | tail -1 | cut -c1-19), merge_config timestamp $(sed -n 's/.*"timestamp": "\(.*\)".*/\1/p' "$TH04/merge_config.json") UTC — [15] 준비 때 이 잡에서 합성)"
for nm in dart_a0.5 $( [ -d "$TH/params" ] || echo "oneshot_src oneshot_tgt" ); do
  D=$CK/$nm; case $nm in oneshot_*) D=$CK/$nm/pi05_libero_oneshotft/original/999 ;; esac
  c=$(hf_sha "$D" $nm); log "HF $nm $c"; [[ $c == OK* ]] || stop "$nm 내용 손상 — 지우고 다시 받을 것"
done
NEWAS=0
if [ ! -d "$TH/params" ]; then NEWAS=1; merge "$AS"; fi
log "dart_a$AS: $TH ($(du -sh "$TH/params" | cut -f1); 합성 $(grep 'END rc=0' $L/dart_a$AS.log | tail -1 | cut -c1-19)$( [ "$NEWAS" = 1 ] && echo ', 이번에 합성'))"
for b in 0.4 $AS; do
  F=$L/b13x_compare_0.5_vs_$b.txt
  [ -s "$F" ] || ( cd "$DART_REPO" && JAX_PLATFORMS=cpu .venv/bin/python $H/compare_merge.py $CK/dart_a0.5 $CK/dart_a$b $T0 ) > "$F" 2>&1
done
C04=$(cmp_parse $L/b13x_compare_0.5_vs_0.4.txt); CAS=$(cmp_parse $L/b13x_compare_0.5_vs_$AS.txt)
log "비례 확인 (A=HF dart_a0.5, B=dart_a0.4; [13] 0.807, 0.977): $(echo "$C04" | head -1)"
log "비례 기록 (A=HF dart_a0.5, B=dart_a$AS; 값만): $(echo "$CAS" | head -1)"
read -r RR CC <<< "$(echo "$C04" | tail -1 | sed 's/R=//; s/C=//')"
PROP_OK=$(/usr/bin/python3 -c "print(int(abs($RR - 0.807) <= 0.01 and abs($CC - 0.977) <= 0.01))" 2>/dev/null || echo 0)
rm -rf "$CK/dart_a0.5" "$CK/oneshot_src" "$CK/oneshot_tgt"
log "정리: dart_a0.5·oneshot_src·oneshot_tgt 삭제 (HF 에 있음). 남긴 것: θ0, dart_a$AS, dart_a0.4 (ckpts 여유 $(free_g "$CK")G, /var/tmp 여유 $(free_g /var/tmp)G)"

# ---- STOP1 ----
ev b13x_s1_dart_sp pi05_libero "$TH" XArm7 libero_spatial "1 3" 10 "STOP1: [13] 표 1 의 같은 모델 (t1 49/50, t3 49/50)"
S1=$(succ b13x_s1_dart_sp 20)
log "STOP1: (a) $(pick b13x_s1_dart_sp) 성공 ${S1:-?}/20 (기준 ≥ 17), $(check "$(pick b13x_s1_dart_sp)" 20) · (b) 비례 확인 $( [ "$PROP_OK" = 1 ] && echo 통과 || echo 미달) · (c) 준비 확인 libero_goal $( [ "$GOAL_OK" = 1 ] && echo '10 task 통과' || echo 미달) · libero_object $( [ "$OBJ_OK" = 1 ] && echo 통과 || echo '미달 → 2단계에서 건너뜀') · libero_10 $( [ "$L10_OK" = 1 ] && echo 통과 || echo '미달 → 2단계에서 건너뜀')"
gitc "[13] 확장 (b13x): STOP1 (잡 $PBS_JOBID, $(hostname))" $H/results/b13x_s1_dart_sp*
[ -n "$S1" ] && [ "$S1" -ge 17 ] || stop "STOP1 (a) 미달"
[ "$PROP_OK" = 1 ] || stop "STOP1 (b) 비례 확인 미달"
[ "$GOAL_OK" = 1 ] || stop "STOP1 (c) libero_goal 준비 확인 미달"
log "STOP1 자동 통과 → 1단계"

# ---- 1단계: Goal 표 3 ----
[ "$(remain_min)" -ge 270 ] || stop "남은 walltime $(remain_min)분 < 1단계 예상 210분 × 1.3"
ev b13x_goal_panda     pi05_libero "$T0"   Panda libero_goal "1 3 5 7" 50 "양성 대조"
ev b13x_goal_theta0    pi05_libero "$T0"   XArm7 libero_goal "1 3 5 7" 50 "zero-shot"
ev b13x_goal_dart_main pi05_libero "$TH"   XArm7 libero_goal "1 3 5 7" 50 "alpha_star=$AS (b13_alpha_choice.txt)"
ev b13x_goal_dart_a0.4 pi05_libero "$TH04" XArm7 libero_goal "1 3 5 7" 50 "참고 행 (논문 값, [12]~[16] 의 θ*)"
/usr/bin/python3 $H/b13x_summary.py > $L/b13x_summary.log 2>&1 || stop "b13x_summary.py 실패 (assert): $(tail -1 $L/b13x_summary.log)"
log "$(grep '^TABLE3' $L/b13x_summary.log)"
gitc "[13] 확장 B (b13x): 1단계 Goal 표 3 (잡 $PBS_JOBID, $(hostname))" $H/results/b13x_goal_* $H/results/b13x_table3.md $H/results/b13x_table4.md $H/results/b13x_taskmap.md $H/results/b13x_summary.json
P1=$(succ b13x_goal_panda 200)
for t in b13x_goal_panda b13x_goal_theta0 b13x_goal_dart_main b13x_goal_dart_a0.4; do [[ $(check "$(pick $t)" 200) == OK* ]] || stop "2단계 조건 미달: $t 무효"; done
[ -n "$P1" ] && [ "$P1" -ge 180 ] || stop "2단계 조건 미달: b13x_goal_panda ${P1:-?}/200 < 180 (Goal 평가 점검이 먼저)"
log "2단계 자동 진행 (네 태그 200행·errors 0, Panda $P1/200 ≥ 180)"

# ---- 2단계: 넓히기 (task 당 20회) ----
PREV="b13x_goal_panda b13x_goal_theta0 b13x_goal_dart_main b13x_goal_dart_a0.4"
declare -A MAXS=([libero_goal]=300 [libero_spatial]=220 [libero_object]=280 [libero_10]=520)
for blk in "goalr libero_goal 0 2 4 6 8 9" "spr libero_spatial 8 9" "obj libero_object 0 1 2 3 4 5 6 7 8 9" "l10 libero_10 0 1 2 3 4 5 6 7 8 9"; do
  set -- $blk; B=$1; SU=$2; shift 2; TK="$*"; NT=$#; NE=$(( NT * 20 ))
  if [ "$B" = obj ] && [ "$OBJ_OK" != 1 ]; then log "블록 $B 건너뜀: 준비 확인 미달 ($(grep -o 'libero_object=FAIL[^ ]*' "$PL"))"; continue; fi
  if [ "$B" = l10 ] && [ "$L10_OK" != 1 ]; then log "블록 $B 건너뜀: 준비 확인 미달 ($(grep -o 'libero_10=FAIL[^ ]*' "$PL"))"; continue; fi
  read -r SPS FR <<< "$(steps_rate $PREV)"
  EST=$(/usr/bin/python3 -c "print(round((3 * $NE * ${MAXS[$SU]} * $FR * $SPS + 3 * 120) / 60))")
  REM=$(remain_min)
  if [ "$REM" -lt "$(/usr/bin/python3 -c "print(int(1.3 * $EST) + 1)")" ]; then log "블록 $B 시작 안 함: 남은 walltime ${REM}분 < 예상 ${EST}분 × 1.3 → STOP2"; break; fi
  log "블록 $B ($SU t[$TK] × 20) 시작: 예상 ${EST}분 (앞 블록 스텝당 ${SPS}s, 평균 스텝/최대 ${FR}), 남은 walltime ${REM}분"
  ev b13x_${B}_panda pi05_libero "$T0" Panda "$SU" "$TK" 20 "블록 $B 양성 대조"
  PP=$(succ b13x_${B}_panda $NE); PR=$(/usr/bin/python3 -c "print(round(100 * ${PP:-0} / $NE, 1))")
  if [ "$(/usr/bin/python3 -c "print(int($PR < 70))")" = 1 ]; then
    log "블록 $B: Panda ${PP}/$NE = ${PR}% < 70% → xArm7 태그를 돌리지 않음 (평가가 깨진 것)"
  else
    [ "$(/usr/bin/python3 -c "print(int($PR < 90))")" = 1 ] && log "블록 $B: Panda ${PR}% (70~90%) → 대조군 미달, 해석 보류 (그래도 돌림)"
    ev b13x_${B}_theta0 pi05_libero "$T0" XArm7 "$SU" "$TK" 20 "블록 $B zero-shot"
    ev b13x_${B}_dart   pi05_libero "$TH" XArm7 "$SU" "$TK" 20 "블록 $B alpha_star=$AS"
    PREV="b13x_${B}_panda b13x_${B}_theta0 b13x_${B}_dart"
  fi
  /usr/bin/python3 $H/b13x_summary.py > $L/b13x_summary.log 2>&1 || stop "b13x_summary.py 실패 (assert): $(tail -1 $L/b13x_summary.log)"
  log "$(grep "^BLOCK $B " $L/b13x_summary.log)"
  gitc "[13] 확장 C (b13x): 2단계 블록 $B ($SU) (잡 $PBS_JOBID, $(hostname))" $H/results/b13x_${B}_* $H/results/b13x_table3.md $H/results/b13x_table4.md $H/results/b13x_taskmap.md $H/results/b13x_summary.json
done
/usr/bin/python3 $H/b13x_summary.py > $L/b13x_summary.log 2>&1 || stop "b13x_summary.py 실패: $(tail -1 $L/b13x_summary.log)"
grep -E "^(TABLE3|BLOCK)" $L/b13x_summary.log | while read -r l; do log "집계 $l"; done
gitc "[13] 확장 (b13x): 최종 집계 (잡 $PBS_JOBID, $(hostname))" $H/results/b13x_table3.md $H/results/b13x_table4.md $H/results/b13x_taskmap.md $H/results/b13x_summary.json
hf_report
log "=== [b13x] STOP2 — 여기서 멈춤 ==="
