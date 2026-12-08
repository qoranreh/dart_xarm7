#!/usr/bin/env bash
# [13] 후속 (b13g) — xArm7 이 물체를 내려놓은 뒤 안 놓고 멈출 때 정책이 내는 그리퍼 명령. 모델·조건은 b13x 그대로, 평가에 스텝별 기록만 추가. 학습 없음.
#   bash run_b13g.sh prep    # 환경 복원 (uv sync) + θ0 + HF oneshot_src·tgt·dart_a0.5 → dart_a<α*> 합성 (공식 CPU) → 비례 확인 (b13x 값과 대조)
#   bash run_b13g.sh stop1   # b13g_s1_dart_t2: DART θ* · XArm7 · libero_10 t2 × 초기 상태 0-1, 기록·영상 켬 → b13g_stop1.py 로 (a)(b)(c) 판정
#   bash run_b13g.sh main    # b13g_dart / b13g_theta0 / b13g_panda: libero_10 t3 t4 t6 × 5 → b13g_summary.py → HF (영상·기록·그림)
# run_b13x.sh 의 틀 (exp6_env v0, MESA 캐시 잡 로컬, summary.txt 있으면 건너뜀, hf_sha·cmp_parse 그대로). 진행: $DART_ROOT/eval/status_b13g.txt
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
T0=$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero
AS=$(sed -n 's/^alpha_star=//p' $H/results/b13_alpha_choice.txt)
TH=$CK/dart_a$AS
ST=$DART_ROOT/eval/status_b13g.txt; RL=$DART_ROOT/eval/run_b13g.log
mkdir -p "$(dirname "$ST")" "$L" "$CK"
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 "$@"; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
stop() { log "멈춤: $*"; log "=== [b13g] STOPPED ($STAGE) ==="; exit 3; }
step() { local name=$1; shift; local t0=$(date +%s); "$@" > "$L/b13g_$name.log" 2>&1; local rc=$?; log "$name rc=$rc $(( $(date +%s) - t0 ))s"; return $rc; }
hf_sha() {  # run_b13x.sh 와 같음: LFS 파일 내용 sha256 을 HF 메타데이터와 대조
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
cmp_parse() {  # run_b13x.sh 와 같음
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
check() {  # check <태그> <기대 행 수>
  /usr/bin/python3 - "$H/results/$1" "$2" <<'PY'
import collections, glob, json, sys
d, n = sys.argv[1], int(sys.argv[2])
r = [json.loads(l) for f in sorted(glob.glob(f"{d}/client*.jsonl")) for l in open(f) if l.strip()]
keys = collections.Counter((x["task_id"], x["episode"]) for x in r)
err = [x["error"] for x in r if x.get("error")]
dup = sum(c - 1 for c in keys.values() if c > 1)
msg = f"rows={len(r)}/{n} errors={len(err)} dup={dup} success={sum(x['success'] for x in r)}"
if err: msg += f" first_err={sorted(set(err))[0][:160]!r}"
print(("OK " if len(r) == n and not err and dup == 0 else "BAD ") + msg)
PY
}
ev() {  # ev <태그> <dir> <robot> <tasks> <trials> <메모> — 기록 (--step-log-dir) + 영상 전부. summary.txt 가 있으면 건너뜀 (덮어쓰기 없음)
  local tag=$1 dir=$2 robot=$3 tasks=$4 trials=$5 note=$6 R=$H/results/$1 t0 rc
  [ -e "$R/summary.txt" ] && { log "EVAL $tag 이미 있음 — 건너뜀"; return 0; }
  while ps -eo args | grep -qE "[d]omain_arithmetic|[c]ompare_merge"; do sleep 30; done
  log "EVAL $tag start (config=pi05_libero dir=$dir robot=$robot suite=libero_10 tasks=[$tasks] × $trials, nclient=5, --save-all-videos --step-log-dir · $note)"
  mkdir -p "$R/steplogs"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_ckpt config=pi05_libero dir=%s\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$dir"
    printf 'robot=%s suite=libero_10 tasks=%s trials=%s nclient=5 seed=7 videos=all steplogs=results/%s/steplogs MESA_SHADER_CACHE_DIR=local\nnote=%s\n' "$robot" "$tasks" "$trials" "$tag" "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_EXTRA_ARGS="--save-all-videos --step-log-dir $R/steplogs" EVAL_CKPT_INFO="pi05_libero:$dir" TAG=$tag CONFIG=pi05_libero DIR=$dir ROBOT=$robot SUITE=libero_10 TASKS="$tasks" TRIALS=$trials NCLIENT=5 \
    bash $H/run_eval_model.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개 · 기록 $(ls $R/steplogs/*.jsonl 2>/dev/null | wc -l)개 | $(check "$tag" $(( $(wc -w <<< "$tasks") * trials )))"
}
up() {  # up <로컬 폴더> <HF 경로> <메모> — 파일 수·크기 대조, 실패하면 2번 더
  local i lg=$L/b13g_hf_$(tr '/' '_' <<< "$2").log
  for i in 1 2 3; do
    ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$1" "$2" "$3" ) > "$lg" 2>&1
    grep -q "^$2: .*크기 일치 True" "$lg" && { log "HF $(grep "^$2:" "$lg" | tail -1)"; return 0; }
    [ "$i" -lt 3 ] && sleep 60
  done
  log "HF $2 실패 (3번, 아무것도 지우지 않음): $(tail -1 "$lg" | cut -c1-200)"; return 1
}

STAGE=${1:?prep|stop1|main}
log "=== [b13g] $STAGE 시작 (job $PBS_JOBID, $(hostname), $GPU, α*=$AS, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT=$DART_ROOT -> $(readlink -f "$DART_ROOT")) ==="
case $STAGE in
prep)
  [ "$AS" = 0.2 ] || stop "α* 읽기 실패 ('$AS')"
  step submodules bash -c "cd $DART_REPO && git submodule update --init --recursive && git submodule status" || stop "서브모듈 실패"
  step uv_sync bash -c "cd $DART_REPO && uv sync --python 3.11 && uv pip install --reinstall --no-deps opencv-python-headless==4.11.0.86 && .venv/bin/python -c 'import cv2, cv2.typing; print(cv2.__version__)'" || stop "uv sync 실패"
  ( [ -d "$T0/params" ] || { rm -rf "$T0" "$T0.lock"; step theta0 bash -c "cd $DART_REPO && uv run python -c \"from openpi.shared import download as d; print(d.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))\""; } ) &
  P1=$!
  for nm in oneshot_src oneshot_tgt dart_a0.5; do
    D=$CK/$nm; case $nm in oneshot_*) D=$CK/$nm/pi05_libero_oneshotft/original/999 ;; esac
    [ -d "$D/params" ] && continue
    rm -rf "$CK/_hf_stage"
    step fetch_$nm bash -c "cd $DART_REPO && HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 .venv/bin/python $H/fetch_ckpts_hf.py $CK $nm" || stop "$nm 받기 실패"
  done
  wait $P1
  [ -d "$T0/params" ] || stop "θ0 없음 ($T0)"
  log "θ0: $T0 ($(du -sh "$T0/params" | cut -f1))"
  for nm in oneshot_src oneshot_tgt dart_a0.5; do
    D=$CK/$nm; case $nm in oneshot_*) D=$CK/$nm/pi05_libero_oneshotft/original/999 ;; esac
    c=$(hf_sha "$D" $nm); log "HF $nm $c"; [[ $c == OK* ]] || stop "$nm 내용 손상"
  done
  if grep -q "END rc=0" "$L/dart_a$AS.log" 2>/dev/null && [ -d "$TH/params" ]; then log "MERGE α=$AS 이미 완료 — 건너뜀"; else
    log "MERGE α=$AS start (공식 CPU 경로 run_dart_merge.sh)"; bash $H/run_dart_merge.sh "$AS"; log "MERGE α=$AS $(tail -1 "$L/dart_a$AS.log")"
    grep -q "END rc=0" "$L/dart_a$AS.log" || stop "합성 실패 ($L/dart_a$AS.log)"
  fi
  F=$L/b13g_compare_0.5_vs_$AS.txt
  [ -s "$F" ] || ( cd "$DART_REPO" && JAX_PLATFORMS=cpu .venv/bin/python $H/compare_merge.py $CK/dart_a0.5 $TH $T0 ) > "$F" 2>&1
  C=$(cmp_parse "$F"); log "비례 확인 (A=HF dart_a0.5, B=dart_a$AS; b13x 기록 0.4117, 0.9333): $(echo "$C" | head -1)"
  read -r RR CC <<< "$(echo "$C" | tail -1 | sed 's/R=//; s/C=//')"
  OK=$(/usr/bin/python3 -c "print(int(abs($RR - 0.4117) <= 0.0005 and abs($CC - 0.9333) <= 0.0005))" 2>/dev/null || echo 0)
  echo "PROP_OK=$OK R=$RR C=$CC" > $DART_ROOT/eval/b13g_prop.txt
  [ "$OK" = 1 ] || stop "비례 확인이 b13x 값과 다름 (R=$RR C=$CC)"
  rm -rf "$CK/dart_a0.5" "$CK/oneshot_src" "$CK/oneshot_tgt" "$CK/_hf_stage"
  log "비례 확인 통과 (소수 넷째 자리 반올림까지 같음). 정리: dart_a0.5·oneshot_src·oneshot_tgt 삭제 (HF 에 있음). 남긴 것: θ0, dart_a$AS ($(du -sh "$TH" | cut -f1)), 사용 $(du -sh "$(readlink -f "$DART_ROOT")" | cut -f1)"
  ;;
stop1)
  [ -d "$TH/params" ] && [ -d "$T0/params" ] || stop "체크포인트 없음 — prep 먼저"
  ev b13g_s1_dart_t2 "$TH" XArm7 "2" 2 "STOP1 양성 대조 (b13x_l10_dart t2 20/20)"
  ( source $H/client_env.sh; $LIBERO_PY $H/b13g_stop1.py b13g_s1_dart_t2 ) 2>&1 | tee $L/b13g_stop1.log | while read -r l; do log "STOP1 $l"; done
  log "STOP1 (d) $(cat $DART_ROOT/eval/b13g_prop.txt 2>/dev/null || echo '비례 기록 없음')"
  ;;
main)
  grep -q "^STOP1_PASS=1" $L/b13g_stop1.log && grep -q "^PROP_OK=1" $DART_ROOT/eval/b13g_prop.txt || stop "STOP1 통과 기록 없음"
  ev b13g_dart   "$TH" XArm7 "3 4 6" 5 "DART alpha_star=$AS"
  ev b13g_theta0 "$T0" XArm7 "3 4 6" 5 "zero-shot"
  ev b13g_panda  "$T0" Panda "3 4 6" 5 "정상적으로 놓을 때의 기준"
  for t in b13g_dart b13g_theta0 b13g_panda; do c=$(check $t 15); [[ $c == OK* ]] || log "주의: $t $c"; done
  ( source $H/client_env.sh; MPLBACKEND=Agg $LIBERO_PY $H/b13g_summary.py ) > $L/b13g_summary.log 2>&1 || stop "b13g_summary.py 실패: $(tail -1 $L/b13g_summary.log)"
  grep -E "^(TABLE|STALL)" $L/b13g_summary.log | while read -r l; do log "집계 $l"; done
  HFOK=1
  for t in b13g_s1_dart_t2 b13g_dart b13g_theta0 b13g_panda; do
    up "$DART_ROOT/eval/$t/videos" "b13g/videos/$t" "(b13g $t 영상 전부)" || HFOK=0
    up "$H/results/$t/steplogs" "b13g/steplogs/$t" "(b13g $t 스텝별 기록)" || HFOK=0
  done
  up "$H/results/b13g_plots" "b13g/plots" "(b13g 에피소드별 그림)" || HFOK=0
  log "HF 업로드 $( [ $HFOK = 1 ] && echo '전부 성공' || echo '실패 있음 — 위 줄 참고')"
  ;;
*) echo "prep|stop1|main"; exit 2 ;;
esac
log "=== [b13g] $STAGE 끝 ==="
