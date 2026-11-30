#!/usr/bin/env bash
# [14] (b14) 분류기에 장면 정보 추가 — 분석만. 정책 서버·θ*·로봇 평가 없음.
# 순서: 환경 확인 → 역정규화 값 (norm_stats) 받아 sha256 대조 → STOP1-2 재실행 시험 (보정 task 마다 5 에피소드 = 20개)
#       → 전체 재실행 800 에피소드 (ecg_replay.py, 카메라 없이, 태그마다 5 프로세스) → STOP1 1·3·4 (ecg_scene.py stop1) → 코드 git commit
#       → ecg_scene.py main (변형 5개 × 5-폴드·task 하나 빼기·최종, 보고 task 로 옮기기, 기록용) → git commit → STOP2 에서 멈춤.
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b14.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b14.txt. 끝난 재실행 (results/b14_scene/<태그>.npz) 과 학습한 가중치 ($DART_ROOT/b14/clf) 는 건너뜀.
# B14_REPRO=noted: STOP1 1번 (P10 재현 ±0.005) 이 미달이어도 차이가 0.02 이하면 기록하고 진행 — b12w 에서 사용자가 승인한 처리 (노드가 바뀌면 재학습이 ±0.015 흔들림).
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
H=~/hayeon/dart_xarm7; L=$DART_ROOT/logs; OUT=$DART_ROOT/b14/clf; RP=$DART_ROOT/b14/replay
NS=$DART_ROOT/b14/assets/physical-intelligence/libero/norm_stats.json
CAL="b12_cal_dart_rep1 b12_cal_dart_rep2"; REP="b12g_rep_w0_rep1 b12g_rep_w0_rep2"
ST=$DART_ROOT/eval/status_b14.txt; mkdir -p "$(dirname "$ST")" "$L" "$OUT" "$RP" "$(dirname "$NS")" "$H/results/b14_scene"
exec 9> "$DART_ROOT/eval/run_b14.lock"; flock -n 9 || { echo "run_b14.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; log "=== [b14] STOPPED ==="; exit 0; }
py() { ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python "$@" ); }
replay() {  # replay <ecg_replay.py run 인자...> — 평가 클라이언트 환경 (이미지 Python venv, OSMesa 변수) 에서. 카메라는 만들지 않는다
  ( source $H/client_env.sh; export LP_NUM_THREADS=1 OMP_NUM_THREADS=1; exec $LIBERO_PY $H/ecg_replay.py run --norm-stats "$NS" "$@" )
}

log "=== [b14] 시작 (job $PBS_JOBID, $(hostname), XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT=$DART_ROOT) ==="
RS=$L/restore/status.txt
for s in repo uv_sync libero_venv osmesa; do grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 없음/실패"; done
log "환경 확인: repo·uv_sync·libero_venv·osmesa rc=0"
[ -s "$NS" ] || curl -s -m 60 -o "$NS" "https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json"
want=$(awk '/norm_stats.json/{print $1}' $H/results/b12g_theta_sha256.txt); got=$(sha256sum "$NS" | cut -c1-64)
[ -n "$want" ] && [ "$want" = "$got" ] || stop "norm_stats.json sha256 불일치 (θ* 의 것 $want / 받은 것 $got)"
log "역정규화 값: pi05_libero 의 norm_stats.json (GCS) sha256 = θ* dart_a0.4 assets 의 것과 같음 ($got)"

# ---- STOP1-2. 재실행 시험: 보정 task 마다 5 에피소드 = 20개 (수집 때 클라이언트 0 의 순서대로 앞 5개: 초기 상태 0, 5, 10, 15, 20) ----
PL=$L/b14_pilot.log
if ! grep -q "^DONE " "$PL" 2>/dev/null; then
  log "STOP1 2 재실행 시험 시작 (b12_cal_dart_rep1, task 마다 5 에피소드)"
  replay --tag b12_cal_dart_rep1 --shard 0 --nshard 5 --pilot 5 --out "$RP/pilot.npy" > "$PL" 2>&1 || stop "재실행 시험 실패 ($PL): $(tail -1 "$PL")"
fi
PN=$(grep -c "| 일치$" "$PL"); PT=$(grep -cE "\| (일치|불일치)$" "$PL")
log "STOP1 2 재실행 시험: 기록과 일치 $PN/$PT (성공 여부·스텝 수) — $(grep '^DONE ' "$PL" | tail -1) | 불일치: $(grep '| 불일치$' "$PL" | head -3 | tr '\n' ';')"
[ "$PT" = 20 ] && [ "$PN" -ge 19 ] || stop "STOP1 2 미달 ($PN/$PT < 19/20) — 재실행으로는 장면 정보를 얻을 수 없음"

# ---- 전체 재실행: 4 태그 × 200 에피소드, 태그마다 5 프로세스 ----
for tag in $CAL $REP; do
  SC=$H/results/b14_scene/$tag.npz
  [ -s "$SC" ] && { log "재실행 $tag 이미 있음 — 건너뜀"; continue; }
  t0=$(date +%s); PIDS=()
  for k in 0 1 2 3 4; do replay --tag "$tag" --shard $k --nshard 5 --out "$RP/${tag}_$k.npy" > "$L/b14_replay_${tag}_$k.log" 2>&1 & PIDS+=($!); done
  F=0; for p in "${PIDS[@]}"; do wait $p || F=1; done
  [ "$F" = 0 ] || stop "재실행 $tag 실패: $(tail -1 $L/b14_replay_${tag}_*.log | tail -1)"
  M=$(/usr/bin/python3 $H/ecg_replay.py merge --tag "$tag" --parts $RP/${tag}_[0-4].npy --out "$SC" 2>&1 | tail -1)
  log "재실행 $tag ($(( $(date +%s) - t0 ))s): $M"
done

# ---- STOP1 1·3·4 ----
for f in 0 1 2 3 4; do [ -e "$DART_ROOT/b12w/repro_fold$f.npz" ] && [ ! -e "$OUT/repro_fold$f.npz" ] && cp "$DART_ROOT/b12w/repro_fold$f.npz" "$OUT/"; done
SL=$L/b14_stop1.log
py $H/ecg_scene.py stop1 --out "$OUT" > "$SL" 2>&1 || stop "STOP1 실행 실패 ($SL): $(tail -1 "$SL")"
grep "^STOP1 " "$SL" | while read -r l; do log "$l"; done
RD=$(sed -n 's/^REPRO_DIFF //p' "$SL")
if grep -q "^S13_OK" "$SL"; then log "STOP1 자동 통과 → 본 분석"
elif grep -q "^S3_OK" "$SL" && [ "${B14_REPRO:-require}" = noted ] && /usr/bin/python3 -c "import sys; sys.exit(0 if float('$RD') <= 0.02 else 1)"; then
  log "STOP1 1번 미달 (차 $RD > 0.005) 이지만 진행 (B14_REPRO=noted — b12w 에서 사용자가 승인한 것과 같은 처리: 같은 설정 재학습이 노드에 따라 ±0.015 흔들림. 재현에 쓴 가중치는 b12w 의 것 그대로)"
else gitc "[14] (b14): STOP1 미달 기록 (잡 $PBS_JOBID, $(hostname))" $H/ecg_replay.py $H/ecg_scene.py $H/run_b14.sh $H/EXP_B14_LOG.md $H/results/b14_stop1.json $H/results/b14_scene; stop "STOP1 미달"; fi
gitc "[14] (b14): 재실행으로 장면 정보 복원 (800 에피소드), 분류기 코드·러너·STOP1 — 본 분석 전 (잡 $PBS_JOBID, $(hostname))" \
  $H/ecg_replay.py $H/ecg_scene.py $H/run_b14.sh $H/EXP_B14_LOG.md $H/results/b14_stop1.json $H/results/b14_scene

# ---- 본 분석 ----
ML=$L/b14_main.log
log "본 분석 시작 (ecg_scene.py main). 예상: 학습 약 55회 (P10 3 + R·G 각 8 + R+P10·G+P10 각 8 + 보고 task 안 5-폴드 20), 1회 30~45s (b12·b12w 실측: 10토큰 40s) → 약 40분 (< 4시간)"
py $H/ecg_scene.py main --out "$OUT" > "$ML" 2>&1 || stop "본 분석 실패 ($ML): $(tail -1 "$ML")"
log "학습 $(grep -c '^\[clf\] .*best step' "$ML")회 (이번 실행, 1회 $(grep '^\[clf\] .*best step' "$ML" | sed -n 's/.*| \([0-9]*\)s$/\1/p' | sort -n | sed -n '1p;$p' | tr '\n' '~' | sed 's/~$//')s)"
log "$(grep '^VERDICT' "$ML")"
log "$(grep '^WITHIN' "$ML")"
gitc "[14] (b14): 장면 정보 ablation 결과·판정 (잡 $PBS_JOBID, $(hostname))" \
  $H/results/b14_auc.json $H/results/b14_auc.md $H/results/b14_train_log.json $H/results/b14_scores.npz
log "=== [b14] STOP2 — 여기서 멈춤 ==="
