#!/usr/bin/env bash
# [12] 진단 (b12w): 분류기 입력 길이 10걸음 대 50걸음 (실행된 행동) — 분석만. 로봇·서버·합성 없음, θ* 도 쓰지 않는다.
# B12W_STOP1=waive 로 띄우면 STOP1 미달이어도 본 분석으로 간다 (사용자 승인이 있을 때만).
# 순서: 환경 확인 (저장소 + uv 환경) → STOP1 (ecg_win.py stop1: 재현·창 확인·지점 수·라벨 섞기) → 코드 git commit
#       → ecg_win.py main (변형 4개 × 5-폴드·task 하나 빼기·최종, 보고 task 로 옮겨 보기, 기록용 표) → git commit → STOP2 에서 멈춤.
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b12w.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b12w.txt. 학습한 가중치는 $DART_ROOT/b12w (있으면 다시 학습하지 않음 → 중간에 죽으면 다시 띄우면 이어서).
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
H=~/hayeon/dart_xarm7; L=$DART_ROOT/logs; OUT=$DART_ROOT/b12w
ST=$DART_ROOT/eval/status_b12w.txt; mkdir -p "$(dirname "$ST")" "$L" "$OUT"
exec 9> "$DART_ROOT/eval/run_b12w.lock"; flock -n 9 || { echo "run_b12w.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; log "=== [b12w] STOPPED ==="; exit 0; }
py() { ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 .venv/bin/python "$@" ); }

log "=== [b12w] 시작 (job $PBS_JOBID, $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader), DART_ROOT=$DART_ROOT) ==="
RS=$L/restore/status.txt
until grep -qE "ENV_DONE|중단" "$RS" 2>/dev/null; do sleep 20; done
for s in repo uv_sync; do grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 실패"; done
log "환경: $(grep ENV_DONE "$RS" | tail -1 | sed 's/^[0-9-]* [0-9:]* //')"
log "예상 소요 (1단계 실측: 10토큰 40s, 40토큰 109s, 50토큰 145s / 학습 1회): STOP1 재현 5×40s + 라벨 섞기 E50 5×145s ≈ 16분, 본 분석 P10·E10 각 8×40s + E25 8×~75s + E50 8×145s ≈ 46분, 컴파일·점수·부트스트랩 ≈ 10분 → 합계 약 1시간 15분 (< 3시간)"

# ---- STOP1 ----
SL=$L/b12w_stop1.log
if ! grep -q "^S_" "$SL" 2>/dev/null; then
  log "STOP1 시작 (ecg_win.py stop1)"
  py $H/ecg_win.py stop1 --out "$OUT" > "$SL" 2>&1 || stop "STOP1 실행 실패 ($SL): $(tail -1 "$SL")"
fi
grep "^STOP1 " "$SL" | while read -r l; do log "$l"; done
if grep -q "^S_OK" "$SL"; then log "STOP1 자동 통과 → 본 분석"
elif [ "${B12W_STOP1:-require}" = waive ]; then log "STOP1 1·4번 미달이지만 진행 (B12W_STOP1=waive — 사용자 승인 11-30: 재현은 '다시 학습하면 ±0.015 흔들림' 으로 기록, 라벨 섞기는 2번 더 돌려 기록)"
else gitc "[12] 진단 (b12w): STOP1 미달 기록 (잡 $PBS_JOBID, $(hostname))" $H/ecg_win.py $H/run_b12w.sh $H/EXP_B12W_LOG.md $H/results/b12w_stop1.json; stop "STOP1 미달"; fi
gitc "[12] 진단 (b12w): ecg_win.py·러너·STOP1 — 본 분석 전 (잡 $PBS_JOBID, $(hostname))" $H/ecg_win.py $H/run_b12w.sh $H/EXP_B12W_LOG.md $H/results/b12w_stop1.json

# ---- 본 분석 ----
ML=$L/b12w_main.log
log "본 분석 시작 (ecg_win.py main)"
py $H/ecg_win.py main --out "$OUT" > "$ML" 2>&1 || stop "본 분석 실패 ($ML): $(tail -1 "$ML")"
log "학습 $(grep -c '^\[clf\] .*best step' "$ML")회 (이번 실행), $(grep '^VERDICT' "$ML")"
gitc "[12] 진단 (b12w): 입력 길이 ablation 결과·판정 (잡 $PBS_JOBID, $(hostname))" \
  $H/results/b12w_auc.json $H/results/b12w_auc.md $H/results/b12w_train_log.json $H/results/b12w_scores.npz
# ---- 기록용: 라벨 섞기 시드 0 (STOP1 것, 캐시) + 1, 2 ----
XL=$L/b12w_shuffle.log
py $H/ecg_win.py shuffle --out "$OUT" --seeds 0 1 2 > "$XL" 2>&1 || log "라벨 섞기 추가 실행 실패 ($XL): $(tail -1 "$XL")"
grep "^SHUFFLE " "$XL" | while read -r l; do log "$l"; done
gitc "[12] 진단 (b12w): 라벨 섞기 시드 0·1·2 (기록용) (잡 $PBS_JOBID, $(hostname))" $H/results/b12w_shuffle.json
log "=== [b12w] STOP2 — 여기서 멈춤 ==="
