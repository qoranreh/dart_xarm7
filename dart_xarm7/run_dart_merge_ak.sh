#!/usr/bin/env bash
# [13-후속1 b13f1] run_dart_merge_a5.sh 복제 — src/tgt = ckpts/a<K>/oneshot_{src,tgt}, 출력 ckpts/a<K>/dart_a<α>, 로그 logs/dart_a<K>_a<α>.log. 그 밖은 그대로.
# DART 산술 θ* = θ0 + α·δ (공식 domain_arithmetic.dart, 저장소 안내 명령 그대로). 사용: run_dart_merge_ak.sh <K> <α>   (예: run_dart_merge_ak.sh 2 0.4)
# 공식 dart.py 는 jax 를 CPU 로 강제한다 → RAM 사용량(RSS)을 10초마다 기록 (잡 메모리 한도 192GB, 공식 경고 100GB+).
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
cd "$DART_REPO"
K=${1:?적응 task 번호 K}
A=${2:?alpha}
[ "$K" = 5 ] && { echo "K=5 는 a5 (실험 4-후속3) 경로와 겹침 — run_dart_merge_a5.sh 를 쓸 것"; exit 2; }
OUT=$DART_ROOT/ckpts/a$K/dart_a$A
LOG=$DART_ROOT/logs/dart_a${K}_a$A.log
MEM=$DART_ROOT/logs/dart_a${K}_a$A.rss
CK=$DART_ROOT/ckpts/a$K
echo "$(date '+%F %T') START alpha=$A out=$OUT free=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)G" > "$LOG"
t0=$(date +%s)
uv run -m domain_arithmetic.dart \
  --cfg.base_policy.dir "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero" \
  --cfg.base_policy.config pi05_libero \
  --cfg.policy_src.dir "$CK/oneshot_src/pi05_libero_oneshotft/original/999" \
  --cfg.policy_src.config pi05_libero_oneshotft \
  --cfg.policy_tgt.dir "$CK/oneshot_tgt/pi05_libero_oneshotft/original/999" \
  --cfg.policy_tgt.config pi05_libero_oneshotft \
  --cfg.scaling_coef "$A" \
  --cfg.output_dir "$OUT" \
  --cfg.overwrite >> "$LOG" 2>&1 &
PID=$!
: > "$MEM"
while kill -0 $PID 2>/dev/null; do
  # uv 아래 python 자식들까지 합친 RSS (GiB)
  rss=$(ps -o rss= --ppid $PID -p $PID 2>/dev/null | awk '{s+=$1} END{printf "%.1f", s/1048576}')
  echo "$(date +%T) $rss" >> "$MEM"; sleep 10
done
wait $PID; rc=$?
peak=$(awk '{if ($2>m) m=$2} END{print m}' "$MEM")
echo "$(date '+%F %T') END rc=$rc wall=$(( $(date +%s) - t0 ))s peak_rss=${peak}GiB size=$(du -sh "$OUT" 2>/dev/null | cut -f1) free=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)G" >> "$LOG"
