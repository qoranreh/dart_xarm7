#!/usr/bin/env bash
# [12] DART + ECG 1단계 (b12): θ*(t0 적응, α=0.4) 고정 → 0.5초 행동 묶음을 모아 분류기 ℓ_φ(x_t, t) 가 성공/실패를 가르는지 (AUC) 만 본다.
# 순서: 환경 복원 확인 → 체크포인트 단계 배치·θ* 합성 (공식 CPU 경로 run_dart_merge.sh 0.4) → STOP1 단위 시험 (serve_ecg.py --selftest, 1~5번)
#       → STOP1 6번 (t0 × 초기 상태 0–1, 묶음 npz 확인) → 비례 확인 (HF dart_a0.5 vs dart_a0.4) → 코드 git commit
#       → 수집 2개 (보정 task t0 t2 t4 t6 × 초기 상태 0–49, --seed 0 / 1, 가이던스 꺼짐) → 데이터 확인 (a)(b)(c) → git commit
#       → ecg_clf.py (5-폴드, task 하나 빼기, 기록용 변형 2개, 최종 1개) → ecg_auc.py → git commit → 영상 HF 백업 → STOP2 에서 멈춤.
# 보고 task (t1 t3 t5 t7) 와 가이던스를 켠 로봇 평가는 이 러너에 없다. 결과 태그는 전부 b12_.
# 평가 틀은 run_b13.sh 와 같다: exp6_env v0, seed 7 (클라이언트 기본), 클라이언트 5개, 영상 기본값 (task 마다 ep0), 렌더 캐시 잡 로컬,
#   무효 (errors≠0 또는 행 수≠task×trials) 태그는 원본을 두고 태그 전체를 <태그>_r2 로 1번만 다시.
# 저장 공간 (2026-11-29 잡 143760: /dev/shm 여유 28G, /var/tmp 5.4G): 합성 때만 θ0 를 bf16 (11.6G → 4.9G, DART 로더 기준 비트 동일) 으로 줄이고
#   oneshot_tgt 는 홈 임시 폴더 (~/b12_tmp_ckpts, 4.9G) 에 두었다가 합성 직후 지운다 (사용자 승인). oneshot_src·tgt 는 합성 뒤 삭제 (HF 에 있음).
#   setsid nohup bash ~/hayeon/dart_xarm7/run_b12.sh > /dev/null 2>&1 < /dev/null &
# 진행: $DART_ROOT/eval/status_b12.txt. 끝난 단계는 건너뜀 → 중간에 죽으면 다시 띄우면 이어서.
# B12_PROP=waive 로 띄우면 비례 확인을 건너뛴다 (HF 에 dart_a0.5 가 없을 때, 사용자 승인이 있을 때만).
set -uo pipefail
source ~/hayeon/dart_xarm7/env.sh
source ~/hayeon/dart_xarm7/exp6_cond.sh
exp6_env v0 || exit 2
export MESA_SHADER_CACHE_DIR=$DART_ROOT/mesa-cache; mkdir -p "$MESA_SHADER_CACHE_DIR"
H=~/hayeon/dart_xarm7; CK=$DART_ROOT/ckpts; L=$DART_ROOT/logs
T0=$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero
ALPHA=0.4; TH=$CK/dart_a$ALPHA            # θ* = t0 적응, α=0.4 (프롬프트 [θ* 선택])
CAL="0 2 4 6"
TMPH=~/b12_tmp_ckpts                       # 합성 동안만 쓰는 홈 임시 폴더 (oneshot_tgt)
CLF=$DART_ROOT/b12/clf
TAGS="b12_cal_dart_rep1 b12_cal_dart_rep2"
ST=$DART_ROOT/eval/status_b12.txt; RL=$DART_ROOT/eval/run_b12.log; mkdir -p "$(dirname "$ST")" "$L" "$CK"
exec 9> "$DART_ROOT/eval/run_b12.lock"; flock -n 9 || { echo "run_b12.sh 가 이미 돌고 있음"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
# HF_HUB_DISABLE_XET=1: hf-xet 가 받는 만큼을 $HF_HOME/xet (= /dev/shm) 에 조각 캐시로 한 벌 더 쌓는다 (11-29 02:17 /dev/shm 100% 의 원인) → 일반 HTTP 로 받는다
hf_env() { HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 "$@"; }
free_g() { df -BG --output=avail "$(readlink -f "$DART_ROOT")" | tail -1 | tr -dc 0-9; }
home_g() { du -sBG ~ 2>/dev/null | cut -f1 | tr -dc 0-9; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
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

up_videos() {  # b12 평가 영상 전부 → HF b12/videos/<태그>/ (사용자 상시 지시)
  local VS=$DART_ROOT/b12_videos n=0 d t
  for d in "$DART_ROOT"/eval/b12_*/videos; do
    ls "$d"/*.mp4 > /dev/null 2>&1 || continue
    t=$(basename "$(dirname "$d")"); mkdir -p "$VS/$t"; ln -f "$d"/*.mp4 "$VS/$t/"; n=$(( n + $(ls "$d"/*.mp4 | wc -l) ))
  done
  [ "$n" -gt 0 ] || { log "영상 없음 — HF 업로드 안 함"; return 0; }
  ( cd "$DART_REPO" && hf_env .venv/bin/python $H/upload_folder_hf.py "$VS" b12/videos "(b12 평가 영상, 기본값 = task 마다 ep0)" ) > $L/b12_hf_videos.log 2>&1
  log "HF b12/videos rc=$? (영상 $n개): $(grep '^b12/videos:' $L/b12_hf_videos.log | tail -1)$(grep -o 'Private storage limit reached' $L/b12_hf_videos.log | head -1)"
}
gitc() {  # gitc <메시지> <경로...>
  local m=$1; shift
  ( cd ~/hayeon && git add "$@" && git commit -q -m "$m

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && log "git commit $(git log --oneline -1)" ) || log "git commit 실패/변경 없음"
}
stop() { log "멈춤: $*"; up_videos; log "=== [b12] STOPPED ==="; exit 0; }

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
  log "EVAL $tag start (θ*=dart_a$ALPHA robot=XArm7 tasks=[$tasks] × $trials, 서버 serve_ecg.py $sx${note:+ · $note})"
  mkdir -p "$R"; t0=$(date +%s)
  { printf 'tag=%s\ncond=v0 XARM7_COLOR=%s XARM7_DYNAMICS=%s\nserver=serve_ecg config=pi05_libero dir=%s args=%s (가이던스 꺼짐)\n' "$tag" "$XARM7_COLOR" "$XARM7_DYNAMICS" "$TH" "$sx"
    printf 'client=eval_xarm7_chunks robot=XArm7 suite=libero_spatial tasks=%s trials=%s nclient=%s seed=7 videos=default(ep0) MESA_SHADER_CACHE_DIR=local\n' "$tasks" "$trials" "$nc"
    [ -n "$note" ] && printf 'note=%s\n' "$note"
    printf 'job=%s host=%s gpu=%s start=%s\n' "$PBS_JOBID" "$(hostname)" "$GPU" "$(date '+%F %T')"; } > "$R/meta.txt"
  EVAL_CKPT_INFO="pi05_libero:$TH" TAG=$tag CONFIG=pi05_libero DIR=$TH ROBOT=XArm7 SUITE=libero_spatial TASKS="$tasks" TRIALS=$trials NCLIENT=$nc \
    SERVE_EXTRA_ARGS="$sx" bash $H/run_eval_ecg.sh >> "$RL" 2>&1
  rc=$?
  echo "end=$(date '+%F %T') wall=$(( $(date +%s) - t0 ))s rc=$rc" >> "$R/meta.txt"
  log "EVAL $tag rc=$rc wall=$(( $(date +%s) - t0 ))s: $(cat $R/summary.txt 2>/dev/null) | 영상 $(ls $DART_ROOT/eval/$tag/videos/*.mp4 2>/dev/null | wc -l)개"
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

log "=== [b12] 시작 (job $PBS_JOBID, $(hostname), $GPU, θ*=t0 적응 α=$ALPHA, XARM7_COLOR=$XARM7_COLOR XARM7_DYNAMICS=$XARM7_DYNAMICS, DART_ROOT -> $(readlink -f $DART_ROOT), 여유 $(free_g)G, 홈 $(home_g)G) ==="

# ---- 준비 1. 환경 복원 확인 (repo·osmesa·uv_sync·libero_venv; 체크포인트는 아래에서 단계적으로) ----
RS=$L/restore/status.txt
until grep -qE "ENV_DONE|ALL_DONE|중단" "$RS" 2>/dev/null; do sleep 30; done
for s in repo osmesa uv_sync libero_venv; do
  grep -q " $s END rc=0 " "$RS" || stop "복원 단계 $s 실패: $(grep " $s END" "$RS" | tail -1)"
done
log "환경 복원 확인: $(grep -E 'ENV_DONE|ALL_DONE' "$RS" | tail -1 | sed 's/^[0-9-]* [0-9:]* //')"

# ---- 준비 2. θ* 합성 (공간이 모자라 단계 배치: θ0 → bf16, src = /dev/shm, tgt = 홈 임시) ----
MLOG=$L/dart_a$ALPHA.log
if grep -q "END rc=0" "$MLOG" 2>/dev/null && [ -d "$TH/params" ]; then
  log "MERGE α=$ALPHA 이미 완료 — 건너뜀"
else
  if [ ! -d "$T0/params" ]; then
    [ "$(free_g)" -ge 13 ] || stop "θ0 (fp32 11.6G) 받을 공간 부족 (여유 $(free_g)G < 13G)"
    log "θ0 받기 시작 (gs://openpi-assets/checkpoints/pi05_libero, 11.6G, 여유 $(free_g)G)"
    ( cd "$DART_REPO" && uv run python -c "from openpi.shared import download as d; print(d.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))" ) > $L/b12_theta0.log 2>&1 \
      || stop "θ0 받기 실패 ($L/b12_theta0.log)"
  fi
  if [ ! -e "$T0/params_dtype.txt" ]; then
    log "θ0 fp32 → bf16 변환 (convert_ckpt_bf16.py, 제자리; 저장 뒤 다시 읽어 비트 비교)"
    ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 .venv/bin/python $H/convert_ckpt_bf16.py "$T0" ) > $L/b12_theta0_bf16.log 2>&1
    grep -q "^\[bf16\] OK" $L/b12_theta0_bf16.log || stop "θ0 bf16 변환 실패 ($L/b12_theta0_bf16.log)"
    log "θ0 bf16: $(grep 'GiB, 배열' $L/b12_theta0_bf16.log | tail -1) | 여유 $(free_g)G"
  fi
  SRC=$CK/oneshot_src/pi05_libero_oneshotft/original/999; TGT=$CK/oneshot_tgt/pi05_libero_oneshotft/original/999
  if [ ! -d "$SRC/params" ]; then
    [ "$(free_g)" -ge 11 ] || stop "oneshot_src 4.9G + 합성 결과 4.9G 공간 부족 (여유 $(free_g)G < 11G)"
    ( cd "$DART_REPO" && hf_env .venv/bin/python $H/fetch_ckpts_hf.py "$CK" oneshot_src ) > $L/b12_hf_src.log 2>&1
    log "HF $(grep '^oneshot_src → ' $L/b12_hf_src.log | tail -1)"
    grep -q "^oneshot_src → .*크기 일치 True" $L/b12_hf_src.log || stop "oneshot_src 받기 실패"
  fi
  c=$(hf_sha "$SRC" oneshot_src); log "oneshot_src $c"; [[ $c == OK* ]] || stop "oneshot_src 내용 손상 — 지우고 다시 받을 것"
  if [ ! -d "$TGT/params" ]; then
    rm -rf "$TMPH"   # 받다 만 파일이 남아 있으면 크기만 맞는 빈 파일이 그대로 통과한다 (11-29 02:21 합성 실패 원인) → 항상 빈 폴더에서
    hg=$(home_g); [ "$hg" -le 20 ] || stop "홈 사용량 ${hg}G > 20G — oneshot_tgt 4.9G 를 홈 임시 폴더에 둘 수 없음"
    mkdir -p "$TMPH"
    ( cd "$DART_REPO" && hf_env .venv/bin/python $H/fetch_ckpts_hf.py "$TMPH" oneshot_tgt ) > $L/b12_hf_tgt.log 2>&1
    log "HF $(grep '^oneshot_tgt → ' $L/b12_hf_tgt.log | tail -1) (홈 임시 $TMPH, 홈 ${hg}G → $(home_g)G)"
    grep -q "^oneshot_tgt → .*크기 일치 True" $L/b12_hf_tgt.log || stop "oneshot_tgt 받기 실패"
    ln -sfn "$TMPH/oneshot_tgt" "$CK/oneshot_tgt"
  fi
  c=$(hf_sha "$TGT" oneshot_tgt); log "oneshot_tgt $c"; [[ $c == OK* ]] || stop "oneshot_tgt 내용 손상 — $TMPH 를 지우고 다시 받을 것"
  [ "$(free_g)" -ge 6 ] || stop "합성 결과 4.9G 공간 부족 (여유 $(free_g)G < 6G)"
  log "MERGE α=$ALPHA start (여유 $(free_g)G, 입력: θ0 bf16 / src $(readlink -f $CK/oneshot_src) / tgt $(readlink -f $CK/oneshot_tgt))"
  bash $H/run_dart_merge.sh "$ALPHA"
  log "MERGE α=$ALPHA $(tail -1 "$MLOG")"
  grep -q "END rc=0" "$MLOG" && [ -d "$TH/params" ] || stop "합성 α=$ALPHA 실패 ($MLOG)"
  rm -rf "$CK/oneshot_src" "$TMPH"; rm -f "$CK/oneshot_tgt"
  log "합성 입력 정리: oneshot_src·oneshot_tgt 삭제 (HF 에 있음), 홈 임시 폴더 삭제 → 여유 $(free_g)G, 홈 $(home_g)G"
fi
[ -e "$TMPH" ] && { rm -rf "$TMPH"; rm -f "$CK/oneshot_tgt"; log "남아 있던 홈 임시 폴더 삭제"; }

# ---- STOP1 1~5번: 단위 시험 (로봇 없음) ----
SJ=$H/results/b12_selftest.json
if [ ! -s "$SJ" ]; then
  log "STOP1 단위 시험 시작 (serve_ecg.py --selftest)"
  ( cd "$DART_REPO" && XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 .venv/bin/python $H/serve_ecg.py --config pi05_libero --dir "$TH" --selftest "$SJ" ) > $L/b12_selftest.log 2>&1 \
    || stop "단위 시험 실행 실패 ($L/b12_selftest.log): $(tail -1 $L/b12_selftest.log)"
fi
S1=$(/usr/bin/python3 - "$SJ" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"1 동등성 max|Δactions|={r['t1_max_diff_actions']:.3g} ({'통과' if r['t1_pass'] else '미달'}) · 2 왕복 {r['t2_max_diff_roundtrip']:.3g} ({'통과' if r['t2_pass'] else '미달'}) · "
      f"3 w=0: fp32 {r['t3_fp32_max_diff_norm']:.3g} ({'통과' if r['t3_pass'] else '미달'}; 바꾼 기준, 사용자 승인 11-29), bf16 {r['t3_max_diff_actions']:.3g} (원래 기준 ≤1e-4 {'통과' if r['t3_bf16_pass_1e-4'] else '미달'}) · 4 부호 {r['t4_wins']}/10, ‖δv‖−0.2‖v‖ 최대 {r['t4_max_dv_minus_cap']:.3g}, "
      f"상한 걸린 걸음 {100 * r['t4_capped_frac']:.0f}% ({'통과' if r['t4_pass'] else '미달'}) · 5 지연 {r['t5_ms_off']:.0f} / {r['t5_ms_on']:.0f} ms (×{r['t5_ratio']:.2f})")
print("S_OK" if r["pass_all"] else "S_FAIL")
PY
)
log "STOP1 단위 시험: $(echo "$S1" | head -1)"
echo "$S1" | tail -1 | grep -q S_OK || stop "STOP1 단위 시험 미달"

# ---- STOP1 6번: 저장 확인 (t0 × 초기 상태 0–1) ----
ev b12_s1_save_t0 0 2 2 "--seed 0" "STOP1 6번 저장 확인"
log "STOP1 6번: $(pick b12_s1_save_t0) $(check "$(pick b12_s1_save_t0)" 2) | chunks.npz $(ls -la $H/results/$(pick b12_s1_save_t0)/chunks.npz 2>/dev/null | awk '{print $5}') bytes"

# ---- 준비 2 (이어서). 비례 확인: b13 과 같은 θ* 인지 (A = HF dart_a0.5, B = dart_a0.4) ----
CMPF=$L/b12_compare_0.5_vs_0.4.txt
if [ "${B12_PROP:-require}" = waive ]; then
  log "비례 확인 건너뜀 (B12_PROP=waive — 사용자 승인)"
else
  if [ ! -s "$CMPF" ]; then
    if [ ! -d "$CK/dart_a0.5/params" ]; then
      [ "$(free_g)" -ge 7 ] || stop "dart_a0.5 4.9G 받을 공간 부족 (여유 $(free_g)G)"
      ( cd "$DART_REPO" && hf_env .venv/bin/python $H/fetch_ckpts_hf.py "$CK" dart_a0.5 ) > $L/b12_hf_a0.5.log 2>&1
      log "HF $(grep '^dart_a0.5 → ' $L/b12_hf_a0.5.log | tail -1)"
      grep -q "^dart_a0.5 → .*크기 일치 True" $L/b12_hf_a0.5.log || { rm -rf "$CK/dart_a0.5"; stop "비례 확인 불가: HF 에 dart_a0.5 없음 (STOP1 자동 통과 기준 미달 — 올린 뒤 다시 띄우거나 B12_PROP=waive)"; }
    fi
    ( cd "$DART_REPO" && JAX_PLATFORMS=cpu .venv/bin/python $H/compare_merge.py $CK/dart_a0.5 $TH $T0 ) > "$CMPF" 2>&1
  fi
  CMP=$(/usr/bin/python3 - "$CMPF" <<'PY'
import math, re, sys
a2 = b2 = ab = 0.0; rows = []
for l in open(sys.argv[1]):
    m = re.match(r"\s+(vision|vlm|expert)\s+([\d.]+) \| ([\d.]+) \| ([-\d.]+) \| ([\d.eE+-]+) \|", l)
    if m:
        name, r, c, na = m.group(1), float(m.group(3)), float(m.group(4)), float(m.group(5))
        nb = r * na; a2 += na * na; b2 += nb * nb; ab += c * na * nb; rows.append(f"{name} 비 {r:.3f} cos {c:.3f}")
if len(rows) != 3:
    print(f"모듈 줄 {len(rows)}개 — 파싱 실패"); print("FAIL"); sys.exit()
ratio, cos = math.sqrt(b2 / a2), ab / math.sqrt(a2 * b2)
print(f"전체 ‖δ_0.4‖/‖δ_0.5‖={ratio:.4f} cos={cos:.4f} | " + " / ".join(rows))
print("OK" if 0.7 <= ratio <= 0.9 and cos >= 0.9 else "FAIL")
PY
)
  log "비례 확인 (A=HF dart_a0.5, B=dart_a0.4; b13: 0.807, 0.977): $(echo "$CMP" | head -1)"
  echo "$CMP" | tail -1 | grep -q OK || stop "비례 확인 미달 (기대 0.7–0.9, cos ≥ 0.9) — 수집 안 함"
  rm -rf "$CK/dart_a0.5"; log "dart_a0.5 삭제 (비교에만 씀) → 여유 $(free_g)G"
fi
log "STOP1 자동 통과 → 수집"

# ---- 준비 3. 러너·분석 코드를 수집 전에 git commit ----
gitc "[12] ECG 1단계 (b12): 구현 + STOP1 단위 시험·저장 확인 — 수집 전 (잡 $PBS_JOBID, $(hostname))" \
  $H/serve_ecg.py $H/eval_xarm7_chunks.py $H/run_eval_ecg.sh $H/ecg_clf.py $H/ecg_auc.py $H/run_b12.sh $H/EXP_B12_LOG.md \
  $H/results/b12_selftest.json $H/results/b12_selftest_first.json $H/results/b12_s1_save_t0*

# ---- 수집: 보정 task × 초기 상태 0–49 × 2번 (가이던스 꺼짐) ----
hg=$(home_g); log "홈 사용량 ${hg}G (chunks.npz 는 태그당 수 MB)"; [ "$hg" -le 26 ] || stop "홈 여유 부족 (${hg}G)"
ev b12_cal_dart_rep1 "$CAL" 50 5 "--seed 0"
ev b12_cal_dart_rep2 "$CAL" 50 5 "--seed 1"
USE="$(pick b12_cal_dart_rep1) $(pick b12_cal_dart_rep2)"

# ---- 데이터 확인 (a)(b)(c) — 하나라도 미달이면 분류기 학습 전에 멈춤 ----
DC=$(/usr/bin/python3 - "$H/results" $USE <<'PY'
import sys
import numpy as np
R, tags = sys.argv[1], sys.argv[2:]
Z = [np.load(f"{R}/{t}/chunks.npz") for t in tags]
task = np.concatenate([z["task_id"] for z in Z]); suc = np.concatenate([z["success"] for z in Z]); steps = np.concatenate([z["steps"] for z in Z])
X = np.concatenate([z["actions_norm"] for z in Z]); nB = sum(int(z["success"][z["ep_index"]].sum()) for z in Z)
L, f8 = [], 0
for k in sorted(set(task.tolist())):
    m = task == k; s, f = int(suc[m].sum()), int((~suc[m]).sum()); f8 += f >= 8
    q = lambda v: "/".join(str(int(x)) for x in np.percentile(v, [0, 50, 100])) if len(v) else "-"
    L.append(f"t{k} 성공 {s} 실패 {f} (길이 min/중앙/max 성공 {q(steps[m & suc])} 실패 {q(steps[m & ~suc])})")
S, F, n = int(suc.sum()), int((~suc).sum()), len(suc)
a = all(len(z["task_id"]) == 200 for z in Z)
b, c = 276 <= S <= 372, F >= 40 and f8 >= 2
print(f"태그 {' '.join(tags)} | 에피소드 {n} 성공 {S} ({100 * S / n:.1f}%) 실패 {F} | " + " · ".join(L) + f" | 묶음 A {len(X)} B {nB} | 회전 차원 |ã|>1 비율 {100 * np.mean(np.abs(X[..., 3:6]) > 1):.2f}%")
print(f"(a) 태그당 200 에피소드·npz·jsonl 일치 {'통과' if a else '미달'} · (b) 성공 276~372 {'통과' if b else '미달'} ({S}) · (c) 실패 ≥40 이고 실패 8개 이상 task ≥2 {'통과' if c else '미달'} ({F}, {f8}개)")
print("D_OK" if a and b and c else "D_FAIL")
PY
)
echo "$DC" > $H/results/b12_data_check.txt
log "데이터: $(echo "$DC" | sed -n 1p)"; log "데이터 확인: $(echo "$DC" | sed -n 2p)"
gitc "[12] ECG 1단계 (b12): 보정 task 묶음 수집 400 에피소드 (θ*=t0 α=$ALPHA, 잡 $PBS_JOBID, $(hostname))" $H/results/b12_cal_dart_rep* $H/results/b12_data_check.txt
echo "$DC" | tail -1 | grep -q D_OK || stop "데이터 확인 미달 — 분류기 학습 안 함"

# ---- 분류기 학습 (5-폴드, task 하나 빼기, 기록용 변형, 최종) → AUC ----
if [ ! -s "$CLF/train_log.json" ]; then
  log "분류기 학습 시작 (ecg_clf.py, 태그 $USE)"
  ( cd "$DART_REPO" && .venv/bin/python $H/ecg_clf.py --tags $USE --out "$CLF" --final $H/results/b12_clf_final.npz ) > $L/b12_clf.log 2>&1 \
    || stop "ecg_clf.py 실패 ($L/b12_clf.log): $(tail -1 $L/b12_clf.log)"
  log "분류기 학습 끝: $(grep -c '^\[clf\] .*best step' $L/b12_clf.log)개 | $(grep '^\[clf\] 묶음' $L/b12_clf.log)"
fi
( cd "$DART_REPO" && PYTHONPATH=$H .venv/bin/python $H/ecg_auc.py --tags $USE --models "$CLF" ) > $L/b12_auc.log 2>&1 \
  || stop "ecg_auc.py 실패 ($L/b12_auc.log): $(tail -1 $L/b12_auc.log)"
log "AUC: $(grep '^VERDICT' $L/b12_auc.log)"
cp $CLF/train_log.json $H/results/b12_clf_train_log.json 2>/dev/null
gitc "[12] ECG 1단계 (b12): 분류기 AUC·판정 (잡 $PBS_JOBID, $(hostname))" $H/results/b12_clf_final.npz $H/results/b12_clf_final.json \
  $H/results/b12_clf_train_log.json $H/results/b12_scores.npz $H/results/b12_auc.md $H/results/b12_auc.json $H/results/b12_auc_bins.png
up_videos
log "=== [b12] STOP2 — 여기서 멈춤 (가이던스 평가·보고 task 는 새 프롬프트로) ==="
