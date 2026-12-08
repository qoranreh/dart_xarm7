"""[13] 후속 (b13g) STOP1 판정 — 양성 대조 (잘 놓는 에피소드) 에서 기록과 그리퍼 부호 해석이 맞는지 본다. 마지막 줄 STOP1_PASS=0/1.
  $LIBERO_PY b13g_stop1.py b13g_s1_dart_t2
(a) 1개 이상 성공, errors 0.
(b) 에피소드마다 기록 행 수 = 결과 JSONL 의 steps (성공 에피소드는 steps + 1: done 이 난 스텝에서 t 를 올리기 전에 끝남 — eval_xarm7.py).
(c) 성공 에피소드마다: 닫기 부호 (action[6] > 0) 가 나온 뒤 열기 부호 (< 0) 가 5스텝 이상 이어지는 곳이 있고,
    그 5번째 스텝 뒤 15스텝 안에 벌어짐이 그 에피소드 최대값의 80% 이상으로 돌아온다. (열기 묶음이 여러 개면 하나라도 맞으면 통과)
부호 확인용으로 목표값 (grip_target) 이 부호를 따라가는지도 찍는다: 닫기 부호 스텝에서 목표값 증가·열기 부호 스텝에서 감소한 비율 (포화 -1/+1 제외).
"""
import glob
import json
import sys

import numpy as np

from b13g_summary import R, load, runs

tag = sys.argv[1]
res = sorted((json.loads(l) for f in glob.glob(str(R / tag / "client*.jsonl")) for l in open(f)), key=lambda x: (x["task_id"], x["episode"]))
errs = [x["error"] for x in res if x.get("error")]
a_ok = sum(x["success"] for x in res) >= 1 and not errs
print(f"(a) 성공 {sum(x['success'] for x in res)}/{len(res)}, errors {len(errs)} → {'통과' if a_ok else '미달'}")
b_ok = c_ok = True
for x in res:
    d = load(tag, x["task_id"], x["episode"])
    want = x["steps"] + (1 if x["success"] else 0)
    b_ok &= d["n"] == want
    s, g, w = d["s"], d["g"], d["w"]
    dg = np.diff(np.r_[g[0], g])  # 첫 스텝은 직전 값을 모름 → 0
    mv = (np.abs(g) < 0.999) & (np.arange(d["n"]) > 0)
    follow = float(np.mean(np.sign(dg[mv]) == s[mv])) if mv.any() else float("nan")
    msg = f"t{x['task_id']} ep{x['episode']} {'성공' if x['success'] else '실패'}: 행 {d['n']} / steps {x['steps']} (기대 {want}) · 부호 닫기 {int((s > 0).sum())} 열기 {int((s < 0).sum())} 0 {int((s == 0).sum())}" \
          f" · 목표값 범위 [{g.min():.2f}, {g.max():.2f}] 부호 따라감 {follow:.2f} · 벌어짐 {w.min() * 1000:.1f}~{w.max() * 1000:.1f}mm"
    if x["success"]:
        first_close = int(np.argmax(s > 0)) if (s > 0).any() else None
        hit = None
        if first_close is not None:
            for r0, r1 in runs(s < 0):
                if r0 > first_close and r1 - r0 + 1 >= 5:
                    seg = w[r0 + 4:r0 + 4 + 16]  # 5번째 열기 스텝 ~ 그 뒤 15스텝
                    if seg.max() >= 0.8 * w.max():
                        hit = (r0, r1, int(r0 + 4 + np.argmax(seg >= 0.8 * w.max())), float(seg.max())); break
        c_ok &= hit is not None
        msg += (f" · (c) 열기 묶음 [{hit[0]}, {hit[1]}] → 스텝 {hit[2]} 에 벌어짐 {hit[3] * 1000:.1f}mm ≥ 80% × {w.max() * 1000:.1f}mm" if hit
                else f" · (c) 미달 (첫 닫기 {first_close}, 열기 묶음 {[r for r in runs(s < 0) if r[1] - r[0] >= 4][:5]})")
    print(msg)
print(f"(b) 행 수 일치 → {'통과' if b_ok else '미달'}")
print(f"(c) 닫기 뒤 열기 5스텝 → 15스텝 안에 벌어짐 80% → {'통과' if c_ok and a_ok else '미달'}")
print(f"STOP1_PASS={int(a_ok and b_ok and c_ok)}")
