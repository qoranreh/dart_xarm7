"""[13] 후속 (b13g) 집계 — 스텝별 기록에서 "멈춤 구간" 을 찾고 그리퍼 명령으로 분류한다. 정의는 프롬프트 그대로이고 결과를 보고 바꾸지 않는다 (EXP_B13G_LOG.md 1절, 본 평가 전 commit).

  source env.sh && source client_env.sh && MPLBACKEND=Agg $LIBERO_PY b13g_summary.py      (→ results/b13g_table.md, b13g_summary.json, b13g_plots/*.png)

기록 한 줄 (eval_xarm7.py --step-log-dir) = 정책 스텝 1개의 env.step 직후 값. 대기 10스텝은 기록에 없다.
  부호  s[t]  = action[6] 의 부호 (> 0 닫기, < 0 열기)                      — 정책이 낸 명령
  목표값 g[t] = grip_target 의 마지막 원소 (닫기 쪽이 +)                     — xArm7 은 1차원, Panda 는 (-c, +c) 라 마지막 원소
  벌어짐 w[t] = |grip_qpos[0]| (Panda 형식 환산 qpos, m)
  손끝   p[t] = eef_pos
멈춤 구간: 시작 스텝 i 에 대해 "i..i+40 의 모든 스텝에서 |p[j] - p[i]| < 1cm" 이면 i 가 조건을 만족. 조건을 만족하는 i 가 a..b 로 이어지면 구간 = [a, b+40].
  (이어지지 않는 두 묶음은 겹치더라도 따로 센다.)
쥔 채 / 연 채: g[a] > 0 이면 쥔 채 멈춤, 아니면 연 채 멈춤.
쥔 채 멈춤의 분류 (위에서부터 먼저 맞는 것):
  닫기 유지               = 구간 스텝의 80% 이상이 s > 0
  열기인데 안 열림        = 구간 안에 s < 0 이 13스텝 이상 이어진 곳이 있고 (첫 번째 것, 시작 r), max(w[r..구간 끝]) - w[a] < 0.005
  열렸는데 팔이 안 움직임 = 위와 같은 곳이 있고 w[k] - w[a] >= 0.005 인 첫 k (>= r) 가 있으며, 구간 끝 - k >= 40
  부호 흔들림             = 그 밖
에피소드 = 가장 긴 멈춤 구간 (길이 같으면 먼저 나온 것) 의 분류. 멈춤 구간이 없으면 "멈춤 없음".
"""
import collections
import glob
import json
import os
import pathlib
import sys

import numpy as np

H = pathlib.Path(os.path.expanduser("~/hayeon/dart_xarm7"))
R = H / "results"
WIN, MOVE, OPEN_RUN, OPEN_GAIN, KEEP = 40, 0.01, 13, 0.005, 0.8
CATS = ["멈춤 없음", "연 채 멈춤", "닫기 유지", "열기인데 안 열림", "열렸는데 팔이 안 움직임", "부호 흔들림"]


def load(tag, task, ep):
    f = R / tag / "steplogs" / f"{tag}_t{task}_ep{ep}.jsonl"
    rows = [json.loads(l) for l in open(f) if l.strip()]
    a = np.array([r["action"] for r in rows], float).reshape(-1, 7)
    return {"n": len(rows), "t": np.array([r["t"] for r in rows], int), "chunk": np.array([r["chunk_first"] for r in rows], bool),
            "a": a, "s": np.sign(a[:, 6]) if len(rows) else np.zeros(0),
            "g": np.array([r["grip_target"][-1] for r in rows], float), "w": np.abs(np.array([r["grip_qpos"][0] for r in rows], float)),
            "p": np.array([r["eef_pos"] for r in rows], float).reshape(-1, 3)}


def runs(mask):
    """True 가 이어지는 묶음 → [(시작, 끝 포함)]."""
    out, st = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and st is None: st = i
        if not m and st is not None: out.append((st, i - 1)); st = None
    return out


def stalls(p):
    n = len(p)
    ok = np.zeros(max(n - WIN, 0), bool)
    for i in range(len(ok)):
        ok[i] = np.linalg.norm(p[i:i + WIN + 1] - p[i], axis=1).max() < MOVE
    return [(a, b + WIN) for a, b in runs(ok)]


def classify(d, a, e):
    """구간 [a, e] (끝 포함) → (분류, 세부)."""
    s, w = d["s"][a:e + 1], d["w"]
    info = {"start": int(a), "end": int(e), "len": int(e - a + 1), "g_start": round(float(d["g"][a]), 3), "close_frac": round(float((s > 0).mean()), 3),
            "open_frac": round(float((s < 0).mean()), 3), "w_start": round(float(w[a]), 4), "w_max": round(float(w[a:e + 1].max()), 4),
            "move_cmd": round(float(np.linalg.norm(d["a"][a:e + 1, :3], axis=1).mean()), 4)}
    if not d["g"][a] > 0:
        return "연 채 멈춤", info
    if info["close_frac"] >= KEEP:
        return "닫기 유지", info
    op = [(x + a, y + a) for x, y in runs(s < 0) if y - x + 1 >= OPEN_RUN]
    if not op:
        return "부호 흔들림", info
    r = op[0][0]
    info["open_run"] = [int(op[0][0]), int(op[0][1])]
    gain = w[r:e + 1] - w[a]
    if gain.max() < OPEN_GAIN:
        return "열기인데 안 열림", info
    k = r + int(np.argmax(gain >= OPEN_GAIN))
    info["opened_at"] = int(k)
    return ("열렸는데 팔이 안 움직임" if e - k >= WIN else "부호 흔들림"), info


def episode(d):
    iv = [classify(d, a, e) for a, e in stalls(d["p"])]
    if not iv:
        return "멈춤 없음", None, iv
    best = max(iv, key=lambda x: x[1]["len"])  # max 는 같은 길이면 먼저 나온 것
    return best[0], best[1], iv


def plot(d, tag, task, ep, succ, cat, iv, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    x = d["t"]
    ax[0].step(x, d["s"], where="mid", color="k", lw=0.8); ax[0].set_ylabel("grip action sign\n(+1 close, -1 open)"); ax[0].set_ylim(-1.3, 1.3)
    ax[1].plot(x, d["g"], color="tab:blue"); ax[1].axhline(0, color="gray", lw=0.5); ax[1].set_ylabel("grip target\n(current_action)")
    ax[2].plot(x, d["w"] * 1000, color="tab:green"); ax[2].set_ylabel("opening\n(equiv qpos, mm)")
    v = np.r_[0, np.linalg.norm(np.diff(d["p"], axis=0), axis=1)] * 1000 if d["n"] else np.zeros(0)
    ax[3].plot(x, v, color="tab:red"); ax[3].set_ylabel("eef speed\n(mm/step)"); ax[3].set_xlabel("policy step (wait excluded)")
    en = {"멈춤 없음": "no stall", "연 채 멈춤": "stall, open", "닫기 유지": "stall holding: keeps CLOSE", "열기인데 안 열림": "stall holding: OPEN cmd but not opening",
          "열렸는데 팔이 안 움직임": "stall holding: opened but arm still", "부호 흔들림": "stall holding: sign flips"}
    for c, i in iv:
        for a_ in ax:
            a_.axvspan(i["start"], i["end"], color="orange" if c != "연 채 멈춤" else "lightgray", alpha=0.25)
    fig.suptitle(f"{tag}  libero_10 t{task} ep{ep}  {'SUCCESS' if succ else 'failure'}  ->  {en[cat]}   (shaded = stall intervals)")
    fig.tight_layout(); fig.savefig(out, dpi=90); plt.close(fig)


def main(tags=("b13g_dart", "b13g_theta0", "b13g_panda"), do_plot=True):
    PL = R / "b13g_plots"; PL.mkdir(exist_ok=True)
    eps, table = [], collections.OrderedDict()
    for tag in tags:
        res = {(x["task_id"], x["episode"]): x for f in sorted(glob.glob(str(R / tag / "client*.jsonl"))) for x in map(json.loads, open(f))}
        for (task, ep), x in sorted(res.items()):
            d = load(tag, task, ep)
            want = x["steps"] + (1 if x["success"] else 0)  # 성공 에피소드는 done 이 난 스텝에서 t 를 올리기 전에 끝나므로 기록이 1줄 많다
            assert d["n"] == want or x.get("error"), (tag, task, ep, d["n"], want)
            cat, best, iv = episode(d)
            eps.append({"tag": tag, "task": task, "ep": ep, "success": bool(x["success"]), "steps": x["steps"], "rows": d["n"], "cat": cat, "longest": best,
                        "intervals": [{"cat": c, **i} for c, i in iv]})
            row = table.setdefault((tag, task), collections.Counter()); row[cat] += 1; row["성공"] += int(x["success"]); row["n"] += 1
            if do_plot:
                plot(d, tag, task, ep, x["success"], cat, iv, PL / f"{tag}_t{task}_ep{ep}.png")
    md = ["| 태그 | task | " + " | ".join(CATS) + " | 성공 |", "|---|---|" + "---|" * (len(CATS) + 1)]
    for tag in tags:
        tot = collections.Counter()
        for (tg, task), row in table.items():
            if tg == tag:
                md.append(f"| {tag} | t{task} | " + " | ".join(str(row[c]) for c in CATS) + f" | {row['성공']}/{row['n']} |"); tot.update(row)
        md.append(f"| **{tag}** | **합** | " + " | ".join(f"**{tot[c]}**" for c in CATS) + f" | **{tot['성공']}/{tot['n']}** |")
        print(f"TABLE {tag}: " + " · ".join(f"{c} {tot[c]}" for c in CATS) + f" · 성공 {tot['성공']}/{tot['n']}")
    md += ["", "멈춤 구간 (에피소드별 전부; 굵은 것 = 그 에피소드의 가장 긴 구간)", "",
           "| 태그 | task | ep | 성공 | 구간 [시작, 끝] | 길이 | 분류 | 시작 목표값 | 닫기 부호 비율 | 열기 부호 비율 | 벌어짐 시작→최대 (mm) | 이동 명령 크기 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in eps:
        for i in e["intervals"]:
            b = "**" if e["longest"] and i["start"] == e["longest"]["start"] else ""
            md.append(f"| {e['tag']} | t{e['task']} | {e['ep']} | {'O' if e['success'] else 'X'} | {b}[{i['start']}, {i['end']}]{b} | {i['len']} | {i['cat']} | {i['g_start']} | "
                      f"{i['close_frac']} | {i['open_frac']} | {i['w_start'] * 1000:.1f}→{i['w_max'] * 1000:.1f} | {i['move_cmd']} |")
            print(f"STALL {e['tag']} t{e['task']} ep{e['ep']} {'성공' if e['success'] else '실패'} [{i['start']},{i['end']}] {i['cat']} 닫기 {i['close_frac']} 이동명령 {i['move_cmd']}")
    (R / "b13g_table.md").write_text("\n".join(md) + "\n")
    json.dump({"params": {"WIN": WIN, "MOVE": MOVE, "OPEN_RUN": OPEN_RUN, "OPEN_GAIN": OPEN_GAIN, "KEEP": KEEP}, "episodes": eps}, open(R / "b13g_summary.json", "w"), ensure_ascii=False, indent=1)
    # STOP2 2번: xArm7 두 태그의 "쥔 채 멈춤" 에피소드 분류
    held = collections.Counter(e["cat"] for e in eps if e["tag"] != "b13g_panda" and e["cat"] in CATS[2:])
    n = sum(held.values())
    top = held.most_common(1)[0] if n else (None, 0)
    print(f"TABLE xArm7 쥔 채 멈춤 {n}건: " + " · ".join(f"{c} {held[c]}" for c in CATS[2:]) + " → " + ("해당 없음 (0건)" if not n else top[0] if top[1] / n >= 0.6 else "섞임"))


if __name__ == "__main__":
    main(*( [tuple(sys.argv[1:])] if len(sys.argv) > 1 else [] ))
