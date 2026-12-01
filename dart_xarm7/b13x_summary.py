"""[13] 확장 B·C (b13x) 집계 — 결과만 읽음 (새 실행 없음).  /usr/bin/python3 ~/hayeon/dart_xarm7/b13x_summary.py

b13_summary.py 와 같은 방식:
- 태그마다 행 수 = task 수 × TRIALS, errors 0, (task_id, episode) 중복 없음, 집합이 정확히 TASKS × 0..TRIALS-1, robot 일치를 assert. <태그>_r2 가 있으면 그것을 쓴다.
- 평균 % 의 95% CI = Clopper–Pearson. 짝 비교 ((task_id, episode) 로 맞춤): 차이 %p, task 층화 짝 부트스트랩 1만 번 (각 task 안에서 TRIALS 쌍 복원추출,
  비교마다 np.random.default_rng(0), task 번호 순서로 (10000, TRIALS) 씩), 백분위 2.5·97.5, McNemar 정확 검정 양측 (엇갈린 쌍 이항, p=0.5).
- 판정 (프롬프트 STOP2, suite·블록마다, 미리 정한 기준 그대로): 대조군 통과 = θ0·Panda ≥ 90% / 지지 = 차이 ≥ +5%p 이고 짝 CI 하한 > 0 /
  역효과 = 차이 ≤ −5%p 이고 CI 상한 < 0 / 효과 없음 = |차이| < 1.5%p / 그 밖 = 판단 불가. zero-shot ≥ 90% = '천장', < 5% = '바닥' (따로 표시).
  카드 가설은 Goal 표 3 의 DART(α*) − zero-shot 판정으로만: 지지 = H1, 역효과·효과 없음 = H2, 판단 불가는 그대로.
- 블록 규칙 표시: 블록의 Panda < 70% 이면 xArm7 태그를 돌리지 않음 ('평가가 깨짐, 건너뜀'), 70% 이상 90% 미만이면 '대조군 미달, 해석 보류'.
- Holm: Goal (표 3 의 DART(α*) − zero-shot)·Object·LIBERO-10 세 검정의 McNemar p (있는 것만; 몇 개로 보정했는지 같이 적음).
- task 지도 구분 (설명용, 미리 고정): zero-shot ≥ 90% = '원래 됨' / 그 밖에서 차이 ≥ +20%p = 'DART 가 올림' / 차이 ≤ −20%p = 'DART 가 내림' /
  그 밖에서 DART < 50% = '낮게 남음' / 나머지 = '비슷'. Spatial t0 은 '적응 task'.
출력: results/b13x_table3.md, b13x_table4.md, b13x_taskmap.md, b13x_summary.json
"""
import collections
import datetime
import json
import pathlib

import numpy as np
from scipy.stats import binomtest

R = pathlib.Path.home() / "hayeon/dart_xarm7/results"
B = 10000
choice = dict(l.split("=", 1) for l in (R / "b13_alpha_choice.txt").read_text().splitlines() if "=" in l and not l.startswith("|"))
AS = choice["alpha_star"]

GOAL3 = {"suite": "libero_goal", "tasks": [1, 3, 5, 7], "trials": 50}
ROWS3 = [("panda", "b13x_goal_panda", "θ0 · Panda (양성 대조)", "Panda"),
         ("theta0", "b13x_goal_theta0", "zero-shot θ0 · xArm7", "XArm7"),
         ("dart", "b13x_goal_dart_main", f"DART θ*(α*={AS}) · xArm7", "XArm7"),
         ("dart04", "b13x_goal_dart_a0.4", "DART θ*(α=0.4, 참고) · xArm7", "XArm7")]
COMP3 = [("main", "DART(α*) − zero-shot", "dart", "theta0"), ("ref04", "DART(0.4) − zero-shot", "dart04", "theta0"),
         ("a_vs_04", "DART(α*) − DART(0.4)", "dart", "dart04")]
BLOCKS = [("goalr", "libero_goal", [0, 2, 4, 6, 8, 9], "Goal 나머지"), ("spr", "libero_spatial", [8, 9], "Spatial 나머지"),
          ("obj", "libero_object", list(range(10)), "Object"), ("l10", "libero_10", list(range(10)), "LIBERO-10")]
TRIALS2 = 20


def used_tag(tag):
    return f"{tag}_r2" if (R / f"{tag}_r2" / "summary.txt").exists() else tag


def exists(tag):
    return (R / used_tag(tag) / "summary.txt").exists()


def load(tag, robot, tasks, trials):
    used = used_tag(tag)
    rows = [json.loads(l) for f in sorted((R / used).glob("client*.jsonl")) for l in open(f) if l.strip()]
    keys = collections.Counter((x["task_id"], x["episode"]) for x in rows)
    n = len(tasks) * trials
    assert len(rows) == n, f"{used}: {len(rows)}행 (기대 {n})"
    assert not any(x.get("error") for x in rows), f"{used}: errors {sum(1 for x in rows if x.get('error'))}"
    assert max(keys.values()) == 1, f"{used}: (task_id, episode) 중복"
    assert set(keys) == {(t, e) for t in tasks for e in range(trials)}, f"{used}: (task_id, episode) 집합이 {tasks} × 0–{trials - 1} 이 아님"
    assert {x["robot"] for x in rows} == {robot}, f"{used}: robot {sorted({x['robot'] for x in rows})} (기대 {robot})"
    lang = {x["task_id"]: x["task"] for x in rows}
    return used, {(x["task_id"], x["episode"]): int(x["success"]) for x in rows}, lang


def cp(k, n):
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return 100 * ci.low, 100 * ci.high


def row(tag, name, robot, tasks, trials):
    used, s, lang = load(tag, robot, tasks, trials)
    by = {t: sum(s[(t, e)] for e in range(trials)) for t in tasks}
    k, n = sum(by.values()), len(tasks) * trials
    lo, hi = cp(k, n)
    return {"tag": used, "name": name, "by_task": by, "success": k, "n": n, "rate": 100 * k / n, "cp_lo": lo, "cp_hi": hi, "_s": s, "_lang": lang}


def paired(a, b, tasks, trials):
    assert set(a) == set(b)
    d = {t: np.array([a[(t, e)] - b[(t, e)] for e in range(trials)]) for t in tasks}
    n = len(tasks) * trials
    rng = np.random.default_rng(0)
    boot = np.zeros(B)
    for t in tasks:
        boot += d[t][rng.integers(0, trials, size=(B, trials))].sum(axis=1)
    lo, hi = np.percentile(100 * boot / n, [2.5, 97.5])
    nb = sum(1 for k in a if a[k] == 1 and b[k] == 0)
    nc = sum(1 for k in a if a[k] == 0 and b[k] == 1)
    p = binomtest(nb, nb + nc, 0.5).pvalue if nb + nc else 1.0
    return {"diff_pp": 100 * sum(v.sum() for v in d.values()) / n, "ci_lo": float(lo), "ci_hi": float(hi), "only_a": nb, "only_b": nc,
            "mcnemar_p": float(p), "by_task_pp": {f"t{t}": 100 * float(d[t].mean()) for t in tasks}}


def verdict(c):
    if c["diff_pp"] >= 5 and c["ci_lo"] > 0:
        return "지지"
    if c["diff_pp"] <= -5 and c["ci_hi"] < 0:
        return "역효과"
    if abs(c["diff_pp"]) < 1.5:
        return "효과 없음"
    return "판단 불가"


def flags(rows):
    f = []
    if "panda" in rows:
        pr = rows["panda"]["rate"]
        f.append("대조군 통과" if pr >= 90 else ("대조군 미달, 해석 보류" if pr >= 70 else "평가가 깨짐 (Panda < 70%)"))
    if "theta0" in rows:
        z = rows["theta0"]["rate"]
        if z >= 90:
            f.append("천장 (zero-shot ≥ 90%)")
        elif z < 5:
            f.append("바닥 (zero-shot < 5%)")
    return f


def holm(ps):
    """{이름: p} → {이름: Holm 보정 p}"""
    items = sorted(ps.items(), key=lambda x: x[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def fmt_row(r, tasks):
    return f"| {r['name']} | {r['tag']} | " + " | ".join(str(r["by_task"][t]) for t in tasks) + f" | {r['success']}/{r['n']} | {r['rate']:.1f} ({r['cp_lo']:.1f}–{r['cp_hi']:.1f}) |"


def fmt_cmp(c):
    return (f"| {c['name']} | {c['diff_pp']:+.1f} | {c['ci_lo']:+.1f} ~ {c['ci_hi']:+.1f} | {c['only_a']} / {c['only_b']} | {c['mcnemar_p']:.3g} | "
            + " ".join(f"{v:+.0f}" for v in c["by_task_pp"].values()) + f" | {c.get('verdict', '')} |")


out = {"alpha_star": AS, "table3": None, "blocks": {}, "generated": datetime.datetime.now().strftime("%F %T")}
L3 = ["# [13] 확장 B (b13x) — 표 3: LIBERO-Goal 보고 task (t1 t3 t5 t7 × 초기 상태 0–49, 조건 v0, seed 7, 클라이언트 5개)", "",
      f"Spatial t0 시연 1쌍으로 만든 모델 그대로 (α* = {AS}, results/b13_alpha_choice.txt). 새로 고른 것 없음.", ""]
lang_all = {}
# ---- 표 3 ----
if all(exists(t) for _, t, _, _ in ROWS3):
    G = GOAL3
    rows = {k: row(t, nm, rb, G["tasks"], G["trials"]) for k, t, nm, rb in ROWS3}
    for r in rows.values():
        lang_all.update({("libero_goal", t): l for t, l in r["_lang"].items()})
    comps = {}
    for cid, nm, a, b in COMP3:
        c = paired(rows[a]["_s"], rows[b]["_s"], G["tasks"], G["trials"])
        c.update(name=nm, a=rows[a]["tag"], b=rows[b]["tag"], verdict=verdict(c) if cid != "a_vs_04" else "참고")
        comps[cid] = c
    fl = flags(rows)
    card = {"지지": "H1", "역효과": "H2", "효과 없음": "H2"}.get(comps["main"]["verdict"], "판단 불가")
    out["table3"] = {"rows": {k: {x: v for x, v in r.items() if not x.startswith("_")} for k, r in rows.items()}, "comparisons": comps, "flags": fl,
                     "suite_verdict": comps["main"]["verdict"], "card_hypothesis": card, "_rows": rows}
    L3 += ["| 방법 · 로봇 | 태그 | " + " | ".join(f"t{t} /50" for t in G["tasks"]) + " | 합계 | 평균 % (95% CI) |", "|---|---|" + "---|" * len(G["tasks"]) + "---|---|"]
    L3 += [fmt_row(r, G["tasks"]) for r in rows.values()]
    L3 += ["", "## 짝 비교 ((task_id, episode) 200쌍)", "",
           "| 비교 | 차이 %p | 짝 부트스트랩 95% CI | A만 성공 / B만 성공 | McNemar 정확 p | task별 차이 %p (t1 t3 t5 t7) | 판정 |", "|---|---|---|---|---|---|---|"]
    L3 += [fmt_cmp(c) for c in comps.values()]
    L3 += ["", "## 판정 (미리 정한 기준 그대로)", "", f"- 표시: {', '.join(fl) or '없음'}", f"- Goal 판정 (DART(α*) − zero-shot): **{comps['main']['verdict']}**",
           f"- 카드 가설: **{card}** (지지 = H1, 역효과·효과 없음 = H2, 판단 불가는 그대로)", ""]
    L3 += ["지시문: " + " · ".join(f"t{t} \"{rows['theta0']['_lang'][t]}\"" for t in G["tasks"]), ""]
else:
    L3 += ["(아직 없음: " + ", ".join(t for _, t, _, _ in ROWS3 if not exists(t)) + ")", ""]
(R / "b13x_table3.md").write_text("\n".join(L3))

# ---- 표 4 (블록) ----
L4 = ["# [13] 확장 C (b13x) — 표 4: 넓히기 (task 당 20회, 클라이언트 5개)", "",
      "| 블록 | suite · task | 행 | 합계 | 평균 % (95% CI) | 표시 |", "|---|---|---|---|---|---|"]
LC = ["", "| 블록 | DART(α*) − zero-shot %p | 짝 95% CI | A만 / B만 | McNemar p | Holm p | 판정 |", "|---|---|---|---|---|---|---|"]
holm_in = {}
if out["table3"]:
    holm_in["goal (표 3)"] = out["table3"]["comparisons"]["main"]["mcnemar_p"]
for key, suite, tasks, label in BLOCKS:
    tags = {"panda": (f"b13x_{key}_panda", "θ0 · Panda", "Panda"), "theta0": (f"b13x_{key}_theta0", "zero-shot θ0 · xArm7", "XArm7"),
            "dart": (f"b13x_{key}_dart", f"DART θ*(α*={AS}) · xArm7", "XArm7")}
    have = {k: v for k, v in tags.items() if exists(v[0])}
    if not have:
        continue
    rows = {k: row(t, nm, rb, tasks, TRIALS2) for k, (t, nm, rb) in have.items()}
    for r in rows.values():
        lang_all.update({(suite, t): l for t, l in r["_lang"].items()})
    fl = flags(rows)
    blk = {"suite": suite, "tasks": tasks, "label": label, "rows": {k: {x: v for x, v in r.items() if not x.startswith("_")} for k, r in rows.items()}, "flags": fl, "_rows": rows}
    if "dart" in rows and "theta0" in rows:
        c = paired(rows["dart"]["_s"], rows["theta0"]["_s"], tasks, TRIALS2)
        c.update(name="DART(α*) − zero-shot", verdict=verdict(c))
        blk["comparison"] = c
        if key in ("obj", "l10"):
            holm_in[label] = c["mcnemar_p"]
    out["blocks"][key] = blk
    for k, r in rows.items():
        L4.append(f"| {label} | {suite} t{','.join(map(str, tasks))} | {r['name']} ({r['tag']}) | {r['success']}/{r['n']} | {r['rate']:.1f} ({r['cp_lo']:.1f}–{r['cp_hi']:.1f}) | {', '.join(fl) if k == 'panda' else ''} |")
    if "panda" in rows and len(rows) == 1:
        L4.append(f"| {label} | | xArm7 태그 없음 | | | {'Panda < 70% → 건너뜀' if rows['panda']['rate'] < 70 else '실행 안 됨 (시간 등)'} |")
hp = holm(holm_in) if holm_in else {}
out["holm"] = {"inputs": holm_in, "adjusted": hp, "m": len(holm_in)}
for key, suite, tasks, label in BLOCKS:
    blk = out["blocks"].get(key)
    if blk and "comparison" in blk:
        c = blk["comparison"]
        hv = hp.get(label)
        LC.append(f"| {label} | {c['diff_pp']:+.1f} | {c['ci_lo']:+.1f} ~ {c['ci_hi']:+.1f} | {c['only_a']} / {c['only_b']} | {c['mcnemar_p']:.3g} | {'' if hv is None else f'{hv:.3g}'} | {c['verdict']} |")
if out["table3"]:
    c = out["table3"]["comparisons"]["main"]
    LC.append(f"| Goal 표 3 (참고, 50회) | {c['diff_pp']:+.1f} | {c['ci_lo']:+.1f} ~ {c['ci_hi']:+.1f} | {c['only_a']} / {c['only_b']} | {c['mcnemar_p']:.3g} | {hp.get('goal (표 3)', float('nan')):.3g} | {c['verdict']} |")
L4 += LC + ["", f"Holm 보정: Goal (표 3)·Object·LIBERO-10 중 있는 검정 {len(holm_in)}개 ({', '.join(holm_in) or '없음'}).", ""]
(R / "b13x_table4.md").write_text("\n".join(L4))

# ---- 표 5 (task 지도) ----
def klass(z, dd, dart, adapt=False):
    if adapt:
        return "적응 task"
    if z >= 90:
        return "원래 됨"
    if dd >= 20:
        return "DART 가 올림"
    if dd <= -20:
        return "DART 가 내림"
    if dart < 50:
        return "낮게 남음"
    return "비슷"


TM = []
def add(suite, t, n, pan, z, dart, lang, adapt=False):
    TM.append({"suite": suite, "task": t, "language": lang, "n": n, "panda": pan, "zero_shot": z, "dart": dart, "diff": dart - z, "class": klass(z, dart - z, dart, adapt)})


# Spatial: b13 결과를 읽어 채움
sp = {k: row(t, nm, rb, [1, 3, 5, 7], 50) for k, t, nm, rb in (("panda", "b13_panda", "", "Panda"), ("theta0", "b13_theta0", "", "XArm7"), ("dart", "b13_dart_main", "", "XArm7"))}
for t in (1, 3, 5, 7):
    add("libero_spatial", t, 50, 2 * sp["panda"]["by_task"][t], 2 * sp["theta0"]["by_task"][t], 2 * sp["dart"]["by_task"][t], sp["theta0"]["_lang"][t])
sc = {k: row(t, nm, "XArm7", [0, 2, 4, 6], 20) for k, t, nm in (("theta0", "b13_cal_theta0", ""), ("dart", f"b13_cal_a{AS}", ""))}
for t in (0, 2, 4, 6):
    add("libero_spatial", t, 20, None, 5 * sc["theta0"]["by_task"][t], 5 * sc["dart"]["by_task"][t], sc["theta0"]["_lang"][t], adapt=(t == 0))
if out["table3"]:
    rr = out["table3"]["_rows"]
    for t in GOAL3["tasks"]:
        add("libero_goal", t, 50, 2 * rr["panda"]["by_task"][t], 2 * rr["theta0"]["by_task"][t], 2 * rr["dart"]["by_task"][t], rr["theta0"]["_lang"][t])
for key, suite, tasks, label in BLOCKS:
    blk = out["blocks"].get(key)
    if not blk or "dart" not in blk["_rows"] or "theta0" not in blk["_rows"]:
        continue
    rr = blk["_rows"]
    for t in tasks:
        add(suite, t, 20, 5 * rr["panda"]["by_task"][t] if "panda" in rr else None, 5 * rr["theta0"]["by_task"][t], 5 * rr["dart"]["by_task"][t], rr["theta0"]["_lang"][t])
order = {"libero_spatial": 0, "libero_goal": 1, "libero_object": 2, "libero_10": 3}
TM.sort(key=lambda x: (order[x["suite"]], x["task"]))
out["taskmap"] = TM
LT = ["# [13] 확장 (b13x) — task 지도 (Spatial 에서 만든 모델 그대로; 성공률 %)", "",
      "구분 (설명용, 미리 고정): zero-shot ≥ 90% = 원래 됨 / 차이 ≥ +20%p = DART 가 올림 / 차이 ≤ −20%p = DART 가 내림 / 그 밖에서 DART < 50% = 낮게 남음 / 나머지 = 비슷. Spatial t0 = 적응 task.", "",
      "| suite | task | 지시문 | 횟수 | Panda | zero-shot | DART(α*) | 차이 %p | 구분 |", "|---|---|---|---|---|---|---|---|---|"]
for x in TM:
    pan = "" if x["panda"] is None else f"{x['panda']:.0f}"
    LT.append(f"| {x['suite']} | t{x['task']} | {x['language']} | {x['n']} | {pan} | {x['zero_shot']:.0f} | {x['dart']:.0f} | {x['diff']:+.0f} | {x['class']} |")
cnt = collections.Counter(x["class"] for x in TM)
LT += ["", "구분별 task 수: " + ", ".join(f"{k} {v}" for k, v in cnt.items()), "",
       "낮게 남음 · DART 가 내림 (지시문):", ""] + [f"- {x['suite']} t{x['task']} ({x['class']}; zero-shot {x['zero_shot']:.0f}% → DART {x['dart']:.0f}%): {x['language']}" for x in TM if x["class"] in ("낮게 남음", "DART 가 내림")] + [""]
(R / "b13x_taskmap.md").write_text("\n".join(LT))

# ---- json ----
if out["table3"]:
    out["table3"].pop("_rows")
for blk in out["blocks"].values():
    blk.pop("_rows", None)
(R / "b13x_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
if out["table3"]:
    c = out["table3"]["comparisons"]["main"]
    rws = out["table3"]["rows"]
    print(f"TABLE3 Panda {rws['panda']['rate']:.1f}% · zero-shot {rws['theta0']['rate']:.1f}% · DART(α*) {rws['dart']['rate']:.1f}% · DART(0.4) {rws['dart04']['rate']:.1f}% | "
          f"DART(α*) − zero-shot {c['diff_pp']:+.1f}%p [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}] p={c['mcnemar_p']:.3g} → {c['verdict']} ({out['table3']['card_hypothesis']}) | {', '.join(out['table3']['flags'])}")
for key, blk in out["blocks"].items():
    s = " · ".join(f"{k} {r['rate']:.1f}%" for k, r in blk["rows"].items())
    c = blk.get("comparison")
    print(f"BLOCK {key} ({blk['suite']}): {s}" + (f" | 차이 {c['diff_pp']:+.1f}%p [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}] p={c['mcnemar_p']:.3g} → {c['verdict']}" if c else "") + f" | {', '.join(blk['flags'])}")
