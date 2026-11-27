"""[13-후속1] b13f1 집계 (결과만 읽음, 새 실행 없음).  /usr/bin/python3 ~/hayeon/dart_xarm7/b13f1_summary.py

행 5개 (태그는 results/b13f1_rows.txt): zero-shot, DART_t0, DART_t2, DART_t4, DART_t6. 보고 task t1 t3 t5 t7 × 초기 상태 0–49 (행마다 200행).
- 행마다 200행·errors 0·중복 없음·집합이 정확히 t1 t3 t5 t7 × 0–49 인지 assert. <태그>_r2 가 있으면 그것. load·cp·paired·verdict 는 b13_summary.py 와 같음.
- 행별: task 성공/50, 합계/200, Clopper–Pearson 95% CI.
- ① DART_tK − zero-shot (K = 0 2 4 6): 차이 %p, task 층화 짝 부트스트랩 95% CI (각 task 안에서 50쌍 복원추출, 1만 번, 비교마다
  np.random.default_rng(0), 백분위 2.5·97.5), McNemar 정확 검정 양측 p, [13] 기준 판정 (지지 = +5%p 이상이고 CI 하한 > 0).
- ② DART_tK − DART_t0 (K = 2 4 6): 같은 방식 + McNemar p 의 Holm 보정 (3개). 판정 규칙 없음 (숫자만).
- 네 모델 묶음 (DART_t0 t2 t4 t6): 성공률 평균, 최고−최저 %p, Cochran Q (200쌍 × 4조건, 자유도 3).
- 판정 (프롬프트 STOP2, 미리 정한 기준 그대로): 둔감 H1 = 네 모델 모두 ① 지지이고 최고−최저 < 14%p / 민감 H2 = 최고−최저 ≥ 14%p / 그 밖 = 판단 불가.
- 기록용: 모듈별 ‖δ_tK‖/‖δ_t0‖·cos(δ_t0, δ_tK) (results/b13f1_compare_t<K>.txt), 쓴 시연 번호 (results/b13f1_demos.txt).
출력: results/b13f1_table.md, results/b13f1_summary.json
"""
import collections
import datetime
import json
import math
import pathlib
import re

import numpy as np
from scipy.stats import binomtest, chi2

R = pathlib.Path.home() / "hayeon/dart_xarm7/results"
TASKS = [1, 3, 5, 7]
EPS = range(50)
N = len(TASKS) * len(EPS)
B = 10000
KS = [0, 2, 4, 6]

rows_map = dict(l.split("=", 1) for l in (R / "b13f1_rows.txt").read_text().splitlines() if "=" in l and not l.startswith("#"))
ORDER = [("zero_shot", "zero-shot θ0 · xArm7")] + [(f"dart_t{k}", f"DART 적응 t{k} (α=0.4) · xArm7") for k in KS]


def load(tag, robot="XArm7"):  # b13_summary.py 와 같음
    used = f"{tag}_r2" if (R / f"{tag}_r2" / "summary.txt").exists() else tag
    rows = [json.loads(l) for f in sorted((R / used).glob("client*.jsonl")) for l in open(f) if l.strip()]
    keys = collections.Counter((x["task_id"], x["episode"]) for x in rows)
    assert len(rows) == N, f"{used}: {len(rows)}행 (기대 {N})"
    assert not any(x.get("error") for x in rows), f"{used}: errors {sum(1 for x in rows if x.get('error'))}"
    assert max(keys.values()) == 1, f"{used}: (task_id, episode) 중복"
    assert set(keys) == {(t, e) for t in TASKS for e in EPS}, f"{used}: (task_id, episode) 집합이 t1 t3 t5 t7 × 0–49 가 아님"
    assert {x["robot"] for x in rows} == {robot}, f"{used}: robot {sorted({x['robot'] for x in rows})} (기대 {robot})"
    return used, {(x["task_id"], x["episode"]): int(x["success"]) for x in rows}


def cp(k, n):  # b13_summary.py 와 같음
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return 100 * ci.low, 100 * ci.high


def paired(a, b):  # b13_summary.py 와 같음
    assert set(a) == set(b)
    d = {t: np.array([a[(t, e)] - b[(t, e)] for e in EPS]) for t in TASKS}
    rng = np.random.default_rng(0)
    boot = np.zeros(B)
    for t in TASKS:
        boot += d[t][rng.integers(0, len(EPS), size=(B, len(EPS)))].sum(axis=1)
    lo, hi = np.percentile(100 * boot / N, [2.5, 97.5])
    nb = sum(1 for k in a if a[k] == 1 and b[k] == 0)  # A 만 성공
    nc = sum(1 for k in a if a[k] == 0 and b[k] == 1)  # B 만 성공
    p = binomtest(nb, nb + nc, 0.5).pvalue if nb + nc else 1.0
    return {"diff_pp": 100 * sum(v.sum() for v in d.values()) / N, "ci_lo": float(lo), "ci_hi": float(hi),
            "only_a": nb, "only_b": nc, "mcnemar_p": float(p),
            "by_task_pp": {f"t{t}": 100 * float(d[t].mean()) for t in TASKS}}


def verdict(c):  # b13_summary.py 와 같음
    if c["diff_pp"] >= 5 and c["ci_lo"] > 0:
        return "지지"
    if c["diff_pp"] <= -5 and c["ci_hi"] < 0:
        return "역효과"
    if abs(c["diff_pp"]) < 1.5:
        return "효과 없음"
    return "판단 불가"


def holm(ps):  # Holm 단계 하향 보정 (단조 보장)
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: ps[j])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def cochran_q(mat):  # mat: 쌍 × 조건 (0/1). Q = (k−1)[k ΣC² − T²] / [k T − ΣR²], 자유도 k−1
    mat = np.asarray(mat, dtype=float)
    k, C, Rw, T = mat.shape[1], mat.sum(0), mat.sum(1), mat.sum()
    den = k * T - (Rw ** 2).sum()
    q = (k - 1) * (k * (C ** 2).sum() - T ** 2) / den if den > 0 else 0.0
    return float(q), float(chi2.sf(q, k - 1)) if den > 0 else 1.0


def modules(path):  # compare_merge.py 출력 (A = δ_t0, B = δ_tK) → 모듈별 비·cos + 전체 (run_a0al.sh summ 과 같은 합산)
    out, a2, b2, ab = {}, 0.0, 0.0, 0.0
    if not path.exists():
        return None
    for l in path.read_text().splitlines():
        m = re.match(r"\s+(vision|vlm|expert)\s+([\d.]+) \| ([\d.]+) \| ([-\d.]+) \| ([\d.eE+-]+) \|", l)
        if m:
            r, c, na = float(m.group(3)), float(m.group(4)), float(m.group(5))
            nb = r * na; a2 += na * na; b2 += nb * nb; ab += c * na * nb
            out[m.group(1)] = {"ratio": r, "cos": c}
    if len(out) == 3:
        out["all"] = {"ratio": math.sqrt(b2 / a2), "cos": ab / math.sqrt(a2 * b2)}
    return out


res = {"rows": {}, "c1": {}, "c2": {}, "rows_map": rows_map}
S = {}
for key, name in ORDER:
    used, s = load(rows_map[key])
    S[key] = s
    by = {f"t{t}": sum(s[(t, e)] for e in EPS) for t in TASKS}
    k = sum(by.values()); lo, hi = cp(k, N)
    res["rows"][key] = {"tag": used, "name": name, "by_task": by, "success": k, "rate": 100 * k / N, "cp_lo": lo, "cp_hi": hi}
for k in KS:
    c = paired(S[f"dart_t{k}"], S["zero_shot"]); c["verdict"] = verdict(c)
    res["c1"][f"t{k}"] = c
for k in KS[1:]:
    res["c2"][f"t{k}"] = paired(S[f"dart_t{k}"], S["dart_t0"])
for k, p in zip(KS[1:], holm([res["c2"][f"t{k}"]["mcnemar_p"] for k in KS[1:]])):
    res["c2"][f"t{k}"]["holm_p"] = p
rates = [res["rows"][f"dart_t{k}"]["rate"] for k in KS]
q, qp = cochran_q([[S[f"dart_t{k}"][(t, e)] for k in KS] for t in TASKS for e in EPS])
rng_pp = max(rates) - min(rates)
all_sup = all(res["c1"][f"t{k}"]["verdict"] == "지지" for k in KS)
judg = "둔감 (H1)" if all_sup and rng_pp < 14 else "민감 (H2)" if rng_pp >= 14 else "판단 불가"
res["bundle"] = {"mean_rate": float(np.mean(rates)), "range_pp": rng_pp, "best": f"t{KS[int(np.argmax(rates))]}",
                 "worst": f"t{KS[int(np.argmin(rates))]}", "cochran_q": q, "cochran_p": qp, "all_c1_supported": all_sup, "judgment": judg}
res["modules"] = {f"t{k}": modules(R / f"b13f1_compare_t{k}.txt") for k in KS[1:]}
res["demos"] = (R / "b13f1_demos.txt").read_text() if (R / "b13f1_demos.txt").exists() else ""
res["method"] = {"bootstrap": f"task 층화 짝 부트스트랩 (각 task 안에서 50쌍 복원추출), {B}회, 비교마다 default_rng(0), 백분위 2.5·97.5",
                 "mcnemar": "엇갈린 쌍 이항 검정 (p=0.5) 양측 정확", "holm": "② 의 McNemar p 3개에 Holm", "cochran": "200쌍 × 4조건 (t0 t2 t4 t6), 자유도 3",
                 "ci_rate": "Clopper–Pearson 95%", "generated": datetime.datetime.now().strftime("%F %T")}

f1 = lambda v: f"{v:.1f}"
sg = lambda v: f"{v:+.1f}"
pf = lambda p: f"{p:.2g}"
L = ["# [13-후속1] b13f1 — 적응 task 바꾸기 (보고 task t1 t3 t5 t7 × 초기 상태 0–49, α=0.4, 조건 v0, seed 7)", "",
     "| 행 | 태그 | t1 /50 | t3 /50 | t5 /50 | t7 /50 | 합계 /200 | 평균 % (95% CI) |", "|---|---|---|---|---|---|---|---|"]
for key, _ in ORDER:
    r = res["rows"][key]
    L.append(f"| {r['name']} | {r['tag']} | " + " | ".join(str(r["by_task"][f"t{t}"]) for t in TASKS) + f" | {r['success']} | {f1(r['rate'])} ({f1(r['cp_lo'])}–{f1(r['cp_hi'])}) |")
L += ["", "## ① DART_tK − zero-shot (200쌍)", "", "| 적응 task | 차이 %p | 짝 95% CI | A만 / B만 | McNemar p | task별 (t1 t3 t5 t7) | 판정 |", "|---|---|---|---|---|---|---|"]
for k in KS:
    c = res["c1"][f"t{k}"]
    L.append(f"| t{k} | {sg(c['diff_pp'])} | {sg(c['ci_lo'])} ~ {sg(c['ci_hi'])} | {c['only_a']} / {c['only_b']} | {pf(c['mcnemar_p'])} | "
             + " ".join(f"{v:+.0f}" for v in c["by_task_pp"].values()) + f" | {c['verdict']} |")
L += ["", "## ② DART_tK − DART_t0 (200쌍, Holm 보정)", "", "| 적응 task | 차이 %p | 짝 95% CI | A만 / B만 | McNemar p | Holm p | task별 (t1 t3 t5 t7) |", "|---|---|---|---|---|---|---|"]
for k in KS[1:]:
    c = res["c2"][f"t{k}"]
    L.append(f"| t{k} | {sg(c['diff_pp'])} | {sg(c['ci_lo'])} ~ {sg(c['ci_hi'])} | {c['only_a']} / {c['only_b']} | {pf(c['mcnemar_p'])} | {pf(c['holm_p'])} | "
             + " ".join(f"{v:+.0f}" for v in c["by_task_pp"].values()) + " |")
b = res["bundle"]
L += ["", "## 네 모델 묶음 (DART_t0 t2 t4 t6)", "",
      f"- 성공률 평균 {f1(b['mean_rate'])}% · 최고−최저 {f1(b['range_pp'])}%p (최고 {b['best']}, 최저 {b['worst']}) · Cochran Q = {b['cochran_q']:.2f}, p = {pf(b['cochran_p'])} (자유도 3)", "",
      "## 모듈별 δ 비교 (A = δ_t0, B = δ_tK, 둘 다 α=0.4; 기록용)", "", "| 적응 task | 전체 ‖δ_tK‖/‖δ_t0‖ · cos | vision | VLM | expert |", "|---|---|---|---|---|"]
for k in KS[1:]:
    m = res["modules"][f"t{k}"]
    if m and "all" in m:
        L.append(f"| t{k} | {m['all']['ratio']:.3f} · {m['all']['cos']:.3f} | " + " | ".join(f"{m[x]['ratio']:.3f} · {m[x]['cos']:.3f}" for x in ("vision", "vlm", "expert")) + " |")
    else:
        L.append(f"| t{k} | (비교 파일 없음) | | | |")
J = [f"판정: {judg} — 둔감 H1 = 네 모델 모두 ① 지지 ({'예' if all_sup else '아니오'}) 이고 최고−최저 < 14%p / 민감 H2 = 최고−최저 ≥ 14%p",
     f"범위: 최고−최저 {f1(b['range_pp'])}%p (t0 {f1(rates[0])} · t2 {f1(rates[1])} · t4 {f1(rates[2])} · t6 {f1(rates[3])}%), 평균 {f1(b['mean_rate'])}%",
     f"Cochran Q {b['cochran_q']:.2f}, p {pf(b['cochran_p'])}"]
L += ["", "## 판정 (미리 정한 기준 그대로)", ""] + [f"- {j}" for j in J]
if res["demos"]:
    L += ["", "## 쓴 시연 (STOP1 규칙)", "", "```", res["demos"].strip(), "```"]
L += ["", f"방법: {res['method']['bootstrap']} · McNemar {res['method']['mcnemar']} · {res['method']['holm']} · Cochran Q {res['method']['cochran']} · 평균 CI {res['method']['ci_rate']}.", ""]
(R / "b13f1_table.md").write_text("\n".join(L))
(R / "b13f1_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
print("\n".join(L[:len(ORDER) + 4]))
print("\n".join(J))
