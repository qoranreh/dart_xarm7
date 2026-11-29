"""[12] DART + ECG 2단계 (b12g) — 단위 시험·보고 task AUC·후보 고르기·최종 표. 판정 기준과 고르는 규칙은 프롬프트 값으로 고정.

  unit   : STOP1-A (로봇 없음). 1 기본값 동등 (수정 전 serve_ecg.py vs --t-max 1.0, w=2) · 2 걸음 수 (low 5 / all 10) · 3 w=0 (all = low)
           · 4 손잡이 확인 (후보 6개 vs w=0: 묶음 변화, 상한 비율, 분류기 점수) + 후보 조정 규칙 → results/b12g_unit.json (candidates)
  auc    : 최종 분류기 (다시 학습하지 않음) 를 보고 task 대조군 묶음에 적용. ecg_auc.py 와 같은 공통 구간·ε·부트스트랩 → results/b12g_rep_auc.json
  select : 보정 task 후보 표 + 고르기 (성공 수 최대, 동률이면 low 먼저, 그다음 작은 w) → results/b12g_cal_table.md, b12g_select.json
  final  : 보고 task w=0 vs 고른 후보 — 짝 (task, 초기 상태, 반복), task 층화 (task, 초기 상태) 부트스트랩 10,000번 (default_rng(0)), McNemar exact
           → results/b12g_table.md, b12g_summary.json

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/b12g_summary.py <unit|auc|select|final> ...   (러너 run_b12g.sh 가 부른다)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import sys

import numpy as np

H = pathlib.Path(__file__).resolve().parent
RES = H / "results"
CLF = RES / "b12_clf_final.npz"
NB = 10_000
FORMS = {"all": 1.0, "low": 0.5}


# ---------------------------------------------------------------- 공통
def pick(tag, res=RES):
    """무효 재실행 규칙: <태그>_r2 가 있으면 그쪽이 유효."""
    return f"{tag}_r2" if (pathlib.Path(res) / f"{tag}_r2" / "summary.txt").exists() else tag


def rows(tag, res=RES):
    r = [json.loads(l) for f in sorted(glob.glob(f"{res}/{tag}/client*.jsonl")) for l in open(f) if l.strip()]
    assert r and not any(x.get("error") for x in r), f"{tag}: 행 없음 또는 error"
    return {(x["task_id"], x["episode"]): bool(x["success"]) for x in r}


def by_task(d):
    out = {}
    for (t, _), s in d.items():
        out[t] = out.get(t, 0) + int(s)
    return dict(sorted(out.items()))


def paired(w0: list[dict], sel: list[dict], nb=NB, seed=0):
    """짝 = (task, 초기 상태, 반복). 부트스트랩 단위 = (task, 초기 상태), task 안에서 복원추출. → 차이 (%p), CI, task 별, b·c"""
    keys = sorted(w0[0])
    assert all(sorted(x) == keys for x in w0 + sel), "짝이 맞지 않음"
    tasks = sorted({t for t, _ in keys})
    rng, n = np.random.default_rng(seed), len(keys) * len(w0)
    tot, per, b, c = np.zeros(nb), {}, 0, 0
    for t in tasks:
        inits = sorted(e for tt, e in keys if tt == t)
        d = np.array([sum(int(s[(t, e)]) - int(w[(t, e)]) for w, s in zip(w0, sel)) for e in inits], float)
        b += sum((not w[(t, e)]) and s[(t, e)] for w, s in zip(w0, sel) for e in inits)
        c += sum(w[(t, e)] and (not s[(t, e)]) for w, s in zip(w0, sel) for e in inits)
        bs = d[rng.integers(0, len(inits), (nb, len(inits)))].sum(1)
        tot += bs
        m = len(inits) * len(w0)
        per[t] = {"diff_pp": 100 * d.sum() / m, "ci_pp": [float(x) for x in np.percentile(100 * bs / m, [2.5, 97.5])],
                  "w0": sum(int(w[(t, e)]) for w in w0 for e in inits), "sel": sum(int(s[(t, e)]) for s in sel for e in inits), "n": m}
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c)) if b + c else 1.0
    return {"n_pairs": n, "w0": sum(v["w0"] for v in per.values()), "sel": sum(v["sel"] for v in per.values()),
            "diff_pp": 100 * sum(v["sel"] - v["w0"] for v in per.values()) / n, "ci_pp": [float(x) for x in np.percentile(100 * tot / n, [2.5, 97.5])],
            "mcnemar_b_w0fail_selok": int(b), "mcnemar_c_w0ok_selfail": int(c), "mcnemar_p": p, "by_task": per}


def rot_frac(tag, res=RES):
    with np.load(pathlib.Path(res) / tag / "chunks.npz") as z:
        return float(np.mean(np.abs(z["actions_norm"][..., 3:6]) > 1.0))


def pp(x):
    return f"{x:+.1f}"


# ---------------------------------------------------------------- unit (STOP1-A)
def unit(a):
    import importlib.util

    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(H))
    import ecg_clf
    from openpi.models import model as _model
    from openpi.policies import policy_config as _policy_config
    from openpi.shared import nnx_utils
    from openpi.training import config as _config

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    old, new = load(a.old, "serve_ecg_old"), load(H / "serve_ecg.py", "serve_ecg_new")
    pol = _policy_config.create_trained_policy(_config.get_config("pi05_libero"), a.dir)
    model, M = pol._model, type(pol._model)
    rs = np.random.default_rng(0)  # 1단계 STOP1 과 같은 관측 (첫 번째) 과 noise 10개
    obs = [{"observation/image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8), "observation/wrist_image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": rs.uniform(-0.5, 0.5, 8).astype(np.float32),
            "prompt": "pick up the black bowl between the plate and the ramekin and place it on the plate"} for _ in range(3)]
    x = pol._input_transform(jax.tree.map(lambda v: v, obs[0]))
    O = _model.Observation.from_dict(jax.tree.map(lambda v: jnp.asarray(v)[np.newaxis, ...], x))
    NZ = [jnp.asarray(np.random.default_rng(100 + i).standard_normal((1, 10, 32)).astype(np.float32)) for i in range(10)]
    clf_np = ecg_clf.load_npz(CLF)
    clf, key, f32 = jax.tree.map(jnp.asarray, clf_np), jax.random.key(0), jnp.float32
    M.sample_actions_ecg = old.sample_actions_ecg
    f_old = nnx_utils.module_jit(model.sample_actions_ecg)
    M.sample_actions_ecg, M.sample_actions_ecg_diag = new.sample_actions_ecg, new.sample_actions_ecg_diag
    f_new, f_diag = nnx_utils.module_jit(model.sample_actions_ecg), nnx_utils.module_jit(model.sample_actions_ecg_diag)
    mx = lambda p, q: float(np.max(np.abs(np.asarray(p, np.float64) - np.asarray(q, np.float64))))
    run = lambda nz, w, tm: np.asarray(f_new(key, O, noise=nz, clf=clf, w=f32(w), t_max=f32(tm)))
    R = {"dir": a.dir, "old": str(a.old), "clf": str(CLF), "job": os.environ.get("PBS_JOBID", "")}
    # 1. 기본값 동등
    R["a1_max_diff"] = max(mx(f_old(key, O, noise=nz, clf=clf, w=f32(2.0)), run(nz, 2.0, 1.0)) for nz in NZ)
    R["a1_pass"] = R["a1_max_diff"] == 0.0
    # 2. 걸음 수 (w=2): δv 가 0 이 아닌 걸음
    steps = {}
    for form, tm in FORMS.items():
        nzsteps = [np.flatnonzero(np.asarray(f_diag(key, O, noise=nz, clf=clf, w=f32(2.0), t_max=f32(tm))[1])[:, 1] > 0).tolist() for nz in NZ]
        steps[form] = nzsteps
    R["a2_steps_all"], R["a2_steps_low"] = sorted({tuple(s) for s in steps["all"]}), sorted({tuple(s) for s in steps["low"]})
    R["a2_times_low"] = [round(1.0 - 0.1 * k, 1) for k in steps["low"][0]]
    R["a2_pass"] = all(s == list(range(10)) for s in steps["all"]) and all(s == [5, 6, 7, 8, 9] for s in steps["low"])
    # 3. w=0: all = low
    base = {form: [run(nz, 0.0, tm) for nz in NZ] for form, tm in FORMS.items()}
    R["a3_max_diff"] = max(mx(p, q) for p, q in zip(base["all"], base["low"]))
    R["a3_pass"] = R["a3_max_diff"] == 0.0
    # 4. 손잡이 확인
    eps = np.random.default_rng(12).standard_normal((10, 7)).astype(np.float32)  # ecg_auc.py 와 같은 시드, 묶음 하나에 ε 하나
    score = lambda ch: float(ecg_clf.apply(clf, jnp.asarray(0.9 * ch[None] + 0.1 * eps[None]), jnp.full((1,), 0.1, jnp.float32))[0])

    def probe(form, w):
        tm, d, cap, capg, hi, ds = FORMS[form], [], [], [], 0, []
        for nz, b in zip(NZ, base[form]):
            x0, dg = f_diag(key, O, noise=nz, clf=clf, w=f32(w), t_max=f32(tm))
            g, dg = np.asarray(x0)[0, :, :7], np.asarray(dg)
            d.append(mx(g, b[0, :, :7]))
            on = dg[:, 1] > 0
            cap.append(float(dg[:, 2].mean()))
            capg.append(float(dg[on, 2].mean()) if on.any() else 0.0)
            sg, s0 = score(g), score(b[0, :, :7])
            hi += sg > s0
            ds.append(sg - s0)
        return {"form": form, "t_max": tm, "w": w, "median_max_abs_delta": float(np.median(d)), "max_abs_delta_min_max": [float(min(d)), float(max(d))],
                "capped_frac_of_10_steps": float(np.mean(cap)), "capped_frac_of_guided_steps": float(np.mean(capg)),
                "score_higher_count": int(hi), "score_diff_median": float(np.median(ds))}

    table, cands, notes = [], [], []
    for form in FORMS:
        ws = [1, 2, 4]
        pr = {w: probe(form, w) for w in ws}
        table += pr.values()
        if pr[4]["median_max_abs_delta"] < 0.01:  # 규칙: w=4 조차 묶음이 거의 안 바뀌면 후보를 {4, 16, 64} 로
            notes.append(f"{form}: w=4 묶음 변화 중앙값 {pr[4]['median_max_abs_delta']:.4f} < 0.01 → 후보 w 를 4, 16, 64 로 바꿈")
            ws = [4, 16, 64]
            for w in (16, 64):
                pr[w] = probe(form, w)
                table.append(pr[w])
        for w in ws:
            if pr[w]["median_max_abs_delta"] < 0.01:
                notes.append(f"{form} w={w}: 묶음 변화 중앙값 {pr[w]['median_max_abs_delta']:.4f} < 0.01 → 돌리지 않음")
            else:
                cands.append({"form": form, "t_max": FORMS[form], "w": w, "tag": f"b12g_cal_{form}_w{w}"})
        if form == "all":
            R["a4_all_largest_w"], R["a4_all_largest_w_score_higher"] = ws[-1], pr[ws[-1]]["score_higher_count"]
    R["a4_table"], R["a4_notes"], R["candidates"] = table, notes, cands
    R["a4_score_pass"] = R["a4_all_largest_w_score_higher"] >= 7
    R["pass_all"] = bool(R["a1_pass"] and R["a2_pass"] and R["a3_pass"] and R["a4_score_pass"] and cands)
    json.dump(R, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"UNIT 1 기본값 동등 max|Δ|={R['a1_max_diff']:.3g} ({'통과' if R['a1_pass'] else '미달'}) · 2 걸음 수 all {len(steps['all'][0])} / low {len(steps['low'][0])} "
          f"(time {R['a2_times_low']}) ({'통과' if R['a2_pass'] else '미달'}) · 3 w=0 all=low {R['a3_max_diff']:.3g} ({'통과' if R['a3_pass'] else '미달'}) · "
          f"4 식 all w={R['a4_all_largest_w']} 점수↑ {R['a4_all_largest_w_score_higher']}/10 ({'통과' if R['a4_score_pass'] else '미달'})")
    for r in table:
        print(f"UNIT4 {r['form']:3s} w={r['w']:<3} 묶음 변화 중앙값 {r['median_max_abs_delta']:.4f} · 상한 {100 * r['capped_frac_of_10_steps']:.0f}% (가이던스 걸음 중 "
              f"{100 * r['capped_frac_of_guided_steps']:.0f}%) · 점수↑ {r['score_higher_count']}/10 (중앙값 Δℓ {r['score_diff_median']:+.3f})")
    for n in notes:
        print("UNIT4 규칙:", n)
    print("CANDS " + " ".join(c["tag"] for c in cands))
    print("U_OK" if R["pass_all"] else "U_FAIL")


# ---------------------------------------------------------------- auc (STOP1-B)
def auc(a):
    import jax

    sys.path.insert(0, str(H))
    import ecg_auc as A
    import ecg_clf as C

    tags = [pick(t, a.results) for t in a.tags]
    d = C.load_tags(tags, a.results)
    p, n = C.load_npz(CLF), len(d["X"])
    eps = np.random.default_rng(A.EPS_SEED).standard_normal((n, C.H, C.ADIM)).astype(np.float32)
    f = jax.jit(C.apply)
    S = {t: np.asarray(f(p, (1.0 - t) * d["X"] + t * eps, np.full(n, t, np.float32)), np.float32) for t in (0.1, 0.5)}
    tasks, elig = sorted(set(d["ep_task"].tolist())), C.eligible_tasks(d)
    cgroup, T, common = d["group"][d["ep"]], {}, np.zeros(n, bool)
    for k in tasks:
        e = d["ep_task"] == k
        s, st = d["ep_success"][e], d["ep_steps"][e]
        med = float(np.median(st[s])) if s.any() else float("nan")
        T[k] = {"success_eps": int(s.sum()), "fail_eps": int((~s).sum()), "median_success_steps": med, "eligible": k in elig}
        common |= (d["task"] == k) & (d["t_call"] < med)
    rng = np.random.default_rng(A.BOOT_SEED)
    groups = {k: sorted(set(d["group"][d["ep_task"] == k].tolist())) for k in tasks}
    mults = {k: [A.boot_mult(len(groups[k]), rng) for _ in range(A.NBOOT)] for k in tasks}

    def per_task(score, mask):
        out, boots = {}, {}
        for k in tasks:
            m = mask & (d["task"] == k)
            U = A.Auc(score[m], d["success"][m], cgroup[m], groups[k])
            b = np.array([U.value(x) for x in mults[k]])
            boots[k] = b
            ci = [float(x) for x in np.nanpercentile(b, [2.5, 97.5])] if np.isfinite(b).any() else [float("nan")] * 2
            out[k] = {"auc": U.value(), "ci": ci, "n_pos": U.n[0], "n_neg": U.n[1]}
        if not elig:
            return out, {"auc": float("nan"), "ci": [float("nan")] * 2}
        mb = np.nanmean(np.stack([boots[k] for k in elig]), axis=0)
        return out, {"auc": float(np.nanmean([out[k]["auc"] for k in elig])), "ci": [float(x) for x in np.nanpercentile(mb, [2.5, 97.5])]}

    R = {"tags": tags, "clf": str(CLF), "tasks": T, "eligible_tasks": elig, "n_boot": A.NBOOT, "chunks": n, "job": os.environ.get("PBS_JOBID", "")}
    for t in (0.1, 0.5):
        R[f"common_t{t}"] = dict(zip(("by_task", "mean"), per_task(S[t], common)))
    R["all_t0.1"] = dict(zip(("by_task", "mean"), per_task(S[0.1], np.ones(n, bool))))
    m = R["common_t0.1"]["mean"]
    R["pass"] = bool(elig) and m["ci"][0] > 0.50
    json.dump(R, open(a.out, "w"), indent=1, ensure_ascii=False, default=lambda o: None)
    cell = lambda r: f"{r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]" if np.isfinite(r["auc"]) else "–"
    print(f"REP_AUC 보고 task AUC (공통 구간, t=0.1, 판정 대상 {elig} 평균) = {cell(m)} | t=0.5 {cell(R['common_t0.5']['mean'])} | "
          + " ".join(f"t{k}:{cell(R['common_t0.1']['by_task'][k])}({T[k]['success_eps']}S/{T[k]['fail_eps']}F)" for k in tasks))
    print("AUC_OK" if R["pass"] else "AUC_FAIL")


# ---------------------------------------------------------------- select (보정 task)
def select(a):
    res = a.results
    cands = a.cands or [f"{c['form']}:{c['w']}:{c['tag']}" for c in json.load(open(pathlib.Path(res) / "b12g_unit.json"))["candidates"]]
    w0tag = pick(a.w0, res)
    w0 = rows(w0tag, res)
    t26 = lambda d: sum(v for k, v in by_task(d).items() if k in (2, 6))
    T = [{"tag": w0tag, "form": "–", "w": 0, "n": len(w0), "success": sum(w0.values()), "by_task": by_task(w0), "t2_t6": t26(w0), "rot_gt1": rot_frac(w0tag, res)}]
    for c in cands:
        form, w, tag = c.split(":")
        tag = pick(tag, res)
        r = rows(tag, res)
        pr = paired([w0], [r])
        T.append({"tag": tag, "form": form, "w": float(w), "t_max": FORMS[form], "n": len(r), "success": sum(r.values()), "by_task": by_task(r), "t2_t6": t26(r),
                  "diff_pp": pr["diff_pp"], "ci_pp": pr["ci_pp"], "rot_gt1": rot_frac(tag, res)})
    # 고르는 규칙: 성공 수 최대, 동률이면 low 가 먼저, 그다음 작은 w
    best = sorted(T[1:], key=lambda x: (-x["success"], 0 if x["form"] == "low" else 1, x["w"]))[0]
    ok = best["success"] >= T[0]["success"] and best["t2_t6"] >= T[0]["t2_t6"] - 5
    out = {"w0": T[0], "candidates": T[1:], "selected": best, "auto_pass": bool(ok),
           "rule": "성공 수 최대, 동률이면 low 먼저, 그다음 작은 w / 통과: 고른 후보 ≥ w=0 이고 t2+t6 가 w=0 보다 5 넘게 낮지 않음"}
    json.dump(out, open(pathlib.Path(res) / f"{a.prefix}_select.json", "w"), indent=1, ensure_ascii=False)
    tasks = sorted(T[0]["by_task"])
    L = ["# [12] 2단계 — 보정 task 후보 표 (t0 t2 t4 t6 × 초기 상태 0–49, --seed 0)", "",
         "| 태그 | 식 | w | 성공 /200 | " + " | ".join(f"t{k} /50" for k in tasks) + " | w=0 과의 짝 차이 [95% CI] | 회전 \\|ã\\|>1 |", "|---|---|---|---|" + "---|" * len(tasks) + "---|---|"]
    for x in T:
        L.append(f"| `{x['tag']}`{' **← 고름**' if x is best else ''} | {x['form']} | {x['w']:g} | {x['success']} | " + " | ".join(str(x["by_task"].get(k, 0)) for k in tasks)
                 + " | " + (f"{pp(x['diff_pp'])}%p [{pp(x['ci_pp'][0])}, {pp(x['ci_pp'][1])}]" if "diff_pp" in x else "–") + f" | {100 * x['rot_gt1']:.2f}% |")
    L += ["", f"고른 후보: **{best['form']}, w={best['w']:g}** (`{best['tag']}`, {best['success']}/200; w=0 은 {T[0]['success']}/200). 자동 통과: {'예' if ok else '아니오'} "
          f"(t2+t6: 고른 후보 {best['t2_t6']} / w=0 {T[0]['t2_t6']}).", "",
          "주의: 분류기는 이 task 와 초기 상태로 학습했으므로 여기서의 이득은 보고 task 보다 크게 나온다. 여섯 후보 중 최고를 골랐으므로 고른 후보의 이득은 부풀려진 값이다.", ""]
    (pathlib.Path(res) / f"{a.prefix}_cal_table.md").write_text("\n".join(L))
    print("\n".join(L[2:4 + len(T)]))
    print(f"SELECTED form={best['form']} w={best['w']:g} t_max={best['t_max']} tag={best['tag']} success={best['success']} w0={T[0]['success']}")
    print("SEL_OK" if ok else "SEL_FAIL")


# ---------------------------------------------------------------- final (STOP2)
def final(a):
    res = pathlib.Path(a.results)
    w0t, selt = [pick(t, res) for t in a.w0], [pick(t, res) for t in a.sel]
    P = paired([rows(t, res) for t in w0t], [rows(t, res) for t in selt])
    lo, hi = P["ci_pp"]
    verdict = "효과 있음 (H1)" if lo > 0 else "해로움" if hi < 0 else "효과 확인 못 함 (H2)"
    sel = json.load(open(res / f"{a.prefix}_select.json")) if (res / f"{a.prefix}_select.json").exists() else None
    aucj = json.load(open(res / f"{a.prefix}_rep_auc.json")) if (res / f"{a.prefix}_rep_auc.json").exists() else None
    out = {"w0_tags": w0t, "sel_tags": selt, "paired": P, "verdict": verdict, "n_boot": NB, "reference_b13_zero_shot": "100/200 (50.0%)",
           "reference_b13_dart_a0.4": "139/200", "reference_b13f1_dart_t0": "137/200", "selected": sel and sel["selected"], "rep_auc": aucj and aucj["common_t0.1"]["mean"],
           "rot_gt1": {t: rot_frac(t, res) for t in w0t + selt}, "job": os.environ.get("PBS_JOBID", "")}
    json.dump(out, open(res / f"{a.prefix}_summary.json", "w"), indent=1, ensure_ascii=False)
    n, tasks = P["n_pairs"], sorted(P["by_task"])
    s = sel["selected"] if sel else {"form": "?", "w": float("nan")}
    L = ["# [12] 2단계 — 보고 task 본 평가 (t1 t3 t5 t7 × 초기 상태 0–49 × 2번)", "",
         f"판정: **{verdict}** — (가이던스 − w=0) = **{pp(P['diff_pp'])}%p [95% CI {pp(lo)}, {pp(hi)}]**, McNemar exact p = {P['mcnemar_p']:.3g} "
         f"(w=0 실패→가이던스 성공 {P['mcnemar_b_w0fail_selok']}, w=0 성공→가이던스 실패 {P['mcnemar_c_w0ok_selfail']})", "",
         "| 조건 | 성공 /" + str(n) + " | " + " | ".join(f"t{k} /{P['by_task'][k]['n']}" for k in tasks) + " |", "|---|---|" + "---|" * len(tasks),
         f"| w=0 (대조군, 같은 경로) | {P['w0']} ({100 * P['w0'] / n:.1f}%) | " + " | ".join(str(P["by_task"][k]["w0"]) for k in tasks) + " |",
         f"| 가이던스 ({s['form']}, w={s['w']:g}) | {P['sel']} ({100 * P['sel'] / n:.1f}%) | " + " | ".join(str(P["by_task"][k]["sel"]) for k in tasks) + " |",
         "| 차이 (%p) [95% CI] | " + f"{pp(P['diff_pp'])} [{pp(lo)}, {pp(hi)}] | "
         + " | ".join(f"{pp(P['by_task'][k]['diff_pp'])} [{pp(P['by_task'][k]['ci_pp'][0])}, {pp(P['by_task'][k]['ci_pp'][1])}]" for k in tasks) + " |", "",
         "참고: [13] zero-shot (θ0) 100/200 = 50.0%, [13] DART α=0.4 139/200, [13-후속1] DART_t0 137/200 (가이던스 꺼짐, 같은 θ*).",
         "task 별 차이는 기록만 하고 판정에 쓰지 않는다. CI = task 층화, (task, 초기 상태) 단위 짝 부트스트랩 10,000번 (default_rng(0)).", ""]
    if aucj:
        m = aucj["common_t0.1"]["mean"]
        L += [f"보고 task AUC (최종 분류기 그대로, 공통 구간, t=0.1, 판정 대상 {aucj['eligible_tasks']} 평균): {m['auc']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]", ""]
    (res / f"{a.prefix}_table.md").write_text("\n".join(L))
    print("\n".join(L[2:9]))
    print(f"VERDICT {verdict} | diff {pp(P['diff_pp'])}%p [{pp(lo)}, {pp(hi)}] | w0 {P['w0']}/{n} sel {P['sel']}/{n} | McNemar p {P['mcnemar_p']:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    u = sp.add_parser("unit"); u.add_argument("--dir", required=True); u.add_argument("--old", required=True); u.add_argument("--out", required=True)
    x = sp.add_parser("auc"); x.add_argument("--tags", nargs="+", required=True); x.add_argument("--out", required=True); x.add_argument("--results", default=str(RES))
    s = sp.add_parser("select"); s.add_argument("--w0", default="b12g_cal_w0"); s.add_argument("--cands", nargs="*"); s.add_argument("--results", default=str(RES)); s.add_argument("--prefix", default="b12g")
    f = sp.add_parser("final"); f.add_argument("--w0", nargs="+", default=["b12g_rep_w0_rep1", "b12g_rep_w0_rep2"])
    f.add_argument("--sel", nargs="+", default=["b12g_rep_sel_rep1", "b12g_rep_sel_rep2"]); f.add_argument("--results", default=str(RES)); f.add_argument("--prefix", default="b12g")
    a = ap.parse_args()
    {"unit": unit, "auc": auc, "select": select, "final": final}[a.cmd](a)
