"""[14] (b14) 분류기에 장면 정보 추가 — 처음 보는 task AUC 가 오르나 (분석만). 판정 기준은 프롬프트 값으로 고정.

변형 5개 (입력만 다름; 라벨·task 균형 뽑기·묶음 노이즈 섞기·학습 설정은 ecg_clf.py 그대로):
  P10   : 행동 묶음만 (기준)                 R     : 로봇 상태만 (8칸)         R+P10 : 로봇 상태 + 묶음
  G     : 목표 상대 위치만 (8칸)             G+P10 : 목표 상대 위치 + 묶음 (주 변형)
장면 값 (ecg_replay.py 가 복원한 R, G) 은 노이즈를 섞지 않고, 학습 쪽 묶음의 평균·표준편차로 표준화한 뒤 선형층 (8→128) 으로 토큰 하나를 만들어 묶음 토큰 앞에 붙인다.
구현: ecg_clf.py 의 "과거 문맥" 경로를 그대로 쓴다 — hist 길이를 1 로 (ecg_clf.HIST 를 실행 중에만 1 로), hist = 장면 앞 7칸, hmask = 장면 8번째 칸 →
  ecg_clf.apply 가 [hist, hmask] 8칸을 선형층 (8→128) 에 넣고 위치 임베딩 1개를 더해 묶음 토큰 앞에 붙인다. mode "hist" = 장면 토큰 + t 임베딩만, "hist+chunk" = 장면 + 묶음.
  (ecg_clf.py 는 고치지 않는다. 장면은 학습 배치에서 깨끗한 값 그대로 — ecg_clf 의 batch() 는 묶음에만 노이즈를 섞는다)
지점: 1단계와 같다 (모든 호출로 학습, 평가는 공통 구간 t_call < 성공 길이 중앙값). 재실행이 기록과 안 맞은 에피소드는 뺀다.
AUC·부트스트랩: ecg_auc.py 의 Auc·boot_mult·시드 (ε 12, 부트스트랩 0, 2,000번), 변형 사이 차이는 같은 재표본 (ecg_win.Boot).

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_scene.py stop1 --out $DART_ROOT/b14/clf   → results/b14_stop1.json
  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_scene.py main  --out $DART_ROOT/b14/clf   → results/b14_auc.{json,md}, b14_train_log.json, b14_scores.npz
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import shutil
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ecg_auc as A  # noqa: E402
import ecg_clf as C  # noqa: E402
import ecg_win as Wn  # noqa: E402  (Boot, ci, ep_counts — b12w 에서 쓴 것 그대로)

RES = C.RESULTS
CAL_TAGS, REP_TAGS = Wn.CAL_TAGS, Wn.REP_TAGS
VARIANTS = {"P10": ("chunk", None), "R": ("hist", "R"), "R+P10": ("hist+chunk", "R"), "G": ("hist", "G"), "G+P10": ("hist+chunk", "G")}
MED_CAL = Wn.MED_CAL
JUDGE = (0, 4)
T_MAIN = 0.1
safe = lambda v: v.replace("+", "p")


# ---------------------------------------------------------------- 데이터
def load(tags, drop_mismatch=True):
    """ecg_clf.load_tags + 장면 값 (results/b14_scene/<태그>.npz). 재실행이 기록과 안 맞은 에피소드의 묶음은 뺀다."""
    d = C.load_tags(tags)
    R, G, ok = [], [], []
    for t in tags:
        z = np.load(RES / "b14_scene" / f"{t}.npz")
        R.append(z["R"]); G.append(z["G"]); ok.append(z["match"] & z["replayed"])
    d["R"], d["G"], ep_ok = np.concatenate(R), np.concatenate(G), np.concatenate(ok)
    assert len(d["R"]) == len(d["X"]) and len(ep_ok) == len(d["ep_task"])
    keep = ep_ok[d["ep"]] & np.isfinite(d["R"]).all(1) & np.isfinite(d["G"]).all(1) if drop_mismatch else np.ones(len(d["X"]), bool)
    d["excluded_eps"] = [(int(d["ep_task"][e]), int(d["ep_init"][e]), int(d["ep_rep"][e])) for e in np.flatnonzero(~ep_ok)]
    d["ep_ok"] = ep_ok
    for k in ("X", "t_call", "ep", "hist", "hmask", "task", "success", "R", "G"):
        d[k] = d[k][keep]
    return d


def common(d, med):
    return d["t_call"] < np.array([med.get(int(k), -1e9) for k in d["task"]])


@contextlib.contextmanager
def scene_len():
    old = C.HIST
    C.HIST = 1
    try:
        yield
    finally:
        C.HIST = old


@contextlib.contextmanager
def task_split():
    """task 하나만으로 학습할 때 쓰는 검증 분할. ecg_clf.split_val 이 뽑은 검증 묶음 (10%) 에 성공 (또는 실패) 에피소드가 하나도 없으면
    ecg_clf 의 가중 추출이 대상이 없어 멈춘다 (여러 task 를 합쳐 학습하는 1단계에서는 생기지 않던 경우). 같은 순열에서 다음 묶음을 당겨 와
    검증 쪽에 성공·실패 에피소드가 각각 하나 이상 있게 한다. 원래 분할이 이미 그러면 결과는 split_val 과 같다."""
    orig = C.split_val

    def sv(d, train_groups, seed=C.SEED):
        rng, tr, va = np.random.default_rng(seed), [], []
        live = np.zeros(len(d["ep_task"]), bool)
        live[np.unique(d["ep"])] = True
        has = lambda g, s: bool(((d["group"] == g) & (d["ep_success"] == s) & live).any())
        for k in sorted({int(g) // 1000 for g in train_groups}):
            g = rng.permutation(sorted(int(x) for x in train_groups if int(x) // 1000 == k)).tolist()
            nv = max(1, round(C.VAL_FRAC * len(g)))
            v, rest = g[:nv], g[nv:]
            for s in (True, False):
                if not any(has(x, s) for x in v):
                    j = next((x for x in rest if has(x, s)), None)
                    if j is not None:
                        v.append(j)
                        rest.remove(j)
            va += v
            tr += rest
        return sorted(tr), sorted(va)

    C.split_val = sv
    try:
        yield
    finally:
        C.split_val = orig


def with_scene(d, key, stats):
    n = len(d["X"])
    if key is None:
        return np.zeros((n, 1, C.ADIM), np.float32), np.zeros((n, 1), np.float32)
    z = ((d[key] - stats[0]) / stats[1]).astype(np.float32)
    return z[:, None, :7], z[:, 7:8]


def fit(out, name, d, groups, mode, key, logs):
    """groups 로 학습 (장면은 그 groups 의 묶음 평균·표준편차로 표준화). → (가중치, (평균, 표준편차))"""
    path, sp = pathlib.Path(out) / f"{name}.npz", pathlib.Path(out) / f"{name}_stats.npz"
    tr = np.isin(d["group"][d["ep"]], np.asarray(groups))
    stats = (d[key][tr].mean(0), d[key][tr].std(0) + 1e-6) if key else (None, None)
    if path.exists() and (key is None or sp.exists()):
        logs.append({"name": name, "cached": True})
        if key:
            with np.load(sp) as z:
                stats = (z["mu"], z["sd"])
        return C.load_npz(path), stats
    hi, hm = with_scene(d, key, stats)
    D = dict(d, hist=hi, hmask=hm)
    with scene_len():
        p, info = C.train(D, groups, mode, max_steps=C.MAX_STEPS, name=name)
    C.save_npz(path, p)
    if key:
        np.savez(sp, mu=stats[0], sd=stats[1])
    logs.append(info)
    return p, stats


_F = {}


def score(p, d, t, idx, key, stats):
    """ℓ_φ(x_t, t | 장면). ε 는 d["X"] 전체에 대해 default_rng(12) 로 한 번 (ecg_auc.py 와 같음). 장면은 깨끗한 값."""
    import jax
    if "f" not in _F:
        _F["f"] = jax.jit(C.apply)
    k = (id(d["X"]), d["X"].shape)
    if _F.get("k") != k:
        _F["k"], _F["eps"] = k, np.random.default_rng(A.EPS_SEED).standard_normal(d["X"].shape).astype(np.float32)
    hi, hm = with_scene(d, key, stats)
    out = np.empty(len(idx), np.float32)
    for s in range(0, len(idx), 4096):
        j = idx[s: s + 4096]
        out[s: s + len(j)] = np.asarray(_F["f"](p, (1.0 - t) * d["X"][j] + t * _F["eps"][j], np.full(len(j), t, np.float32), hi[j], hm[j]))
    return out


def dump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ---------------------------------------------------------------- STOP1
def stop1(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R, logs = {"job": os.environ.get("PBS_JOBID", "")}, []
    # 3. 전체 재실행 일치율
    tot = ok = 0
    bad, objs = [], {}
    for t in CAL_TAGS + REP_TAGS:
        z = np.load(RES / "b14_scene" / f"{t}.npz")
        m = z["match"] & z["replayed"]
        tot += len(m); ok += int(m.sum())
        bad += [f"{t}:t{int(z['task_id'][e])}ep{int(z['episode'][e])}" for e in np.flatnonzero(~m)]
        objs.update(json.loads(str(z["objects"])))
    R["s3_replay"] = {"episodes": tot, "match": ok, "rate": ok / tot, "mismatch": bad, "objects": objs}
    R["s3_pass"] = bool(ok / tot >= 0.98)
    # 1. 재현: 1단계 설정 그대로 P10 (모든 묶음, 제외 없음, 원래 공통 구간), 5-폴드, t0·t4 평균
    d = load(CAL_TAGS, drop_mismatch=False)
    fold = C.make_folds(d)
    groups = sorted(fold)
    cf = np.array([fold[int(g)] for g in d["group"][d["ep"]]])
    s = np.full(len(d["X"]), np.nan, np.float32)
    for f in range(C.NFOLD):
        p, st = fit(out, f"repro_fold{f}", d, [g for g in groups if fold[g] != f], "chunk", None, logs)
        idx = np.flatnonzero(cf == f)
        s[idx] = score(p, d, T_MAIN, idx, None, st)
    B, cm = Wn.Boot(d), common(d, MED_CAL)
    per = {k: B.task(d, s, cm, k)[0] for k in JUDGE}
    ref = json.load(open(RES / "b12_auc.json"))["cv_common_t0.1"]["mean"]["auc"]
    R["s1_repro"] = {"per_task": per, "main": float(np.mean(list(per.values()))), "ref_b12": ref, "cached_models": sum(1 for x in logs if x.get("cached"))}
    R["s1_pass"] = bool(abs(R["s1_repro"]["main"] - ref) <= 0.005)
    # 4. 장면 값 점검 (눈으로): 에피소드 3개의 첫 호출
    look = []
    for tags, pick in ((CAL_TAGS, (0, 4)), (REP_TAGS, (7,))):
        dd = load(tags, drop_mismatch=False)
        z = np.load(RES / "b14_scene" / f"{tags[0]}.npz")
        P = np.concatenate([np.load(RES / "b14_scene" / f"{t}.npz")["P"] for t in tags])
        for k in pick:
            e = int(np.flatnonzero(dd["ep_task"] == k)[0])
            i = int(np.flatnonzero((dd["ep"] == e) & (dd["t_call"] == 0))[0])
            task, bowl, plate = json.loads(str(z["objects"]))[str(k)]
            look.append({"task_id": k, "task": task, "bowl": bowl, "plate": plate, "eef": P[i, :3].round(3), "bowl_pos": P[i, 3:6].round(3), "plate_pos": P[i, 6:9].round(3),
                         "G": dd["G"][i].round(3), "R": dd["R"][i].round(3)})
    R["s4_scene_look"] = look
    R["train_runs"] = logs
    dump(R, RES / "b14_stop1.json")
    print(f"STOP1 1 재현 {R['s1_repro']['main']:.4f} (1단계 {ref:.4f}, 차 {R['s1_repro']['main'] - ref:+.4f}; 캐시 {R['s1_repro']['cached_models']}/5) {'통과' if R['s1_pass'] else '미달'}")
    print(f"STOP1 3 전체 재실행 일치 {ok}/{tot} ({100 * ok / tot:.1f}%) 불일치 {bad[:10]} {'통과' if R['s3_pass'] else '미달'}")
    for x in look:
        print(f"STOP1 4 t{x['task_id']} \"{x['task']}\" 목표 {x['bowl']} @ {x['bowl_pos'].tolist()} · 접시 {x['plate']} @ {x['plate_pos'].tolist()} · 손끝 {x['eef'].tolist()} · G {x['G'].tolist()}")
    print(f"REPRO_DIFF {abs(R['s1_repro']['main'] - ref):.4f}")
    print("S13_OK" if R["s1_pass"] and R["s3_pass"] else ("S3_OK" if R["s3_pass"] else "S_FAIL"))


# ---------------------------------------------------------------- 본 분석
def main(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = []
    d = load(CAL_TAGS)
    fold = C.make_folds(d)
    groups = sorted(fold)
    cm = common(d, MED_CAL)
    cf = np.array([fold[int(g)] for g in d["group"][d["ep"]]])
    B = Wn.Boot(d)
    if not d["excluded_eps"]:  # 뺀 에피소드가 없으면 P10 5-폴드 = STOP1 재현에 쓴 것과 같은 학습 → 그 가중치를 그대로 쓴다
        for f in range(C.NFOLD):
            if (out / f"repro_fold{f}.npz").exists() and not (out / f"P10_fold{f}.npz").exists():
                shutil.copy(out / f"repro_fold{f}.npz", out / f"P10_fold{f}.npz")
    S, finals = {}, {}
    for v, (mode, key) in VARIANTS.items():
        cv, lo = np.full(len(d["X"]), np.nan, np.float32), np.full(len(d["X"]), np.nan, np.float32)
        for f in range(C.NFOLD):
            p, st = fit(out, f"{safe(v)}_fold{f}", d, [g for g in groups if fold[g] != f], mode, key, logs)
            idx = np.flatnonzero(cf == f)
            cv[idx] = score(p, d, T_MAIN, idx, key, st)
        for k in JUDGE:
            p, st = fit(out, f"{safe(v)}_loto_t{k}", d, [g for g in groups if g // 1000 != k], mode, key, logs)
            idx = np.flatnonzero(d["task"] == k)
            lo[idx] = score(p, d, T_MAIN, idx, key, st)
        finals[v] = fit(out, f"{safe(v)}_final", d, groups, mode, key, logs)
        S[v] = {"cv": cv, "loto": lo}
    T, boots = {}, {}
    for v in VARIANTS:
        for sch in ("cv", "loto"):
            for k in (B.tasks if sch == "cv" else JUDGE):
                val, b, n = B.task(d, S[v][sch], cm, k)
                T[(v, sch, k)], boots[(v, sch, k)] = {"auc": val, "ci": Wn.ci(b), "n_pos": n[0], "n_neg": n[1]}, b
            mb = np.nanmean(np.stack([boots[(v, sch, k)] for k in JUDGE]), axis=0)
            boots[(v, sch, "mean")] = mb
            T[(v, sch, "mean")] = {"auc": float(np.mean([T[(v, sch, k)]["auc"] for k in JUDGE])), "ci": Wn.ci(mb)}
    PAIRS = (("G+P10", "P10"), ("G+P10", "G"), ("R+P10", "P10"), ("R+P10", "R"), ("G", "P10"), ("R", "P10"))
    DIFF = {}
    for x, y in PAIRS:
        for sch in ("cv", "loto"):
            for k in (*JUDGE, "mean"):
                DIFF[(x, y, sch, k)] = {"diff": T[(x, sch, k)]["auc"] - T[(y, sch, k)]["auc"], "ci": Wn.ci(boots[(x, sch, k)] - boots[(y, sch, k)])}
    # (iii) 보고 task 로 옮기기
    dr = load(REP_TAGS)
    med_r = {k: float(np.median(dr["ep_steps"][(dr["ep_task"] == k) & dr["ep_success"] & dr["ep_ok"]])) for k in sorted(set(dr["ep_task"].tolist()))}
    cmr = common(dr, med_r)
    cr = Wn.ep_counts(dr, cmr)
    elig = [k for k, v in cr.items() if v["success_eps"] >= C.MIN_EP and v["fail_eps"] >= C.MIN_EP]
    Br, TR, rb = Wn.Boot(dr), {}, {}
    allr = np.arange(len(dr["X"]))
    for v, (mode, key) in VARIANTS.items():
        p, st = finals[v]
        s = score(p, dr, T_MAIN, allr, key, st)
        for k in Br.tasks:
            val, b, n = Br.task(dr, s, cmr, k)
            TR[(v, k)], rb[(v, k)] = {"auc": val, "ci": Wn.ci(b), "n_pos": n[0], "n_neg": n[1]}, b
        if elig:
            mb = np.nanmean(np.stack([rb[(v, k)] for k in elig]), axis=0)
            rb[(v, "mean")] = mb
            TR[(v, "mean")] = {"auc": float(np.mean([TR[(v, k)]["auc"] for k in elig])), "ci": Wn.ci(mb)}
    TRD = {(x, y): {"diff": TR[(x, "mean")]["auc"] - TR[(y, "mean")]["auc"], "ci": Wn.ci(rb[(x, "mean")] - rb[(y, "mean")])} for x, y in PAIRS} if elig else {}
    # 판정 (미리 정한 기준)
    gp, d2, d3 = T[("G+P10", "loto", "mean")], DIFF[("G+P10", "P10", "loto", "mean")], DIFF[("G+P10", "G", "loto", "mean")]
    half = {"2": (d2["ci"][1] - d2["ci"][0]) / 2, "3": (d3["ci"][1] - d3["ci"][0]) / 2}
    conds = {"1": bool(gp["auc"] >= 0.60), "2": bool(d2["ci"][0] > 0), "3": bool(d3["ci"][0] > 0),
             "4": bool(elig and TR[("G+P10", "mean")]["auc"] >= 0.60 and TRD[("G+P10", "G")]["ci"][0] > 0)}
    if max(half.values()) > 0.10:
        verdict = "판단 불가 (②③ 의 CI 반폭 > 0.10)"
    elif all(conds.values()):
        verdict = "장면 정보가 병목 (H1)"
    else:
        verdict = "장면 정보가 병목 아님 (H2) — 미충족: " + ", ".join("①②③④"[int(k) - 1] for k, v in conds.items() if not v)
    # 기록용 (a): 보고 task 안에서의 5-폴드 (t5, t7 각각 그 task 의 에피소드만), P10 과 G+P10 — [15] 관문 A1 에 쓸 값
    foldr = C.make_folds(dr)
    cfr = np.array([foldr[int(g)] for g in dr["group"][dr["ep"]]])
    WT = {}
    for k in (5, 7):
        gk = [g for g in sorted(foldr) if g // 1000 == k]
        mk = dr["task"] == k
        e = (dr["ep_task"] == k) & dr["ep_ok"]
        r1 = {int(i): bool(s) for i, s, r in zip(dr["ep_init"][e], dr["ep_success"][e], dr["ep_rep"][e]) if r == 0}
        r2 = {int(i): bool(s) for i, s, r in zip(dr["ep_init"][e], dr["ep_success"][e], dr["ep_rep"][e]) if r == 1}
        both = sorted(set(r1) & set(r2))
        WT[k] = {"success_eps": int(dr["ep_success"][e].sum()), "fail_eps": int((~dr["ep_success"][e]).sum()), "median_success_steps": med_r[k],
                 "inits_both_reps": len(both), "discordant_inits": int(sum(r1[i] != r2[i] for i in both)),
                 "discordant_frac": float(np.mean([r1[i] != r2[i] for i in both])) if both else float("nan")}
        bk = {}
        for v in ("P10", "G+P10"):
            mode, key = VARIANTS[v]
            s = np.full(len(dr["X"]), np.nan, np.float32)
            for f in range(C.NFOLD):
                with task_split():
                    p, st = fit(out, f"within_t{k}_{safe(v)}_fold{f}", dr, [g for g in gk if foldr[g] != f], mode, key, logs)
                idx = np.flatnonzero(mk & (cfr == f))
                s[idx] = score(p, dr, T_MAIN, idx, key, st)
            val, b, n = Br.task(dr, s, cmr, k)
            WT[k][v], bk[v] = {"auc": val, "ci": Wn.ci(b), "n_pos": n[0], "n_neg": n[1]}, b
        WT[k]["G+P10 - P10"] = {"diff": WT[k]["G+P10"]["auc"] - WT[k]["P10"]["auc"], "ci": Wn.ci(bk["G+P10"] - bk["P10"])}
    # 기록용 (b): task 하나 빼기에서 빠진 task 의 G 가 학습 task 범위 (칸별 최소~최대) 밖인 호출의 비율
    OOD = {}
    for k in JUDGE:
        tr, te = d["task"] != k, (d["task"] == k)
        lo_, hi_ = d["G"][tr].min(0), d["G"][tr].max(0)
        o = (d["G"][te] < lo_) | (d["G"][te] > hi_)
        oc = (d["G"][te & cm] < lo_) | (d["G"][te & cm] > hi_)
        OOD[k] = {"any_dim_all_calls": float(o.any(1).mean()), "any_dim_common": float(oc.any(1).mean()), "per_dim_common": oc.mean(0).round(3).tolist()}
    key_ = lambda k: "|".join(str(x) for x in k)
    J = {"job": os.environ.get("PBS_JOBID", ""), "variants": list(VARIANTS), "verdict": verdict, "conditions": conds, "ci_half_width": half,
         "excluded_eps_cal": d["excluded_eps"], "excluded_eps_rep": dr["excluded_eps"], "medians_cal": MED_CAL, "medians_rep": med_r, "rep_eligible": elig,
         "counts_eval_cal": Wn.ep_counts(d, cm), "counts_eval_rep": cr, "auc": {key_(k): v for k, v in T.items()}, "diff": {key_(k): v for k, v in DIFF.items()},
         "transfer": {key_(k): v for k, v in TR.items()}, "transfer_diff": {key_(k): v for k, v in TRD.items()}, "within_task": WT, "ood": OOD,
         "n_params": {v: next((x["n_params"] for x in logs if x.get("name") == f"{safe(v)}_final" and "n_params" in x), None) for v in VARIANTS}}
    dump(J, RES / "b14_auc.json")
    dump(logs, RES / "b14_train_log.json")
    np.savez_compressed(RES / "b14_scores.npz", ep=d["ep"], t_call=d["t_call"], task=d["task"], success=d["success"], common=cm,
                        **{f"{safe(v)}_{sch}": S[v][sch] for v in VARIANTS for sch in ("cv", "loto")})
    write_md(J, T, DIFF, TR, TRD, WT, OOD, elig, cr)
    print(f"VERDICT {verdict} | ① G+P10 task 하나 빼기 {gp['auc']:.3f} [{gp['ci'][0]:.3f}, {gp['ci'][1]:.3f}] | ② G+P10 − P10 {d2['diff']:+.3f} [{d2['ci'][0]:+.3f}, {d2['ci'][1]:+.3f}] | "
          f"③ G+P10 − G {d3['diff']:+.3f} [{d3['ci'][0]:+.3f}, {d3['ci'][1]:+.3f}] | ④ 보고 task G+P10 {TR[('G+P10', 'mean')]['auc']:.3f}, − G {TRD[('G+P10', 'G')]['diff']:+.3f} "
          f"[{TRD[('G+P10', 'G')]['ci'][0]:+.3f}, {TRD[('G+P10', 'G')]['ci'][1]:+.3f}]")
    print("WITHIN " + " | ".join(f"t{k}: P10 {WT[k]['P10']['auc']:.3f} [{WT[k]['P10']['ci'][0]:.3f}, {WT[k]['P10']['ci'][1]:.3f}] G+P10 {WT[k]['G+P10']['auc']:.3f} 갈린 초기 상태 {100 * WT[k]['discordant_frac']:.0f}%" for k in WT))


def write_md(J, T, DIFF, TR, TRD, WT, OOD, elig, cr):
    f3 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}"
    c = lambda r: f"{f3(r['auc'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}]"
    dc = lambda r: f"{r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
    desc = {"P10": "행동 묶음만", "R": "로봇 상태만", "R+P10": "로봇 상태 + 묶음", "G": "목표 상대 위치만", "G+P10": "목표 상대 위치 + 묶음 (주 변형)"}
    cd = J["conditions"]
    L = ["# [14] (b14) 분류기에 장면 정보 추가 — AUC (분석만)", "", f"판정: **{J['verdict']}**", "",
         f"조건: ① G+P10 task 하나 빼기 ≥ 0.60 {'충족' if cd['1'] else '미충족'} · ② (G+P10 − P10) CI 하한 > 0 {'충족' if cd['2'] else '미충족'} · "
         f"③ (G+P10 − G) CI 하한 > 0 {'충족' if cd['3'] else '미충족'} · ④ 보고 task G+P10 ≥ 0.60 이고 (G+P10 − G) CI 하한 > 0 {'충족' if cd['4'] else '미충족'}", "",
         "## AUC (묶음 단위, 공통 구간, t=0.1, [95% CI] = (task, 초기 상태) 부트스트랩 2,000번)", "",
         "| 변형 | 입력 | 5-폴드 t0 | 5-폴드 t4 | 5-폴드 평균 | task 하나 빼기 t0 | task 하나 빼기 t4 | **task 하나 빼기 평균** | 보고 task " + " | 보고 task ".join(f"t{k}" for k in elig) + " | **보고 task 평균** |",
         "|---|---|---|---|---|---|---|---|" + "---|" * (len(elig) + 1)]
    for v in J["variants"]:
        L.append(f"| {v} | {desc[v]} | {c(T[(v, 'cv', 0)])} | {c(T[(v, 'cv', 4)])} | {c(T[(v, 'cv', 'mean')])} | {c(T[(v, 'loto', 0)])} | {c(T[(v, 'loto', 4)])} | **{c(T[(v, 'loto', 'mean')])}** | "
                 + " | ".join(c(TR[(v, k)]) for k in elig) + f" | **{c(TR[(v, 'mean')])}** |")
    L += ["", "## 변형 사이의 차이 (같은 부트스트랩 재표본)", "", "| 차이 | 뜻 | 5-폴드 평균 | **task 하나 빼기 평균** | **보고 task 평균** |", "|---|---|---|---|---|"]
    mean_ = {("G+P10", "P10"): "② 장면을 더하면 오르나", ("G+P10", "G"): "③④ 장면을 아는 상태에서 묶음이 더 주는 정보", ("R+P10", "P10"): "로봇 상태를 더하면 (판정에 안 씀)",
             ("R+P10", "R"): "로봇 상태를 아는 상태에서 묶음이 더 주는 정보", ("G", "P10"): "장면만 대 묶음만", ("R", "P10"): "로봇 상태만 대 묶음만"}
    for (x, y), m in mean_.items():
        L.append(f"| {x} − {y} | {m} | {dc(DIFF[(x, y, 'cv', 'mean')])} | **{dc(DIFF[(x, y, 'loto', 'mean')])}** | **{dc(TRD[(x, y)]) if TRD else '–'}** |")
    L += ["", "보고 task 전체: " + " · ".join(f"t{k} ({v['success_eps']}S/{v['fail_eps']}F)" for k, v in cr.items()) + f". 판정 대상 {elig}.", "",
          "## 기록용 (판정에 쓰지 않음)", "", "(a) 보고 task 안에서의 5-폴드 (그 task 의 에피소드만으로 학습·평가, 공통 구간, t=0.1) — [15] 관문 A1 에 쓸 값", "",
          "| task | 성공/실패 ep | P10 | G+P10 | G+P10 − P10 | rep1·rep2 결과가 갈린 초기 상태 |", "|---|---|---|---|---|---|"]
    for k, w in WT.items():
        L.append(f"| t{k} | {w['success_eps']}/{w['fail_eps']} | {c(w['P10'])} | {c(w['G+P10'])} | {dc(w['G+P10 - P10'])} | {w['discordant_inits']}/{w['inits_both_reps']} ({100 * w['discordant_frac']:.0f}%) |")
    L += ["", "(b) task 하나 빼기에서 빠진 task 의 G 가 학습 task 범위 (칸별 최소~최대) 밖인 호출의 비율", "",
          "| 빠진 task | 모든 호출 | 공통 구간 | 칸별 (공통 구간; 그릇−손끝 xyz, 접시−손끝 xyz, 그리퍼 2) |", "|---|---|---|---|"]
    for k, o in OOD.items():
        L.append(f"| t{k} | {100 * o['any_dim_all_calls']:.1f}% | {100 * o['any_dim_common']:.1f}% | {' / '.join(f'{100 * x:.0f}%' for x in o['per_dim_common'])} |")
    L += ["", f"분석에서 뺀 에피소드 (재실행 불일치): 보정 {len(J['excluded_eps_cal'])}개, 보고 {len(J['excluded_eps_rep'])}개.", ""]
    (RES / "b14_auc.md").write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stop1", "main"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"stop1": stop1, "main": main}[a.cmd](a)
