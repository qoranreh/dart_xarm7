"""[12] 진단 (b12w) — 분류기 입력 길이 ablation: 0.5초 (10걸음) 대 2.5초 (50걸음, 실제로 실행된 행동). 분석만 (새 로봇 실행 없음).

변형 (호출 i 기준, actions_norm 정규화 공간 그대로; 호출마다 실제로 실행되는 것은 묶음의 앞 5걸음 = replan_steps):
  P10 : 호출 i 의 묶음 10걸음 그대로 (1단계 입력)
  E10 : 실행된 10걸음 = 호출 i, i+1 의 앞 5걸음
  E25 : 실행된 25걸음 = 호출 i … i+4 의 앞 5걸음
  E50 : 실행된 50걸음 = 호출 i … i+9 의 앞 5걸음
지점 = (에피소드, 호출 i) 중 호출 i+9 가 있는 것. 네 변형 모두 같은 지점 집합으로 학습·평가 (입력만 다름).
평가 (공통 구간): t_call_i + 50 ≤ task 의 성공 에피소드 길이 중앙값 (1단계 값 고정: t0 71, t2 90, t4 111, t6 102).
분류기 구조·학습 설정·라벨·task 균형 뽑기·노이즈 섞기는 ecg_clf.py 그대로 (불러 씀). 다른 것은 위치 임베딩 개수 (= 입력 길이) 뿐:
  ecg_clf.init 이 모듈 전역 H 로 위치 임베딩을 만들므로, 학습 동안만 ecg_clf.H 를 입력 길이로 바꿔 부른다 (파일은 고치지 않음; 10 이면 1단계와 같은 초기값).
AUC·부트스트랩은 ecg_auc.py 의 Auc·boot_mult·시드 (ε 12, 부트스트랩 0, 2,000번) 그대로.

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_win.py stop1 --out $DART_ROOT/b12w   → results/b12w_stop1.json (S_OK / S_FAIL)
  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_win.py main  --out $DART_ROOT/b12w   → results/b12w_auc.{json,md}, b12w_train_log.json, b12w_record.json
  (러너 run_b12w.sh 가 부른다. 학습한 가중치는 --out 에 두고, 있으면 다시 학습하지 않는다)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ecg_auc as A  # noqa: E402
import ecg_clf as C  # noqa: E402

RES = C.RESULTS
CAL_TAGS = ["b12_cal_dart_rep1", "b12_cal_dart_rep2"]
REP_TAGS = ["b12g_rep_w0_rep1", "b12g_rep_w0_rep2"]
VARIANTS = {"P10": 10, "E10": 10, "E25": 25, "E50": 50}
NEED = 9                                       # 호출 i+9 가 있어야 지점
WIN = 50                                       # 공통 구간: t_call_i + WIN ≤ 중앙값
MED_CAL = {0: 71.0, 2: 90.0, 4: 111.0, 6: 102.0}  # 1단계 ecg_auc.py 가 계산한 값 (results/b12_auc.json) — 고정
JUDGE_TASKS = (0, 4)
TS = (0.1, 0.5)


# ---------------------------------------------------------------- 입력 만들기
def windows(d) -> dict:
    """ecg_clf.load_tags 의 묶음 단위 d → 지점 단위 dict (변형별 입력 + ecg_clf.train 이 쓰는 키). 에피소드 단위 배열은 그대로 넘긴다."""
    pts, Xs = [], {v: [] for v in VARIANTS}
    for e in range(len(d["ep_task"])):
        idx = np.flatnonzero(d["ep"] == e)
        idx = idx[np.argsort(d["t_call"][idx], kind="stable")]
        assert np.array_equal(d["t_call"][idx], C.REPLAN * np.arange(len(idx)))
        ex = d["X"][idx][:, : C.REPLAN]                       # 호출마다 실제로 실행되는 앞 5걸음
        for i in range(len(idx) - NEED):
            pts.append((e, int(d["t_call"][idx[i]]), int(idx[i])))
            Xs["P10"].append(d["X"][idx[i]])
            Xs["E10"].append(ex[i: i + 2].reshape(-1, C.ADIM))
            Xs["E25"].append(ex[i: i + 5].reshape(-1, C.ADIM))
            Xs["E50"].append(ex[i: i + 10].reshape(-1, C.ADIM))
    ep = np.array([p[0] for p in pts], np.int32)
    W = {k: d[k] for k in ("ep_task", "ep_init", "ep_rep", "ep_success", "ep_steps", "group", "tags")}
    W.update(ep=ep, t_call=np.array([p[1] for p in pts], np.int32), chunk_index=np.array([p[2] for p in pts], np.int64),
             task=d["ep_task"][ep], success=d["ep_success"][ep], X={v: np.stack(Xs[v]).astype(np.float32) for v in VARIANTS})
    # 성공 에피소드에서 마지막 호출은 앞 5걸음 중 일부만 실행됐을 수 있다 (에피소드가 그 안에서 끝남) → E50 끝 쪽에 실행 안 된 걸음이 섞인 지점 수를 기록
    last_end = W["t_call"] + 50                                   # E50 이 덮는 마지막 걸음 + 1
    W["e50_partial"] = W["success"] & (last_end > W["ep_steps"][ep] + 1)
    for v, L in VARIANTS.items():
        assert W["X"][v].shape == (len(ep), L, C.ADIM), (v, W["X"][v].shape)
    return W


def as_train(W, v, success=None):
    """ecg_clf.train 이 받는 꼴로 (X = 변형 입력, hist 는 쓰지 않으므로 최소 모양의 0)."""
    n = len(W["ep"])
    out = {k: W[k] for k in ("ep_task", "ep_init", "ep_rep", "ep_steps", "group", "ep", "task")}
    es = W["ep_success"] if success is None else success
    out.update(ep_success=es, success=es[W["ep"]], X=W["X"][v], hist=np.zeros((n, 1, C.ADIM), np.float32), hmask=np.zeros((n, 1), np.float32))
    return out


@contextlib.contextmanager
def pos_len(L):
    """ecg_clf.init 의 위치 임베딩 개수 = ecg_clf.H. 학습 동안만 입력 길이로 바꾼다."""
    old = C.H
    C.H = L
    try:
        yield
    finally:
        C.H = old


def fit(out, name, D, groups, L, logs, mode="chunk"):
    path = pathlib.Path(out) / f"{name}.npz"
    if path.exists():
        logs.append({"name": name, "cached": True})
        return C.load_npz(path)
    with pos_len(L):
        p, info = C.train(D, groups, mode, max_steps=C.MAX_STEPS, name=name)
    C.save_npz(path, p)
    info["input_len"] = L
    logs.append(info)
    return p


_F = {}


def score(p, X, t, idx=None, seed=A.EPS_SEED):
    """ℓ_φ(x_t, t), x_t = (1−t)·x_0 + t·ε. ε 는 배열 X 전체에 대해 default_rng(12) 로 한 번 뽑고 idx 로 고른다 (ecg_auc.py 와 같음:
    지점마다 ε 하나, 폴드·task 하나 빼기·t 가 달라도 같은 ε). 11-30 21:08 이전에는 폴드마다 부분 배열로 따로 뽑았음 (STOP1 첫 실행) → 고침."""
    import jax
    if "f" not in _F:
        _F["f"] = jax.jit(C.apply)
    k = (id(X), X.shape, seed)
    if _F.get("eps_key") != k:
        _F["eps_key"], _F["eps"] = k, np.random.default_rng(seed).standard_normal(X.shape).astype(np.float32)
    idx = np.arange(len(X)) if idx is None else idx
    Xs, Es = X[idx], _F["eps"][idx]
    out = np.empty(len(idx), np.float32)
    for s in range(0, len(idx), 4096):
        e = slice(s, min(len(idx), s + 4096))
        out[e] = np.asarray(_F["f"](p, (1.0 - t) * Xs[e] + t * Es[e], np.full(e.stop - e.start, t, np.float32)))
    return out


# ---------------------------------------------------------------- AUC
class Boot:
    """(task, 초기 상태) 묶음 단위 부트스트랩. ecg_auc.py 와 같은 시드·순서로 task 마다 재표본을 한 번 만들고 모든 변형이 같이 쓴다."""

    def __init__(self, W):
        self.tasks = sorted(set(W["ep_task"].tolist()))
        self.groups = {k: sorted(set(W["group"][W["ep_task"] == k].tolist())) for k in self.tasks}
        rng = np.random.default_rng(A.BOOT_SEED)
        self.mults = {k: [A.boot_mult(len(self.groups[k]), rng) for _ in range(A.NBOOT)] for k in self.tasks}

    def task(self, W, s, mask, k):
        m = mask & (W["task"] == k) & np.isfinite(s)
        U = A.Auc(s[m], W["success"][m], W["group"][W["ep"]][m], self.groups[k])
        return U.value(), np.array([U.value(x) for x in self.mults[k]]), U.n


def ci(b):
    b = b[np.isfinite(b)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])] if len(b) else [float("nan")] * 2


def ep_counts(W, mask):
    out = {}
    for k in sorted(set(W["ep_task"].tolist())):
        m = mask & (W["task"] == k)
        eps = np.unique(W["ep"][m])
        out[k] = {"points": int(m.sum()), "success_eps": int(W["ep_success"][eps].sum()), "fail_eps": int((~W["ep_success"][eps]).sum()),
                  "pos_points": int((m & W["success"]).sum()), "neg_points": int((m & ~W["success"]).sum())}
    return out


def common_mask(W, med):
    return W["t_call"] + WIN <= np.array([med.get(int(k), -1e9) for k in W["task"]])


# ---------------------------------------------------------------- STOP1
def shuffle_auc(out, W, fold, groups, cmw, seed, logs):
    """에피소드 단위 라벨을 task 안에서 섞어 (default_rng(seed), task 별 성공 수 유지) E50 5-폴드 → 공통 구간 AUC (t=0.1, t0·t4 평균) 와 CI."""
    rng = np.random.default_rng(seed)
    sh = W["ep_success"].copy()
    for k in sorted(set(W["ep_task"].tolist())):
        ix = np.flatnonzero(W["ep_task"] == k)
        sh[ix] = sh[rng.permutation(ix)]
    Dsh = as_train(W, "E50", success=sh)
    Wsh = dict(W, ep_success=sh, success=sh[W["ep"]])
    cfw = np.array([fold[int(g)] for g in W["group"][W["ep"]]])
    s = np.full(len(W["ep"]), np.nan, np.float32)
    pre = "shuffle_E50" if seed == 0 else f"shuffle{seed}_E50"
    for f in range(C.NFOLD):
        p = fit(out, f"{pre}_fold{f}", Dsh, [g for g in groups if fold[g] != f], 50, logs)
        idx = np.flatnonzero(cfw == f)
        s[idx] = score(p, W["X"]["E50"], 0.1, idx)
    Bw = Boot(Wsh)
    pt = {k: Bw.task(Wsh, s, cmw, k) for k in JUDGE_TASKS}
    mb = np.nanmean(np.stack([pt[k][1] for k in JUDGE_TASKS]), axis=0)
    return {"seed": seed, "per_task": {k: [pt[k][0]] + ci(pt[k][1]) for k in JUDGE_TASKS}, "mean": float(np.mean([pt[k][0] for k in JUDGE_TASKS])), "ci": ci(mb),
            "label_changed_eps": int((sh != W["ep_success"]).sum()),
            "shuffled_success_eps_by_task": {int(k): int(sh[W["ep_task"] == k].sum()) for k in sorted(set(W["ep_task"].tolist()))}}


def shuffle_more(a):
    """기록용 (사용자 승인 11-30): 라벨 섞기를 다른 시드로 더 돌려 0.50 근처에 모이는지 본다 → results/b12w_shuffle.json"""
    out = pathlib.Path(a.out)
    d = C.load_tags(CAL_TAGS)
    fold = C.make_folds(d)
    W = windows(d)
    cmw, logs, R = common_mask(W, MED_CAL), [], []
    for seed in a.seeds:
        r = shuffle_auc(out, W, fold, sorted(fold), cmw, seed, logs)
        R.append(r)
        print(f"SHUFFLE seed {seed}: {r['mean']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | t0 {r['per_task'][0][0]:.3f} t4 {r['per_task'][4][0]:.3f} | 라벨 바뀐 에피소드 {r['label_changed_eps']}", flush=True)
    json.dump({"runs": R, "job": os.environ.get("PBS_JOBID", "")}, open(RES / "b12w_shuffle.json", "w"), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))


def stop1(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R, logs = {"job": os.environ.get("PBS_JOBID", "")}, []
    d = C.load_tags(CAL_TAGS)
    fold = C.make_folds(d)
    groups = sorted(fold)
    # 1. 재현: 1단계 설정 그대로 (모든 묶음, 원래 공통 구간 t_call < 중앙값), 5-폴드, t=0.1, t0·t4 평균
    t0 = time.time()
    cf = np.array([fold[int(g)] for g in d["group"][d["ep"]]])
    s = np.full(len(d["X"]), np.nan, np.float32)
    for f in range(C.NFOLD):
        p = fit(out, f"repro_fold{f}", d, [g for g in groups if fold[g] != f], 10, logs)
        idx = np.flatnonzero(cf == f)
        s[idx] = score(p, d["X"], 0.1, idx)
    Wd = {"task": d["task"], "success": d["success"], "group": d["group"], "ep": d["ep"], "ep_task": d["ep_task"]}
    med = {k: float(np.median(d["ep_steps"][(d["ep_task"] == k) & d["ep_success"]])) for k in sorted(set(d["ep_task"].tolist()))}
    cm = d["t_call"] < np.array([med[int(k)] for k in d["task"]])
    B = Boot(Wd)
    per = {k: B.task(Wd, s, cm, k)[0] for k in JUDGE_TASKS}
    ref = json.load(open(RES / "b12_auc.json"))["cv_common_t0.1"]["mean"]["auc"]
    R["s1_repro"] = {"medians": med, "per_task": per, "main": float(np.mean(list(per.values()))), "ref_b12": ref, "sec": round(time.time() - t0)}
    R["s1_pass"] = bool(abs(R["s1_repro"]["main"] - ref) <= 0.005 and med == MED_CAL)
    # 2. 창 확인: 에피소드 3개
    W = windows(d)
    chk = []
    for e in (0, 57, 311):
        sel = np.flatnonzero(W["ep"] == e)
        ci_ = W["chunk_index"][sel]
        ok_t = np.array_equal(W["t_call"][sel], C.REPLAN * np.arange(len(sel)))
        ok_e10 = all(np.array_equal(W["X"]["E10"][j], np.concatenate([d["X"][c][:5], d["X"][c + 1][:5]])) for j, c in zip(sel, ci_))
        ok_e50 = all(np.array_equal(W["X"]["E50"][j], np.concatenate([d["X"][c + q][:5] for q in range(10)])) for j, c in zip(sel, ci_))
        ok_p10 = all(np.array_equal(W["X"]["P10"][j], d["X"][c]) for j, c in zip(sel, ci_))
        same_ep = all(d["ep"][c + 9] == e for c in ci_)
        chk.append({"ep": e, "task": int(d["ep_task"][e]), "points": int(len(sel)), "calls": int((d["ep"] == e).sum()), "t_call_step5": ok_t,
                    "E10_ok": ok_e10, "E50_ok": ok_e50, "P10_ok": ok_p10, "window_inside_episode": bool(same_ep)})
    R["s2_episodes"] = chk
    R["s2_pass"] = all(c["t_call_step5"] and c["E10_ok"] and c["E50_ok"] and c["P10_ok"] and c["window_inside_episode"] and c["points"] == c["calls"] - NEED for c in chk)
    # 3. 지점 수
    cmw = common_mask(W, MED_CAL)
    R["s3_counts_eval"] = ep_counts(W, cmw)
    R["s3_counts_train"] = ep_counts(W, np.ones(len(W["ep"]), bool))
    R["s3_e50_partial_points_eval"] = int((W["e50_partial"] & cmw).sum())
    R["s3_pass"] = all(R["s3_counts_eval"][k]["success_eps"] >= C.MIN_EP and R["s3_counts_eval"][k]["fail_eps"] >= C.MIN_EP for k in JUDGE_TASKS)
    # 4. 새는 곳: 에피소드 단위로 라벨을 task 안에서 섞어 E50 5-폴드
    R["s4_shuffle_E50"] = shuffle_auc(out, W, fold, groups, cmw, 0, logs)
    R["s4_pass"] = bool(R["s4_shuffle_E50"]["ci"][0] <= 0.50 <= R["s4_shuffle_E50"]["ci"][1])
    R["pass_all"] = bool(R["s1_pass"] and R["s2_pass"] and R["s3_pass"] and R["s4_pass"])
    R["train_runs"] = logs
    json.dump(R, open(RES / "b12w_stop1.json", "w"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    c3 = " · ".join(f"t{k} 지점 {v['points']} (성공 ep {v['success_eps']} / 실패 ep {v['fail_eps']})" for k, v in R["s3_counts_eval"].items())
    print(f"STOP1 1 재현 {R['s1_repro']['main']:.4f} (1단계 {ref:.4f}, 차 {R['s1_repro']['main'] - ref:+.4f}; 중앙값 {med}) {'통과' if R['s1_pass'] else '미달'}")
    print(f"STOP1 2 창 확인 에피소드 {[c['ep'] for c in chk]} {'통과' if R['s2_pass'] else '미달'}")
    print(f"STOP1 3 평가 지점 {c3} | E50 끝에 실행 안 된 걸음이 섞인 평가 지점 {R['s3_e50_partial_points_eval']} {'통과' if R['s3_pass'] else '미달'}")
    print(f"STOP1 4 라벨 섞은 E50 5-폴드 {R['s4_shuffle_E50']['mean']:.3f} [{R['s4_shuffle_E50']['ci'][0]:.3f}, {R['s4_shuffle_E50']['ci'][1]:.3f}] {'통과' if R['s4_pass'] else '미달'}")
    print("S_OK" if R["pass_all"] else "S_FAIL")


# ---------------------------------------------------------------- 본 분석
def main(a):
    import jax
    import jax.numpy as jnp

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = []
    d = C.load_tags(CAL_TAGS)
    fold = C.make_folds(d)
    groups = sorted(fold)
    W = windows(d)
    cm = common_mask(W, MED_CAL)
    cfw = np.array([fold[int(g)] for g in W["group"][W["ep"]]])
    B = Boot(W)
    S, finals = {}, {}
    for v, L in VARIANTS.items():
        D = as_train(W, v)
        cv = {t: np.full(len(W["ep"]), np.nan, np.float32) for t in TS}
        lo = {t: np.full(len(W["ep"]), np.nan, np.float32) for t in TS}
        for f in range(C.NFOLD):
            p = fit(out, f"{v}_fold{f}", D, [g for g in groups if fold[g] != f], L, logs)
            idx = np.flatnonzero(cfw == f)
            for t in TS:
                cv[t][idx] = score(p, W["X"][v], t, idx)
        for k in JUDGE_TASKS:
            p = fit(out, f"{v}_loto_t{k}", D, [g for g in groups if g // 1000 != k], L, logs)
            idx = np.flatnonzero(W["task"] == k)
            for t in TS:
                lo[t][idx] = score(p, W["X"][v], t, idx)
        finals[v] = fit(out, f"{v}_final", D, groups, L, logs)
        S[v] = {"cv": cv, "loto": lo}
    # AUC 와 부트스트랩 (모든 변형이 같은 재표본)
    T, boots = {}, {}
    for v in VARIANTS:
        for sch in ("cv", "loto"):
            for t in TS:
                for k in (B.tasks if sch == "cv" else JUDGE_TASKS):
                    val, b, n = B.task(W, S[v][sch][t], cm, k)
                    T[(v, sch, t, k)] = {"auc": val, "ci": ci(b), "n_pos": n[0], "n_neg": n[1]}
                    boots[(v, sch, t, k)] = b
                mb = np.nanmean(np.stack([boots[(v, sch, t, k)] for k in JUDGE_TASKS]), axis=0)
                boots[(v, sch, t, "mean")] = mb
                T[(v, sch, t, "mean")] = {"auc": float(np.mean([T[(v, sch, t, k)]["auc"] for k in JUDGE_TASKS])), "ci": ci(mb)}
    DIFF = {}
    for x, y in (("E50", "P10"), ("E50", "E10"), ("E10", "P10"), ("E25", "P10")):
        for sch in ("cv", "loto"):
            for t in TS:
                for k in (*JUDGE_TASKS, "mean"):
                    db = boots[(x, sch, t, k)] - boots[(y, sch, t, k)]
                    DIFF[(x, y, sch, t, k)] = {"diff": T[(x, sch, t, k)]["auc"] - T[(y, sch, t, k)]["auc"], "ci": ci(db)}
    # 판정 (미리 정한 기준: task 하나 빼기의 t0·t4 평균, t=0.1)
    e50 = T[("E50", "loto", 0.1, "mean")]
    dd = DIFF[("E50", "P10", "loto", 0.1, "mean")]
    half = (dd["ci"][1] - dd["ci"][0]) / 2
    if half > 0.10:
        verdict = "판단 불가 (E50 − P10 의 CI 반폭 > 0.10)"
    elif e50["auc"] >= 0.60 and dd["ci"][0] > 0:
        verdict = "길이가 병목 (H1)"
    elif e50["auc"] < 0.60 or dd["ci"][0] <= 0 <= dd["ci"][1]:
        verdict = "길이가 병목 아님 (H2)"
    else:
        verdict = "기준 밖 (E50 ≥ 0.60 인데 E50 − P10 의 CI 가 전부 0 미만)"
    # 보고 task 로 옮겨 보기: 변형마다 보정 task 전체로 학습한 분류기를 보고 task 대조군 (w=0) 묶음에 그대로
    dr = C.load_tags(REP_TAGS)
    Wr = windows(dr)
    med_r = {k: float(np.median(dr["ep_steps"][(dr["ep_task"] == k) & dr["ep_success"]])) for k in sorted(set(dr["ep_task"].tolist()))}
    cmr = common_mask(Wr, med_r)
    cr = ep_counts(Wr, cmr)
    elig_r = [k for k, v in cr.items() if v["success_eps"] >= C.MIN_EP and v["fail_eps"] >= C.MIN_EP]
    Br = Boot(Wr)
    TR, rboots = {}, {}
    for v in VARIANTS:
        for t in TS:
            s = score(finals[v], Wr["X"][v], t)
            for k in Br.tasks:
                val, b, n = Br.task(Wr, s, cmr, k)
                TR[(v, t, k)] = {"auc": val, "ci": ci(b), "n_pos": n[0], "n_neg": n[1]}
                rboots[(v, t, k)] = b
            if elig_r:
                mb = np.nanmean(np.stack([rboots[(v, t, k)] for k in elig_r]), axis=0)
                rboots[(v, t, "mean")] = mb
                TR[(v, t, "mean")] = {"auc": float(np.mean([TR[(v, t, k)]["auc"] for k in elig_r])), "ci": ci(mb)}
    for x, y in (("E50", "P10"), ("E50", "E10")):
        for t in TS:
            if elig_r:
                TR[(x + "-" + y, t, "mean")] = {"diff": TR[(x, t, "mean")]["auc"] - TR[(y, t, "mean")]["auc"],
                                                 "ci": ci(rboots[(x, t, "mean")] - rboots[(y, t, "mean")])}
    # 기록용: 최종 분류기 (results/b12_clf_final.npz, 1단계 P10 묶음 입력) 의 점수·기울기 크기 — task 별 분포
    pf = jax.tree.map(jnp.asarray, C.load_npz(RES / "b12_clf_final.npz"))
    gfn = jax.jit(jax.vmap(jax.grad(lambda x, t: C.apply(pf, x[None], t[None])[0])))
    REC = {}
    for name, dd_ in (("cal", d), ("rep", dr)):
        X = dd_["X"]
        eps = np.random.default_rng(A.EPS_SEED).standard_normal(X.shape).astype(np.float32)
        xt = (0.9 * X + 0.1 * eps).astype(np.float32)
        sc = score(C.load_npz(RES / "b12_clf_final.npz"), X, 0.1)
        gn = np.concatenate([np.linalg.norm(np.asarray(gfn(jnp.asarray(xt[s:s + 4096]), jnp.full(len(xt[s:s + 4096]), 0.1, jnp.float32))).reshape(-1, X.shape[1] * X.shape[2]), axis=1)
                             for s in range(0, len(xt), 4096)])
        for k in sorted(set(dd_["ep_task"].tolist())):
            m = dd_["task"] == k
            q = lambda z: [float(z.mean())] + [float(x) for x in np.percentile(z, [5, 50, 95])]
            REC[f"{name}_t{k}"] = {"chunks": int(m.sum()), "success_eps": int(dd_["ep_success"][dd_["ep_task"] == k].sum()),
                                   "fail_eps": int((~dd_["ep_success"][dd_["ep_task"] == k]).sum()), "score_mean_p5_p50_p95": q(sc[m]),
                                   "gradnorm_mean_p5_p50_p95": q(gn[m]), "score_success": float(sc[m & dd_["success"]].mean()) if (m & dd_["success"]).any() else None,
                                   "score_fail": float(sc[m & ~dd_["success"]].mean()) if (m & ~dd_["success"]).any() else None}
    # 저장
    key = lambda k: "|".join(str(x) for x in k)
    J = {"job": os.environ.get("PBS_JOBID", ""), "variants": VARIANTS, "medians_cal": MED_CAL, "medians_rep": med_r, "verdict": verdict,
         "judge": {"E50_loto_mean": e50, "E50_minus_P10_loto_mean": dd, "ci_half_width": half},
         "counts_eval_cal": ep_counts(W, cm), "counts_eval_rep": cr, "rep_eligible": elig_r, "e50_partial_points_eval": int((W["e50_partial"] & cm).sum()),
         "auc": {key(k): v for k, v in T.items()}, "diff": {key(k): v for k, v in DIFF.items()}, "transfer": {key(k): v for k, v in TR.items()}, "record": REC}
    json.dump(J, open(RES / "b12w_auc.json", "w"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    json.dump(logs, open(RES / "b12w_train_log.json", "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(RES / "b12w_scores.npz", ep=W["ep"], t_call=W["t_call"], task=W["task"], success=W["success"], common=cm,
                        **{f"{v}_{sch}_t{t}": S[v][sch][t] for v in VARIANTS for sch in ("cv", "loto") for t in TS})
    write_md(J, T, DIFF, TR, REC, elig_r, cr)
    print(f"VERDICT {verdict} | E50 task 하나 빼기 (t0·t4 평균) {e50['auc']:.3f} [{e50['ci'][0]:.3f}, {e50['ci'][1]:.3f}] | "
          f"E50 − P10 {dd['diff']:+.3f} [{dd['ci'][0]:+.3f}, {dd['ci'][1]:+.3f}] | P10 {T[('P10', 'loto', 0.1, 'mean')]['auc']:.3f}")


def write_md(J, T, DIFF, TR, REC, elig_r, cr):
    f3 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}"
    c = lambda r: f"{f3(r['auc'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}]"
    dc = lambda r: f"{r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
    L = ["# [12] 진단 (b12w) — 분류기 입력 길이: 10걸음 대 50걸음 (실행된 행동)", "",
         f"판정: **{J['verdict']}** — 판정 값 = task 하나 빼기 AUC (t0·t4 평균, 공통 구간, t=0.1): E50 {c(J['judge']['E50_loto_mean'])}, "
         f"E50 − P10 {dc(J['judge']['E50_minus_P10_loto_mean'])} (CI 반폭 {J['judge']['ci_half_width']:.3f})", "",
         "기준: H1 = E50 ≥ 0.60 이고 (E50 − P10) 의 CI 하한 > 0 / H2 = E50 < 0.60 이거나 CI 가 0 포함 / CI 반폭 > 0.10 이면 판단 불가.",
         "주의: E50 은 실제로 실행된 행동이라 50걸음 계획 묶음의 상한이다 (계획 묶음은 아직 실행 전이라 더 적은 정보를 담는다).", "",
         "## AUC (지점 단위, 공통 구간 t_call+50 ≤ 성공 길이 중앙값, [95% CI] = (task, 초기 상태) 부트스트랩 2,000번)", "",
         "t = 0.1 (주)", ""]
    hdr = ["| 변형 | 입력 | 5-폴드 t0 | 5-폴드 t4 | 5-폴드 평균 | task 하나 빼기 t0 | task 하나 빼기 t4 | **task 하나 빼기 평균** |", "|---|---|---|---|---|---|---|---|"]
    desc = {"P10": "호출 i 묶음 10걸음 (계획)", "E10": "실행된 10걸음 (i, i+1)", "E25": "실행된 25걸음 (i … i+4)", "E50": "실행된 50걸음 (i … i+9)"}
    for t in TS:
        L += (["", f"t = {t}", ""] if t != 0.1 else []) + hdr
        for v in VARIANTS:
            L.append(f"| {v} | {desc[v]} | {c(T[(v, 'cv', t, 0)])} | {c(T[(v, 'cv', t, 4)])} | {c(T[(v, 'cv', t, 'mean')])} | {c(T[(v, 'loto', t, 0)])} | {c(T[(v, 'loto', t, 4)])} | "
                     f"**{c(T[(v, 'loto', t, 'mean')])}** |")
    L += ["", "t2·t6 (실패 에피소드가 적어 평균에 넣지 않음, 5-폴드, t=0.1): " + ", ".join(f"{v} t2 {c(T[(v, 'cv', 0.1, 2)])} t6 {c(T[(v, 'cv', 0.1, 6)])}" for v in VARIANTS), "",
          "## 변형 사이의 차이 (같은 부트스트랩 재표본, t0·t4 평균)", "", "| 차이 | 뜻 | 5-폴드 t=0.1 | **task 하나 빼기 t=0.1** | task 하나 빼기 t=0.5 |", "|---|---|---|---|---|"]
    mean_ = {("E50", "P10"): "판정에 쓰는 값", ("E50", "E10"): "순수한 길이 효과 (둘 다 실행된 행동)", ("E10", "P10"): "계획 대 실제 실행 (길이 같음)", ("E25", "P10"): "중간 길이"}
    for (x, y), m in mean_.items():
        L.append(f"| {x} − {y} | {m} | {dc(DIFF[(x, y, 'cv', 0.1, 'mean')])} | **{dc(DIFF[(x, y, 'loto', 0.1, 'mean')])}** | {dc(DIFF[(x, y, 'loto', 0.5, 'mean')])} |")
    L += ["", f"## 보고 task 로 옮겨 보기 (변형마다 보정 task 전체로 학습한 분류기를 b12g_rep_w0_rep1·rep2 에 그대로, 판정 대상 {elig_r})", "",
          "| 변형 | " + " | ".join(f"t{k} ({cr[k]['success_eps']}S/{cr[k]['fail_eps']}F)" for k in sorted(cr)) + " | 판정 대상 평균 | 평균 t=0.5 |", "|---|" + "---|" * (len(cr) + 2)]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(c(TR[(v, 0.1, k)]) for k in sorted(cr)) + f" | {c(TR[(v, 0.1, 'mean')]) if elig_r else '–'} | {c(TR[(v, 0.5, 'mean')]) if elig_r else '–'} |")
    if elig_r:
        L.append(f"| E50 − P10 | " + " | ".join("" for _ in cr) + f" | {dc(TR[('E50-P10', 0.1, 'mean')])} | {dc(TR[('E50-P10', 0.5, 'mean')])} |")
        L.append(f"| E50 − E10 | " + " | ".join("" for _ in cr) + f" | {dc(TR[('E50-E10', 0.1, 'mean')])} | {dc(TR[('E50-E10', 0.5, 'mean')])} |")
    L += ["", "## 평가 지점 수 (공통 구간)", "", "| | " + " | ".join(f"t{k}" for k in sorted(J["counts_eval_cal"])) + " |", "|---|" + "---|" * len(J["counts_eval_cal"]),
          "| 지점 (양성/음성) | " + " | ".join(f"{v['points']} ({v['pos_points']}/{v['neg_points']})" for v in J["counts_eval_cal"].values()) + " |",
          "| 성공 ep / 실패 ep | " + " | ".join(f"{v['success_eps']} / {v['fail_eps']}" for v in J["counts_eval_cal"].values()) + " |", "",
          f"E50 끝에 실행 안 된 걸음이 섞인 평가 지점 (성공 에피소드가 창 안에서 끝남): {J['e50_partial_points_eval']}개.", "",
          "## 기록용 — 최종 분류기 (b12_clf_final.npz) 의 점수 ℓ(t=0.1)·기울기 크기 ‖∇ℓ‖ (묶음 단위)", "",
          "| task | 성공/실패 ep | ℓ 평균 | ℓ 5 / 50 / 95% | ℓ 성공 ep / 실패 ep | ‖∇ℓ‖ 평균 | ‖∇ℓ‖ 5 / 50 / 95% |", "|---|---|---|---|---|---|---|"]
    opt = lambda x: "–" if x is None else f"{x:+.2f}"
    for k, r in REC.items():
        s, g = r["score_mean_p5_p50_p95"], r["gradnorm_mean_p5_p50_p95"]
        where = "보정" if k.startswith("cal") else "보고"
        L.append(f"| {where} {k.split('_')[1]} | {r['success_eps']}/{r['fail_eps']} | {s[0]:+.2f} | {s[1]:+.2f} / {s[2]:+.2f} / {s[3]:+.2f} | "
                 f"{opt(r['score_success'])} / {opt(r['score_fail'])} | {g[0]:.2f} | {g[1]:.2f} / {g[2]:.2f} / {g[3]:.2f} |")
    (RES / "b12w_auc.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stop1", "main", "shuffle"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", required=True, help="학습한 가중치를 둘 폴더 (잡 로컬, 휘발)")
    a = ap.parse_args()
    {"stop1": stop1, "main": main, "shuffle": shuffle_more}[a.cmd](a)
