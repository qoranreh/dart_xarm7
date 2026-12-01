"""[16] (b16) 논문 정의로 되돌리기 — 분류기가 "몸 차이" 를 배우면 안 본 task 에서도 가르나, 그 점수가 xArm7 의 성공과 같은 방향인가 (가이던스 없음).

분류기 (ECG 논문 정의): A (라벨 0) = θ* 가 Panda 에서 성공한 에피소드의 모든 묶음, B (라벨 1) = θ* 가 xArm7 에서 성공한 에피소드의 모든 묶음. 실패 에피소드의 묶음은 학습에 쓰지 않는다.
  배치: A·B 각각에서 task 균등 → 그 task 의 묶음 균등. 구조·노이즈 섞기·학습 값은 ecg_clf.py 그대로 (불러 씀; 파일은 고치지 않음).
  구현: ecg_clf.train 은 A = 그 묶음 전부, B = success 인 묶음으로 뽑는다 (ecg_clf._logw). 학습 데이터를 "성공 에피소드의 묶음만" 으로 줄이고 success 자리에 "xArm7 인가" 를 넣은 뒤,
        A 쪽 뽑기만 "xArm7 이 아닌 (= Panda) 묶음" 으로 바꿔 부른다 (body_draw: 학습 동안만 ecg_clf._logw 를 감쌈).
학습: (i) 5-폴드 (폴드 = ecg_clf.make_folds, (task, 초기 상태) 단위 — 두 몸·두 반복이 같은 폴드), (ii) task 하나 빼기 t0·t2·t4·t6, (iii) 보정 task 전체 → 보고 task. 각각 시드 0·1·2.
지표 (t=0.1, ε = default_rng(12) 를 데이터 전체 배열에서 한 번):
  지표 1 몸 AUC: 양성 = xArm7 성공 묶음, 음성 = Panda 성공 묶음. 평가 지점 = task 별로 t_call < min(두 몸의 성공 길이 중앙값). 같은 t_call 끼리만 비교한 AUC 도 (점 추정).
  지표 2 성공 방향 AUC: 같은 점수로 양성 = xArm7 성공 묶음, 음성 = xArm7 실패 묶음. 공통 구간 = t_call < xArm7 성공 길이 중앙값 (1단계 규칙).
         그 task 를 학습에 안 쓴 분류기로만: task 하나 빼기의 빠진 task (t0·t4), 보고 task (t5·t7). 실패·성공 에피소드 각 8개 이상인 task.
  CI: (task, 초기 상태) 단위 부트스트랩 2,000번 (ecg_auc 의 Auc·boot_mult·시드). 시드 3개는 같은 재표본에서 평균 → 판정은 시드 평균.

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_body.py theta --dir $CK/dart_a0.4      → θ* 출력 대조 (1단계 기록 20개)
  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_body.py main --out $DART_ROOT/b16/clf   → results/b16_auc.{json,md}, b16_train_log.json, b16_scores.npz
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import b12g_summary as G12  # noqa: E402  (pick: 무효 재실행 _r2 규칙)
import ecg_auc as A  # noqa: E402
import ecg_clf as C  # noqa: E402
import ecg_win as Wn  # noqa: E402  (Boot, ci)

RES = C.RESULTS
X_CAL, P_CAL = ["b12_cal_dart_rep1", "b12_cal_dart_rep2"], ["b16_cal_panda_rep1", "b16_cal_panda_rep2"]
X_REP, P_REP = ["b12g_rep_w0_rep1", "b12g_rep_w0_rep2"], ["b16_rep_panda_rep1"]
CAL, REP = (0, 2, 4, 6), (1, 3, 5, 7)
SEEDS = (0, 1, 2)
T = 0.1
B14_LOTO = pathlib.Path(os.environ.get("DART_ROOT", "/nonexistent")) / "b14" / "clf"  # 기준선용 성공/실패 분류기 (이 노드에서 학습, [14])


def dump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ---------------------------------------------------------------- 데이터
def load(xtags, ptags):
    """xArm7·Panda 태그를 한 데이터로. x = 그 묶음이 xArm7 인가. group = task·초기 상태 (두 몸 공통)."""
    xt, pt = [G12.pick(t) for t in xtags], [G12.pick(t) for t in ptags]
    d = C.load_tags(xt + pt)
    d["ep_x"] = d["ep_rep"] < len(xt)
    d["x"] = d["ep_x"][d["ep"]]
    d["tags_x"], d["tags_p"] = xt, pt
    tasks = sorted(set(d["ep_task"].tolist()))
    med = lambda k, xr: float(np.median(d["ep_steps"][(d["ep_task"] == k) & d["ep_success"] & (d["ep_x"] == xr)]))
    d["med_x"] = {k: med(k, True) for k in tasks}
    d["med_p"] = {k: med(k, False) for k in tasks}
    tc = lambda m: np.array([m[int(k)] for k in d["task"]])
    d["m1_mask"] = d["success"] & (d["t_call"] < np.minimum(tc(d["med_x"]), tc(d["med_p"])))   # 지표 1 평가 지점
    d["m2_mask"] = d["x"] & (d["t_call"] < tc(d["med_x"]))                                      # 지표 2 평가 지점 (1단계 공통 구간)
    eps = np.random.default_rng(A.EPS_SEED).standard_normal(d["X"].shape).astype(np.float32)     # 전체 배열에서 한 번
    d["xt"] = ((1.0 - T) * d["X"] + T * eps).astype(np.float32)
    return d


def train_view(d, ep_x=None):
    """학습용: 성공 에피소드의 묶음만, success 자리에 'xArm7 인가' (ep_x 를 주면 그 라벨 — 라벨 섞기용)."""
    ex = d["ep_x"] if ep_x is None else ep_x
    keep = d["success"]
    v = {k: d[k] for k in ("ep_task", "ep_init", "ep_rep", "ep_steps", "group")}
    for k in ("X", "t_call", "ep", "hist", "hmask", "task"):
        v[k] = d[k][keep]
    v["ep_success"], v["success"] = ex, ex[v["ep"]]
    return v


@contextlib.contextmanager
def body_draw():
    """ecg_clf._logw 를 학습 동안만 감싼다: B (only_success=True) = success (= xArm7) 묶음 그대로, A (False) = success 가 아닌 (= Panda) 묶음만."""
    orig = C._logw

    def lw(d, groups, only_success):
        return orig(d, groups, True) if only_success else orig(dict(d, success=~d["success"]), groups, True)

    C._logw = lw
    try:
        yield
    finally:
        C._logw = orig


def fit(out, name, d_tr, groups, seed, logs):
    path = pathlib.Path(out) / f"{name}.npz"
    if path.exists():
        logs.append({"name": name, "cached": True})
        return C.load_npz(path)
    with body_draw():
        p, info = C.train(d_tr, groups, "chunk", seed=seed, name=name)
    C.save_npz(path, p)
    logs.append(info)
    return p


_F = {}


def score(p, d, idx):
    import jax
    if "f" not in _F:
        _F["f"] = jax.jit(C.apply)
    out = np.empty(len(idx), np.float32)
    for s in range(0, len(idx), 4096):
        j = idx[s: s + 4096]
        out[s: s + len(j)] = np.asarray(_F["f"](p, d["xt"][j], np.full(len(j), T, np.float32)))
    return out


# ---------------------------------------------------------------- AUC (시드 평균, 같은 재표본)
def task_auc(B, d, scores, mask, pos, k):
    """scores: 시드별 점수 배열 목록. → (시드 평균 AUC, 시드별 AUC, 시드 평균 부트스트랩, 양성/음성 수)"""
    W = dict(d, success=pos)
    vals, boots, n = [], [], None
    for s in scores:
        v, b, n = B.task(W, s, mask, k)
        vals.append(v); boots.append(b)
    return float(np.mean(vals)), [float(v) for v in vals], np.mean(np.stack(boots), axis=0), n


def same_tcall(d, s, mask, pos, k):
    """같은 t_call 끼리만 비교한 AUC (쌍 수 가중 평균, 점 추정)."""
    m = mask & (d["task"] == k) & np.isfinite(s)
    num = den = 0.0
    for t in sorted(set(d["t_call"][m].tolist())):
        mt = m & (d["t_call"] == t)
        p, q = np.sort(s[mt & pos]), s[mt & ~pos]
        if len(p) and len(q):
            q = np.sort(q)
            lo, hi = np.searchsorted(q, p, "left"), np.searchsorted(q, p, "right")
            num += float((lo + 0.5 * (hi - lo)).sum()); den += len(p) * len(q)
    return num / den if den else float("nan")


def summarize(B, d, S, mask, pos, tasks):
    """S: 시드별 점수 배열 목록 → task 별·평균 (시드 평균, CI, 시드 범위)."""
    out, boots = {}, {}
    for k in tasks:
        v, vs, b, n = task_auc(B, d, S, mask, pos, k)
        out[k] = {"auc": v, "ci": Wn.ci(b), "seeds": vs, "n_pos": n[0], "n_neg": n[1]}
        boots[k] = b
    mb = np.nanmean(np.stack([boots[k] for k in tasks]), axis=0)
    per_seed = [float(np.mean([out[k]["seeds"][i] for k in tasks])) for i in range(len(S))]
    out["mean"] = {"auc": float(np.mean([out[k]["auc"] for k in tasks])), "ci": Wn.ci(mb), "seeds": per_seed, "seed_range": [min(per_seed), max(per_seed)]}
    return out, boots, mb


# ---------------------------------------------------------------- θ* 확인
def theta(a):
    """1단계 STOP1 단위 시험이 잡 143760 에서 기록한 출력 (results/b12_selftest.json 의 t4_dim0_mean_off_on, 소수 5자리) 20개를 다시 계산해 대조.
    orbax 체크포인트는 저장할 때마다 파일 이름·개수가 달라 파일 sha256 으로는 재합성 동일성을 가릴 수 없다 (EXP_B15_LOG.md 6절)."""
    import serve_ecg as E
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config
    ref = json.load(open(RES / "b12_selftest.json"))["t4_dim0_mean_off_on"]
    pol = _policy_config.create_trained_policy(_config.get_config("pi05_libero"), a.dir)
    rs = np.random.default_rng(0)
    obs = [{"observation/image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8), "observation/wrist_image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": rs.uniform(-0.5, 0.5, 8).astype(np.float32), "prompt": "pick up the black bowl between the plate and the ramekin and place it on the plate"} for _ in range(3)]
    nz = lambda i: np.random.default_rng(100 + i).standard_normal((10, 32)).astype(np.float32)
    ep = E.EcgPolicy(pol)
    off = [round(float(ep.infer(obs[0], noise=nz(i))["actions_norm"][:, 0].mean()), 5) for i in range(10)]
    E.set_guidance(pol, {"fake_dim0": np.float32(1.0)}, 2.0)
    eg = E.EcgPolicy(pol)
    on = [round(float(eg.infer(obs[0], noise=nz(i))["actions_norm"][:, 0].mean()), 5) for i in range(10)]
    ok = sum(x == r[0] for x, r in zip(off, ref)) + sum(x == r[1] for x, r in zip(on, ref))
    print(f"THETA θ* 출력 대조 (1단계 기록 20개, 소수 5자리): {ok}/20 일치, 최대 차이 {max([abs(x - r[0]) for x, r in zip(off, ref)] + [abs(x - r[1]) for x, r in zip(on, ref)]):.5f}")
    print("THETA_OK" if ok == 20 else "THETA_FAIL")


# ---------------------------------------------------------------- 본 분석
def main(a):
    import jax
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = []
    d = load(X_CAL, P_CAL)
    fold = C.make_folds(d)          # 평가 설계 (시드 0 고정). 학습 시드만 0·1·2
    groups = sorted(fold)
    cf = np.array([fold[int(g)] for g in d["group"][d["ep"]]])
    dtr = train_view(d)
    B = Wn.Boot(d)
    allidx = np.arange(len(d["X"]))
    S = {"cv": [], "loto": [], "shuffle": []}
    finals = []
    for s in SEEDS:
        cv, lo = np.full(len(d["X"]), np.nan, np.float32), np.full(len(d["X"]), np.nan, np.float32)
        for f in range(C.NFOLD):
            p = fit(out, f"cv_s{s}_fold{f}", dtr, [g for g in groups if fold[g] != f], s, logs)
            idx = np.flatnonzero(cf == f)
            cv[idx] = score(p, d, idx)
        for k in CAL:
            p = fit(out, f"loto_s{s}_t{k}", dtr, [g for g in groups if g // 1000 != k], s, logs)
            idx = np.flatnonzero(d["task"] == k)
            lo[idx] = score(p, d, idx)
        finals.append(fit(out, f"final_s{s}", dtr, groups, s, logs))
        S["cv"].append(cv); S["loto"].append(lo)
        # 확인용: 몸 라벨을 task 안에서 에피소드 단위로 섞어 (성공 에피소드끼리) 5-폴드
        rng = np.random.default_rng(100 + s)
        sx = d["ep_x"].copy()
        for k in CAL:
            ix = np.flatnonzero((d["ep_task"] == k) & d["ep_success"])
            sx[ix] = sx[rng.permutation(ix)]
        dsh = train_view(d, sx)
        sh = np.full(len(d["X"]), np.nan, np.float32)
        for f in range(C.NFOLD):
            p = fit(out, f"shuffle_s{s}_fold{f}", dsh, [g for g in groups if fold[g] != f], s, logs)
            idx = np.flatnonzero(cf == f)
            sh[idx] = score(p, d, idx)
        S["shuffle"].append((sh, sx))
    # 보고 task
    dr = load(X_REP, P_REP)
    Br = Wn.Boot(dr)
    SR = [score(p, dr, np.arange(len(dr["X"]))) for p in finals]

    R = {"job": os.environ.get("PBS_JOBID", ""), "tags_cal": {"x": d["tags_x"], "p": d["tags_p"]}, "tags_rep": {"x": dr["tags_x"], "p": dr["tags_p"]},
         "medians_cal": {"x": d["med_x"], "p": d["med_p"]}, "medians_rep": {"x": dr["med_x"], "p": dr["med_p"]}}
    # 지표 1
    R["m1_cv"], _, _ = summarize(B, d, S["cv"], d["m1_mask"], d["x"], CAL)
    R["m1_loto"], _, _ = summarize(B, d, S["loto"], d["m1_mask"], d["x"], CAL)
    R["m1_rep"], _, _ = summarize(Br, dr, SR, dr["m1_mask"], dr["x"], REP)
    R["m1_same_tcall"] = {sch: {k: float(np.mean([same_tcall(dd, s, dd["m1_mask"], dd["x"], k) for s in SS])) for k in ks}
                          for sch, dd, SS, ks in (("cv", d, S["cv"], CAL), ("loto", d, S["loto"], CAL), ("rep", dr, SR, REP))}
    for sch in R["m1_same_tcall"]:
        R["m1_same_tcall"][sch]["mean"] = float(np.mean(list(R["m1_same_tcall"][sch].values())))
    # 확인용: 라벨 섞기 (섞은 라벨 기준 지표 1, 5-폴드)
    shv = []
    for sh, sx in S["shuffle"]:
        r, _, _ = summarize(B, dict(d, ep_x=sx), [sh], d["m1_mask"], sx[d["ep"]], CAL)
        shv.append(r["mean"])
    R["m1_shuffle_cv"] = {"per_seed": [x["auc"] for x in shv], "per_seed_ci": [x["ci"] for x in shv], "mean": float(np.mean([x["auc"] for x in shv]))}
    # 지표 2 (그 task 를 안 본 분류기로만)
    elig = lambda dd, ks: [k for k in ks if ((dd["ep_task"] == k) & dd["ep_x"] & dd["ep_success"]).sum() >= C.MIN_EP and ((dd["ep_task"] == k) & dd["ep_x"] & ~dd["ep_success"]).sum() >= C.MIN_EP]
    e_cal, e_rep = elig(d, CAL), elig(dr, REP)
    R["m2_tasks"] = {"loto": e_cal, "rep": e_rep}
    R["m2_loto"], bl, _ = summarize(B, d, S["loto"], d["m2_mask"], d["success"], e_cal)
    R["m2_rep"], br, _ = summarize(Br, dr, SR, dr["m2_mask"], dr["success"], e_rep)
    R["m2_cv_seen"], _, _ = summarize(B, d, S["cv"], d["m2_mask"], d["success"], e_cal)   # 기록용: 같은 task 를 본 분류기
    # 기준선: 성공/실패 분류기로 같은 지점
    base = {}
    pf = C.load_npz(RES / "b12_clf_final.npz")
    s_fin_cal, s_fin_rep = score(pf, d, allidx), score(pf, dr, np.arange(len(dr["X"])))
    base["b12_final_cal_seen"], _, _ = summarize(B, d, [s_fin_cal], d["m2_mask"], d["success"], e_cal)
    base["b12_final_rep"], _, _ = summarize(Br, dr, [s_fin_rep], dr["m2_mask"], dr["success"], e_rep)
    if all((B14_LOTO / f"P10_loto_t{k}.npz").exists() for k in e_cal):
        sl = np.full(len(d["X"]), np.nan, np.float32)
        for k in e_cal:
            idx = np.flatnonzero(d["task"] == k)
            sl[idx] = score(C.load_npz(B14_LOTO / f"P10_loto_t{k}.npz"), d, idx)
        base["b14_P10_loto_unseen"], _, _ = summarize(B, d, [sl], d["m2_mask"], d["success"], e_cal)
    R["baseline_m2"] = base
    # 판정 (미리 정한 기준, 시드 3개 평균)
    c = {"1": bool(R["m1_loto"]["mean"]["auc"] >= 0.80 and R["m1_rep"]["mean"]["auc"] >= 0.80),
         "2": bool(R["m2_loto"]["mean"]["auc"] >= 0.60 and R["m2_loto"]["mean"]["ci"][0] > 0.50),
         "3": bool(R["m2_rep"]["mean"]["auc"] >= 0.60 and R["m2_rep"]["mean"]["ci"][0] > 0.50),
         "4": bool(all(R["m2_loto"][k]["auc"] > 0.50 for k in e_cal) and all(R["m2_rep"][k]["auc"] > 0.50 for k in e_rep) and set(e_cal) == {0, 4} and set(e_rep) == {5, 7})}
    if all(c.values()):
        verdict = "몸 차이 분류기가 쓸 만함 (H1)"
    elif not c["1"]:
        verdict = "H2 — 가르지 못함 (① 미충족)"
    else:
        verdict = "H2 — 가르지만 성공과 무관 (" + ", ".join("①②③④"[int(k) - 1] for k, v in c.items() if not v) + " 미충족)"
    R["conditions"], R["verdict"] = c, verdict
    R["m2_below_half"] = [f"t{k}" for k in e_cal if R["m2_loto"][k]["ci"][1] < 0.50] + [f"t{k}" for k in e_rep if R["m2_rep"][k]["ci"][1] < 0.50]
    dump(R, RES / "b16_auc.json")
    dump(logs, RES / "b16_train_log.json")
    np.savez_compressed(RES / "b16_scores.npz", **{f"cal_{sch}_s{s}": S[sch][i] for sch in ("cv", "loto") for i, s in enumerate(SEEDS)},
                        **{f"rep_final_s{s}": SR[i] for i, s in enumerate(SEEDS)}, cal_t_call=d["t_call"], cal_task=d["task"], cal_x=d["x"], cal_success=d["success"],
                        rep_t_call=dr["t_call"], rep_task=dr["task"], rep_x=dr["x"], rep_success=dr["success"])
    write_md(R, d, dr)
    m1l, m1r, m2l, m2r = R["m1_loto"]["mean"], R["m1_rep"]["mean"], R["m2_loto"]["mean"], R["m2_rep"]["mean"]
    print(f"VERDICT {verdict} | 지표1 task 하나 빼기 {m1l['auc']:.3f} [{m1l['ci'][0]:.3f}, {m1l['ci'][1]:.3f}] 보고 {m1r['auc']:.3f} [{m1r['ci'][0]:.3f}, {m1r['ci'][1]:.3f}] | "
          f"지표2 task 하나 빼기 {m2l['auc']:.3f} [{m2l['ci'][0]:.3f}, {m2l['ci'][1]:.3f}] 보고 {m2r['auc']:.3f} [{m2r['ci'][0]:.3f}, {m2r['ci'][1]:.3f}]")


def write_md(R, d, dr):
    f3 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}"
    c = lambda r: f"{f3(r['auc'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}]"
    rg = lambda r: f"{f3(min(r['seeds']))}~{f3(max(r['seeds']))}"
    cd = R["conditions"]
    L = ["# [16] (b16) 몸 차이 분류기 (ECG 논문 정의) — AUC", "", f"판정: **{R['verdict']}**", "",
         f"조건 (시드 3개 평균): ① 지표 1 task 하나 빼기·보고 task 평균 모두 ≥ 0.80 {'충족' if cd['1'] else '미충족'} · ② 지표 2 task 하나 빼기 (t0·t4) ≥ 0.60 이고 CI 하한 > 0.50 {'충족' if cd['2'] else '미충족'} · "
         f"③ 지표 2 보고 task (t5·t7) ≥ 0.60 이고 CI 하한 > 0.50 {'충족' if cd['3'] else '미충족'} · ④ 지표 2 네 task 모두 > 0.50 {'충족' if cd['4'] else '미충족'}", "",
         "## 지표 1 — 몸 AUC (xArm7 성공 묶음 대 Panda 성공 묶음, t_call < 두 몸의 성공 길이 중앙값 중 작은 쪽, t=0.1)", "",
         "| 평가 | " + " | ".join(f"t{k}" for k in CAL) + " | **평균** | 시드 범위 (평균) | 같은 t_call 끼리 (평균) |", "|---|" + "---|" * (len(CAL) + 3)]
    for name, key, ks in (("5-폴드 (같은 task 를 봄)", "cv", CAL), ("**task 하나 빼기**", "loto", CAL)):
        r = R[f"m1_{key}"]
        L.append(f"| {name} | " + " | ".join(c(r[k]) for k in ks) + f" | **{c(r['mean'])}** | {rg(r['mean'])} | {f3(R['m1_same_tcall'][key]['mean'])} |")
    r = R["m1_rep"]
    L += ["", "| 보고 task (보정 task 전체로 학습) | " + " | ".join(f"t{k}" for k in REP) + " | **평균** | 시드 범위 | 같은 t_call 끼리 |", "|---|" + "---|" * (len(REP) + 3),
          "| **보고 task** | " + " | ".join(c(r[k]) for k in REP) + f" | **{c(r['mean'])}** | {rg(r['mean'])} | {f3(R['m1_same_tcall']['rep']['mean'])} |", "",
          "같은 t_call 끼리 (task 별, 시드 평균): " + " · ".join(f"{sch} " + ", ".join(f"t{k} {f3(v)}" for k, v in R["m1_same_tcall"][sch].items() if k != "mean") for sch in ("cv", "loto", "rep")), "",
          f"확인용 — 몸 라벨을 섞어 학습한 분류기의 지표 1 (5-폴드, 섞은 라벨 기준): 시드별 " + ", ".join(f"{f3(v)} [{f3(ci[0])}, {f3(ci[1])}]" for v, ci in zip(R["m1_shuffle_cv"]["per_seed"], R["m1_shuffle_cv"]["per_seed_ci"])) + f", 평균 {f3(R['m1_shuffle_cv']['mean'])}", "",
          "## 지표 2 — 성공 방향 AUC (같은 점수로 xArm7 성공 묶음 대 xArm7 실패 묶음, 공통 구간 = t_call < xArm7 성공 길이 중앙값, 그 task 를 안 본 분류기)", "",
          "| 평가 | task 별 [95% CI] | **평균** | 시드 범위 (평균) |", "|---|---|---|---|"]
    for name, key in (("**task 하나 빼기 (빠진 task)**", "m2_loto"), ("**보고 task**", "m2_rep"), ("(기록) 5-폴드 — 같은 task 를 본 분류기", "m2_cv_seen")):
        r = R[key]
        ks = [k for k in r if k != "mean"]
        L.append(f"| {name} | " + " · ".join(f"t{k} {c(r[k])} (시드 {rg(r[k])})" for k in ks) + f" | **{c(r['mean'])}** | {rg(r['mean'])} |")
    L += ["", "기준선 (성공/실패를 배운 분류기, 같은 지점):", ""]
    for name, r in R["baseline_m2"].items():
        ks = [k for k in r if k != "mean"]
        L.append(f"- {name}: " + " · ".join(f"t{k} {c(r[k])}" for k in ks) + f" · 평균 {c(r['mean'])}")
    L += ["", f"0.50 보다 뚜렷이 낮은 task (지표 2 의 CI 상한 < 0.50): {R['m2_below_half'] or '없음'}", "",
          "## 데이터 (성공 에피소드 길이 중앙값, xArm7 / Panda)", "",
          "보정: " + " · ".join(f"t{k} {f3(R['medians_cal']['x'][k])} / {f3(R['medians_cal']['p'][k])}" for k in CAL),
          "보고: " + " · ".join(f"t{k} {f3(R['medians_rep']['x'][k])} / {f3(R['medians_rep']['p'][k])}" for k in REP), ""]
    (RES / "b16_auc.md").write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("theta"); t.add_argument("--dir", required=True)
    m = sp.add_parser("main"); m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"theta": theta, "main": main}[a.cmd](a)
