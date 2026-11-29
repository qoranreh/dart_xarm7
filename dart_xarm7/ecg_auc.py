"""[12] DART + ECG 1단계 — 분류기 평가 (학습하지 않고 결과만 읽는다). 판정 기준은 프롬프트 값으로 고정.

점수 = ℓ_φ(x_t, t), x_t = (1−t)·x_0 + t·ε (묶음마다 ε 는 시드 고정 1개, 모든 t·모델에서 같은 ε). 양성 = 성공 에피소드의 묶음, 음성 = 실패 에피소드의 묶음.
AUC = P(양성 점수 > 음성 점수) + 0.5·P(같음), 묶음 단위. t = 0.1 (주), 0.5, 0.9.
  공통 구간: task 별 "성공 에피소드 길이(steps)의 중앙값" 보다 앞선 호출 (t_call < 중앙값) 만. (실패는 220 스텝까지 가서 뒤쪽 묶음이 실패에만 있음)
  (i)  5-폴드: (task, 초기 상태) 묶음 단위 (rep1·rep2 같은 폴드). 폴드 밖 점수를 task 별로 모아 AUC → 판정 대상 task (실패·성공 에피소드 각 8개 이상) 평균 = 주 지표
  (ii) task 하나 빼기: 판정 대상 task 마다 그 task 없이 학습한 분류기로 그 task 의 AUC
  CI: (task, 초기 상태) 단위 부트스트랩 2,000번 (task 안에서 복원추출, 시드 0), 95% 백분위. 공통 구간 기준·판정 대상 task 는 원자료로 고정.
  기록용: 전체 구간, 구간별 (t_call 0–39 / 40–79 / 80–119 / 120 이상), 과거 문맥 변형 ① hist ② hist+chunk (공통 구간, t=0.1, 5-폴드)
판정: H1 = 주 지표 ≥ 0.60 & CI 하한 > 0.50 & task 하나 빼기 CI 하한 > 0.50 인 task ≥ 1 / 전이 불확실 = 앞 둘만 충족
      / H2 = 주 지표 < 0.55 또는 CI 가 0.50 포함 / 그 밖 = 판단 불가

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_auc.py --tags b12_cal_dart_rep1 b12_cal_dart_rep2 --models $DART_ROOT/b12/clf
  → results/b12_scores.npz (묶음별 점수), b12_auc.md, b12_auc.json, b12_auc_bins.png.  --models 가 없으면 저장된 b12_scores.npz 로 표만 다시 만든다.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np

import ecg_clf as C

TS = (0.1, 0.5, 0.9)
BINS = ((0, 40, "0–39"), (40, 80, "40–79"), (80, 120, "80–119"), (120, 10**6, "120+"))
NBOOT, EPS_SEED, BOOT_SEED = 2000, 12, 0
RES = C.RESULTS


def compute_scores(d, models, fold, elig) -> dict:
    import jax

    n = len(d["X"])
    eps = np.random.default_rng(EPS_SEED).standard_normal((n, C.H, C.ADIM)).astype(np.float32)
    f = jax.jit(C.apply)
    cfold = np.array([fold[int(g)] for g in d["group"][d["ep"]]])

    def sc(name, t, idx):
        p = C.load_npz(pathlib.Path(models) / f"{name}.npz")
        xt = (1.0 - t) * d["X"][idx] + t * eps[idx]
        return np.asarray(f(p, xt, np.full(len(idx), t, np.float32), d["hist"][idx], d["hmask"][idx]), np.float32)

    S = {"fold": cfold.astype(np.int8)}
    for t in TS:
        cv, lo = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
        for k in range(C.NFOLD):
            idx = np.flatnonzero(cfold == k)
            cv[idx] = sc(f"fold{k}", t, idx)
        for k in elig:
            idx = np.flatnonzero(d["task"] == k)
            lo[idx] = sc(f"loto_t{k}", t, idx)
        S[f"cv_t{t}"], S[f"loto_t{t}"] = cv, lo
    for pre in ("hist", "histchunk"):
        v = np.full(n, np.nan, np.float32)
        for k in range(C.NFOLD):
            idx = np.flatnonzero(cfold == k)
            v[idx] = sc(f"{pre}_fold{k}", 0.1, idx)
        S[f"{pre}_t0.1"] = v
    return S


class Auc:
    """task 하나의 AUC 와 (task, 초기 상태) 부트스트랩. U[g,h] = 묶음 g 의 양성이 묶음 h 의 음성보다 큰 쌍 수 (+0.5·같음) 로 미리 접어 둔다."""

    def __init__(self, score, pos, grp, groups):
        gi = {g: i for i, g in enumerate(groups)}
        G = len(groups)
        self.U, self.P, self.N = np.zeros((G, G)), np.zeros(G), np.zeros(G)
        ok = ~np.isnan(score)
        score, pos, grp = score[ok], pos[ok], np.array([gi[int(g)] for g in grp[ok]], int)
        ps, pg = score[pos], grp[pos]
        self.P += np.bincount(pg, minlength=G)
        for h in range(G):
            ns = np.sort(score[~pos & (grp == h)])
            if not len(ns) or not len(ps):
                self.N[h] = len(ns)
                continue
            self.N[h] = len(ns)
            lo, hi = np.searchsorted(ns, ps, "left"), np.searchsorted(ns, ps, "right")
            self.U[:, h] = np.bincount(pg, weights=lo + 0.5 * (hi - lo), minlength=G)

    def value(self, m=None):
        m = np.ones(len(self.P)) if m is None else m
        den = (m @ self.P) * (m @ self.N)
        return float(m @ self.U @ m / den) if den > 0 else np.nan

    @property
    def n(self):
        return int(self.P.sum()), int(self.N.sum())


def boot_mult(n_groups, rng):
    return np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--prefix", default="b12")
    a = ap.parse_args()
    res = pathlib.Path(a.results)
    d = C.load_tags(a.tags, res)
    fold, elig = C.make_folds(d), C.eligible_tasks(d)
    tasks = sorted(set(d["ep_task"].tolist()))
    sp = res / f"{a.prefix}_scores.npz"
    if a.models:
        S = compute_scores(d, a.models, fold, elig)
        np.savez_compressed(sp, ep=d["ep"], t_call=d["t_call"], task=d["task"], success=d["success"], group=d["group"][d["ep"]], **S)
    S = dict(np.load(sp))
    cgroup = d["group"][d["ep"]]
    assert np.array_equal(S["ep"], d["ep"]) and np.array_equal(S["t_call"], d["t_call"]), "점수 파일과 묶음 파일이 맞지 않음"

    # ---- 에피소드·묶음 수, 공통 구간 ----
    T = {}
    for k in tasks:
        e = d["ep_task"] == k
        s, st = d["ep_success"][e], d["ep_steps"][e]
        med = float(np.median(st[s])) if s.any() else np.nan
        c = d["task"] == k
        T[k] = {"success_eps": int(s.sum()), "fail_eps": int((~s).sum()), "median_success_steps": med,
                "success_steps_q": [int(x) for x in np.percentile(st[s], [0, 25, 50, 75, 100])] if s.any() else [],
                "fail_steps_q": [int(x) for x in np.percentile(st[~s], [0, 25, 50, 75, 100])] if (~s).any() else [],
                "chunks": int(c.sum()), "chunks_success": int((c & d["success"]).sum()),
                "chunks_common": int((c & (d["t_call"] < med)).sum()), "eligible": k in elig}
    common = np.zeros(len(d["X"]), bool)
    for k in tasks:
        common |= (d["task"] == k) & (d["t_call"] < T[k]["median_success_steps"])
    rng = np.random.default_rng(BOOT_SEED)
    groups = {k: sorted(set(d["group"][d["ep_task"] == k].tolist())) for k in tasks}
    mults = {k: [boot_mult(len(groups[k]), rng) for _ in range(NBOOT)] for k in tasks}  # 모든 지표가 같은 재표본을 씀

    def per_task(key, mask):
        """→ {task: (AUC, [lo, hi], n_pos, n_neg)}, 판정 대상 task 평균 (AUC, [lo, hi])"""
        out, boots = {}, {}
        for k in tasks:
            m = mask & (d["task"] == k)
            A = Auc(S[key][m], d["success"][m], cgroup[m], groups[k])
            b = np.array([A.value(x) for x in mults[k]])
            boots[k] = b
            ci = [float(x) for x in np.nanpercentile(b, [2.5, 97.5])] if np.isfinite(b).any() else [np.nan, np.nan]
            out[k] = {"auc": A.value(), "ci": ci, "n_pos": A.n[0], "n_neg": A.n[1], "boot_nan": int(np.isnan(b).sum())}
        if not elig:
            return out, {"auc": np.nan, "ci": [np.nan, np.nan]}
        mb = np.nanmean(np.stack([boots[k] for k in elig]), axis=0)
        return out, {"auc": float(np.nanmean([out[k]["auc"] for k in elig])), "ci": [float(x) for x in np.nanpercentile(mb, [2.5, 97.5])]}

    allm = np.ones(len(d["X"]), bool)
    R = {"tags": a.tags, "tasks": T, "eligible_tasks": elig, "n_boot": NBOOT, "eps_seed": EPS_SEED, "job": os.environ.get("PBS_JOBID", ""),
         "rot_abs_gt1_frac": float(np.mean(np.abs(d["X"][..., 3:6]) > 1.0)), "chunks_A": int(len(d["X"])), "chunks_B": int(d["success"].sum())}
    for t in TS:
        R[f"cv_common_t{t}"] = dict(zip(("by_task", "mean"), per_task(f"cv_t{t}", common)))
        R[f"loto_common_t{t}"] = per_task(f"loto_t{t}", common)[0]
    R["cv_all_t0.1"] = dict(zip(("by_task", "mean"), per_task("cv_t0.1", allm)))
    R["cv_bins_t0.1"] = {lab: dict(zip(("by_task", "mean"), per_task("cv_t0.1", (d["t_call"] >= lo) & (d["t_call"] < hi)))) for lo, hi, lab in BINS}
    for pre in ("hist", "histchunk"):
        R[f"{pre}_common_t0.1"] = dict(zip(("by_task", "mean"), per_task(f"{pre}_t0.1", common)))

    # ---- 판정 (미리 정한 기준 그대로) ----
    main_ = R["cv_common_t0.1"]["mean"]
    loto_ok = [k for k in elig if R["loto_common_t0.1"][k]["ci"][0] > 0.50]
    strong = main_["auc"] >= 0.60 and main_["ci"][0] > 0.50
    if strong and loto_ok:
        verdict = "신호 있음 (H1)"
    elif strong:
        verdict = "전이 불확실"
    elif main_["auc"] < 0.55 or main_["ci"][0] <= 0.50 <= main_["ci"][1]:
        verdict = "신호 없음 (H2)"
    else:
        verdict = "판단 불가"
    R["verdict"] = {"label": verdict, "main_auc": main_["auc"], "main_ci": main_["ci"], "loto_tasks_ci_lo_gt_0.5": loto_ok}

    # ---- 표 ----
    f3 = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}"
    cell = lambda r: f"{f3(r['auc'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}]"
    L = [f"# [12] ECG 1단계 — 분류기 AUC ({', '.join(a.tags)})", "",
         f"판정: **{verdict}** — 주 지표 (공통 구간, t=0.1, 5-폴드, 판정 대상 task {elig} 평균) = **{cell(main_)}**, "
         f"task 하나 빼기에서 CI 하한 > 0.50 인 task: {loto_ok or '없음'}", "",
         "## 에피소드·묶음 수", "", "| task | 성공 ep | 실패 ep | 성공 길이 중앙값 (공통 구간 경계) | 성공 길이 min/25/50/75/max | 실패 길이 min/25/50/75/max | 묶음 | 성공 ep 묶음 | 공통 구간 묶음 | 판정 대상 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in tasks:
        x = T[k]
        L.append(f"| t{k} | {x['success_eps']} | {x['fail_eps']} | {x['median_success_steps']:.0f} | {'/'.join(map(str, x['success_steps_q']))} | "
                 f"{'/'.join(map(str, x['fail_steps_q']))} | {x['chunks']} | {x['chunks_success']} | {x['chunks_common']} | {'예' if x['eligible'] else '아니오'} |")
    L += ["", f"묶음 수 A (전체) {R['chunks_A']}, B (성공 에피소드) {R['chunks_B']}. 회전 차원(3–5)에서 |ã| > 1 인 걸음 비율 {100 * R['rot_abs_gt1_frac']:.2f}%.", "",
          "## AUC (묶음 단위, [95% CI] = (task, 초기 상태) 부트스트랩 2,000번)", "",
          "| 지표 | " + " | ".join(f"t{k}" for k in tasks) + " | 판정 대상 평균 |", "|---|" + "---|" * (len(tasks) + 1)]

    def row(name, r, mean=True):
        by = r["by_task"] if "by_task" in r else r
        L.append(f"| {name} | " + " | ".join(cell(by[k]) if k in by and np.isfinite(by[k]["auc"]) else "–" for k in tasks) + " | " + (cell(r["mean"]) if mean else "–") + " |")

    row("**(i) 5-폴드, 공통 구간, t=0.1 (주 지표)**", R["cv_common_t0.1"])
    row("(ii) task 하나 빼기, 공통 구간, t=0.1", R["loto_common_t0.1"], mean=False)
    for t in (0.5, 0.9):
        row(f"5-폴드, 공통 구간, t={t}", R[f"cv_common_t{t}"])
        row(f"task 하나 빼기, 공통 구간, t={t}", R[f"loto_common_t{t}"], mean=False)
    row("5-폴드, 전체 구간, t=0.1", R["cv_all_t0.1"])
    for _, _, lab in BINS:
        row(f"5-폴드, t_call {lab}, t=0.1", R["cv_bins_t0.1"][lab])
    row("기록용 ① 과거 40걸음만 (5-폴드, 공통 구간, t=0.1)", R["hist_common_t0.1"])
    row("기록용 ② 과거 + 지금 묶음 (5-폴드, 공통 구간, t=0.1)", R["histchunk_common_t0.1"])
    L += ["", "양성/음성 묶음 수 (공통 구간): " + ", ".join(f"t{k} {R['cv_common_t0.1']['by_task'][k]['n_pos']}/{R['cv_common_t0.1']['by_task'][k]['n_neg']}" for k in tasks),
          "구간별 양성/음성: " + "; ".join(f"{lab}: " + ", ".join(f"t{k} {R['cv_bins_t0.1'][lab]['by_task'][k]['n_pos']}/{R['cv_bins_t0.1'][lab]['by_task'][k]['n_neg']}" for k in tasks) for _, _, lab in BINS), ""]
    (res / f"{a.prefix}_auc.md").write_text("\n".join(L))
    json.dump(R, open(res / f"{a.prefix}_auc.json", "w"), indent=1, ensure_ascii=False, default=lambda o: None)

    # ---- 그림: 구간별 AUC ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
        xs = np.arange(len(BINS))
        for k in tasks:
            ys = [R["cv_bins_t0.1"][lab]["by_task"][k] for _, _, lab in BINS]
            y = np.array([v["auc"] if np.isfinite(v["auc"]) else np.nan for v in ys])
            lo = np.array([v["ci"][0] for v in ys]); hi = np.array([v["ci"][1] for v in ys])
            ax.errorbar(xs + 0.06 * (tasks.index(k) - 1.5), y, yerr=[y - lo, hi - y], marker="o", ms=4, lw=1.2, capsize=2,
                        label=f"t{k} ({T[k]['success_eps']}S/{T[k]['fail_eps']}F)" + ("" if k in elig else " *"), alpha=1.0 if k in elig else 0.45)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_xticks(xs, [lab for _, _, lab in BINS]); ax.set_xlabel("t_call (env step of the infer call)"); ax.set_ylabel("AUC (5-fold held-out, t=0.1)")
        ax.set_ylim(0.2, 1.0); ax.legend(fontsize=7, title="task (episodes; * = not eligible)", title_fontsize=7)
        ax.set_title(f"b12 ECG classifier — AUC by segment (main, common window: {main_['auc']:.3f} [{main_['ci'][0]:.3f}, {main_['ci'][1]:.3f}])", fontsize=8)
        fig.tight_layout(); fig.savefig(res / f"{a.prefix}_auc_bins.png")
    except Exception as e:  # noqa: BLE001
        print(f"[auc] 그림 실패: {e!r}")
    print("\n".join(L[:3]))
    print(f"VERDICT {verdict} | main {cell(main_)} | loto " + " ".join(f"t{k}:{cell(R['loto_common_t0.1'][k])}" for k in elig))


if __name__ == "__main__":
    main()
