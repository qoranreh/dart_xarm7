"""[15] (b15) 미는 대신 고르기 — 관문·분류기·최종 표. 관문 기준과 판정 기준은 프롬프트 값으로 고정.

  a1    : 관문 A1 (로봇 없음) — 그 task 안에서 분류기가 가르나. [14] 의 기록용 값 (results/b14_auc.json 의 within_task, P10) 을 그대로 쓴다.
          AUC 점 추정 ≥ 0.55 인 task 만 다음으로. → results/b15_gateA1.json (A1_OK / A1_FAIL)
  clf   : task 마다 분류기 하나 + 관문 A2. 데이터 = b12g_rep_w0_rep1·rep2 의 그 task 100 에피소드 + b15_col_t<K>_rep1..4 200 에피소드 = 300.
          학습 쪽 = 초기 상태 0–24 (150), 확인 쪽 = 25–49 (150, 학습에 안 씀). ecg_clf.py 설정 그대로 (A = 그 task 의 모든 묶음, B = 성공 에피소드의 묶음).
          조건: 학습 쪽 성공·실패 에피소드 각 15개 이상. 관문 A2: 확인 쪽 공통 구간 AUC (t=0.1, 중앙값은 학습 데이터로) ≥ 0.60 이고 95% CI 하한 > 0.50
          (초기 상태 단위 부트스트랩 2,000번). 같이: G = 학습 데이터 공통 구간에서 (성공 에피소드 묶음 평균 점수 − 실패 에피소드 묶음 평균 점수).
          → results/b15_clf_t<K>.npz, b15_clf.json
  gateb : 관문 B — 시험 주행 b15_pilot_t<K> 의 bon_scores 로 Δ = 호출마다 (8개 점수의 최댓값 − 평균) 의 평균. 통과: Δ ≥ 0.5·G. → results/b15_gateB.json
  final : 본 평가 N=1 대 N=8 — 짝 (task, 초기 상태, 반복), task 층화 (task, 초기 상태) 부트스트랩 10,000번 (default_rng(0)), McNemar exact.
          주 비교 = 관문을 통과한 task 합계, 초기 상태 25–49. → results/b15_table.md, b15_summary.json

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/b15_summary.py <a1|clf|gateb|final> ...   (러너 run_b15.sh 가 부른다)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import b12g_summary as G12  # noqa: E402  (pick, rows, paired, rot_frac — 2단계와 같은 짝 비교)

RES = H / "results"
REP_W0 = ["b12g_rep_w0_rep1", "b12g_rep_w0_rep2"]
SPLIT = 25           # 초기 상태 0–24 학습, 25–49 확인·판정
A1_MIN, A2_MIN, MIN_EP_CLF = 0.55, 0.60, 15
T = 0.1


def dump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ---------------------------------------------------------------- 관문 A1
def a1(a):
    w = json.load(open(RES / "b14_auc.json"))["within_task"]
    out, ok = {}, []
    for k in ("5", "7"):
        x = w[k]
        out[k] = {"auc": x["P10"]["auc"], "ci": x["P10"]["ci"], "success_eps": x["success_eps"], "fail_eps": x["fail_eps"],
                  "discordant_inits": x["discordant_inits"], "inits": x["inits_both_reps"], "discordant_frac": x["discordant_frac"],
                  "pass": bool(x["P10"]["auc"] >= A1_MIN), "low_discordance_note": bool(x["discordant_frac"] < 0.05)}
        if out[k]["pass"]:
            ok.append(int(k))
    dump({"source": "results/b14_auc.json within_task (P10; 그 task 의 100 에피소드 5-폴드, 공통 구간, t=0.1)", "threshold": A1_MIN, "tasks": out, "pass_tasks": ok}, RES / "b15_gateA1.json")
    for k, x in out.items():
        print(f"A1 t{k}: AUC {x['auc']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}] ({x['success_eps']}S/{x['fail_eps']}F) {'통과' if x['pass'] else '미달'} (기준 ≥ {A1_MIN}) · "
              f"rep1·rep2 가 갈린 초기 상태 {x['discordant_inits']}/{x['inits']} ({100 * x['discordant_frac']:.0f}%)" + (" — 5% 미만: 결과가 초기 상태로 정해짐, 고를 여지가 작을 수 있음" if x["low_discordance_note"] else ""))
    print("PASS " + " ".join(map(str, ok)))
    print("A1_OK" if ok else "A1_FAIL")


# ---------------------------------------------------------------- 분류기 + 관문 A2
def clf(a):
    import jax

    import ecg_auc as A
    import ecg_clf as C
    import ecg_scene as Sc  # task_split (task 하나로 학습할 때의 검증 분할)
    import ecg_win as Wn

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = jax.jit(C.apply)
    R, ok = {}, []
    for k in a.tasks:
        tags = [G12.pick(t) for t in REP_W0 + [f"b15_col_t{k}_rep{r}" for r in (1, 2, 3, 4)]]
        d = C.load_tags(tags)
        keep = d["task"] == k
        for key in ("X", "t_call", "ep", "hist", "hmask", "task", "success"):
            d[key] = d[key][keep]
        ek = d["ep_task"] == k
        tr_e, ch_e = ek & (d["ep_init"] < SPLIT), ek & (d["ep_init"] >= SPLIT)
        n = {"train_success": int(d["ep_success"][tr_e].sum()), "train_fail": int((~d["ep_success"][tr_e]).sum()),
             "check_success": int(d["ep_success"][ch_e].sum()), "check_fail": int((~d["ep_success"][ch_e]).sum())}
        R[k] = {"tags": tags, "episodes": int(ek.sum()), **n}
        if min(n["train_success"], n["train_fail"]) < MIN_EP_CLF:
            R[k]["stop"] = f"학습 쪽 성공 {n['train_success']} / 실패 {n['train_fail']} — 각 {MIN_EP_CLF}개 미만"
            print(f"CLF t{k}: {R[k]['stop']} → 이 task 는 멈춤 (더 모을지는 사용자가 정함)")
            continue
        groups = sorted({int(g) for g in d["group"][tr_e]})
        path = RES / f"b15_clf_t{k}.npz"
        if path.exists():
            p, info = C.load_npz(path), {"cached": True}
        else:
            with Sc.task_split():
                p, info = C.train(d, groups, "chunk", name=f"b15_clf_t{k}")
            C.save_npz(path, p)
        eps = np.random.default_rng(A.EPS_SEED).standard_normal(d["X"].shape).astype(np.float32)
        s = np.asarray(f(p, (1.0 - T) * d["X"] + T * eps, np.full(len(d["X"]), T, np.float32)), np.float32)
        init = d["ep_init"][d["ep"]]
        med = float(np.median(d["ep_steps"][tr_e & d["ep_success"]]))  # 공통 구간 경계 = 학습 데이터의 성공 길이 중앙값
        cm = d["t_call"] < med
        tr_c, ch_c = init < SPLIT, init >= SPLIT
        # 관문 A2: 확인 쪽 (초기 상태 25–49), 초기 상태 단위 부트스트랩
        B = Wn.Boot(dict(d, ep_task=np.where(ch_e, d["ep_task"], -1)))  # 확인 쪽 초기 상태 25개만 다시 뽑는다
        val, b, npn = B.task(d, s, cm & ch_c, k)
        ci = Wn.ci(b)
        tr_auc = Wn.Boot(dict(d, ep_task=np.where(tr_e, d["ep_task"], -1))).task(d, s, cm & tr_c, k)[0]
        gap = float(s[cm & tr_c & d["success"]].mean() - s[cm & tr_c & ~d["success"]].mean())
        gap_check = float(s[cm & ch_c & d["success"]].mean() - s[cm & ch_c & ~d["success"]].mean())
        passed = bool(val >= A2_MIN and ci[0] > 0.50)
        R[k].update({"clf": str(path), "train": {x: info.get(x) for x in ("A_train", "B_train", "A_val", "B_val", "best_step", "best_val_loss", "sec", "cached")},
                     "median_success_steps_train": med, "a2_auc_check": val, "a2_ci": ci, "a2_n_pos_neg": list(npn), "auc_train_side": tr_auc,
                     "G_score_gap_train_common": gap, "score_gap_check_common": gap_check, "a2_pass": passed})
        print(f"CLF t{k}: 300 에피소드 (학습 쪽 성공 {n['train_success']} / 실패 {n['train_fail']}, 확인 쪽 성공 {n['check_success']} / 실패 {n['check_fail']}) · "
              f"A2 확인 쪽 AUC {val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {'통과' if passed else '미달'} (기준 ≥ {A2_MIN}, 하한 > 0.50) · 학습 쪽 AUC {tr_auc:.3f} · G {gap:+.3f} · 중앙값 {med:.0f}")
        if passed:
            ok.append(k)
    dump({"tasks": R, "pass_tasks": ok, "job": os.environ.get("PBS_JOBID", "")}, RES / "b15_clf.json")
    print("PASS " + " ".join(map(str, ok)))
    print("A2_OK" if ok else "A2_FAIL")


# ---------------------------------------------------------------- 관문 B
def gateb(a):
    cj = json.load(open(RES / "b15_clf.json"))["tasks"]
    R, ok = {}, []
    for k in a.tasks:
        tag = G12.pick(f"b15_pilot_t{k}")
        z = np.load(RES / tag / "chunks.npz")
        S = z["bon_scores"].astype(np.float64)
        assert S.ndim == 2 and S.shape[1] == 8, S.shape
        d_call = S.max(1) - S.mean(1)
        gap = cj[str(k)]["G_score_gap_train_common"]
        delta = float(d_call.mean())
        by_t = {int(t): float(d_call[z["t_call"] == t].mean()) for t in sorted(set(z["t_call"].tolist()))}
        passed = bool(delta >= 0.5 * gap)
        R[k] = {"tag": tag, "calls": int(len(S)), "episodes": int(len(z["task_id"])), "success": int(z["success"].sum()), "delta": delta, "G": gap, "ratio": delta / gap if gap else float("nan"),
                "std8_mean": float(S.std(1).mean()), "picked_minus_mean": float((S[np.arange(len(S)), z["bon_pick"]] - S.mean(1)).mean()),
                "delta_by_t_call": by_t, "pass": passed}
        print(f"GATEB t{k}: Δ {delta:.3f} (8개 점수 최댓값 − 평균, 호출 {len(S)}개) vs G {gap:.3f} → Δ/G {R[k]['ratio']:.2f} {'통과' if passed else '미달'} (기준 Δ ≥ 0.5·G) · "
              f"8개 표준편차 평균 {R[k]['std8_mean']:.3f} · 시험 주행 성공 {R[k]['success']}/{R[k]['episodes']}")
        if passed:
            ok.append(k)
    dump({"tasks": R, "pass_tasks": ok}, RES / "b15_gateB.json")
    print("PASS " + " ".join(map(str, ok)))
    print("B_OK" if ok else "B_FAIL")


# ---------------------------------------------------------------- 최종
def final(a):
    pp = G12.pp
    tasks, reps = a.tasks, (1, 2, 3, 4)
    n1 = {k: [G12.rows(G12.pick(f"b15_t{k}_n1_rep{r}")) for r in reps] for k in tasks}
    n8 = {k: [G12.rows(G12.pick(f"b15_t{k}_n8_rep{r}")) for r in reps] for k in tasks}
    sub = lambda d, lo, hi: {key: v for key, v in d.items() if lo <= key[1] < hi}

    def cmp(ts, lo, hi):
        a_ = [{key: v for k in ts for key, v in sub(n1[k][i], lo, hi).items()} for i in range(len(reps))]
        b_ = [{key: v for k in ts for key, v in sub(n8[k][i], lo, hi).items()} for i in range(len(reps))]
        return G12.paired(a_, b_)

    R = {"tasks": tasks, "main_25_49": cmp(tasks, SPLIT, 50), "seen_0_24": cmp(tasks, 0, SPLIT), "all_0_49": cmp(tasks, 0, 50),
         "by_task": {k: {"25_49": cmp([k], SPLIT, 50), "0_24": cmp([k], 0, SPLIT), "all": cmp([k], 0, 50)} for k in tasks}}
    P = R["main_25_49"]
    lo, hi = P["ci_pp"]
    verdict = "효과 있음 (H1)" if lo > 0 else "해로움" if hi < 0 else "효과 확인 못 함 (H2)"
    R["verdict"] = verdict
    # 고른 후보의 점수 이득, bon_pick 분포, 회전 |ã|>1
    bon = {}
    for k in tasks:
        S, pk, rot1, rot8 = [], [], [], []
        for r in reps:
            z = np.load(RES / G12.pick(f"b15_t{k}_n8_rep{r}") / "chunks.npz")
            S.append(z["bon_scores"].astype(np.float64)); pk.append(z["bon_pick"]); rot8.append(np.abs(z["actions_norm"][..., 3:6]) > 1)
            rot1.append(np.abs(np.load(RES / G12.pick(f"b15_t{k}_n1_rep{r}") / "chunks.npz")["actions_norm"][..., 3:6]) > 1)
        S, pk = np.concatenate(S), np.concatenate(pk)
        bon[k] = {"calls": int(len(S)), "picked_minus_mean": float((S.max(1) - S.mean(1)).mean()), "std8_mean": float(S.std(1).mean()),
                  "pick_hist": np.bincount(pk, minlength=8).tolist(), "rot_gt1_n1": float(np.concatenate(rot1).mean()), "rot_gt1_n8": float(np.concatenate(rot8).mean())}
    R["bon"] = bon
    # 참고 계산: t1·t3 는 그대로 (b12g 대조군), t5·t7 만 N=8 로 (통과 못 한 task 는 b12g 대조군 값)
    ctrl = {t: sum(sum(v for key, v in G12.rows(tag).items() if key[0] == t) for tag in REP_W0) for t in (1, 3, 5, 7)}
    rate = {t: ctrl[t] / 100 for t in ctrl}
    mix8, mix1 = dict(rate), dict(rate)
    for k in tasks:
        mix8[k] = R["by_task"][k]["all"]["sel"] / R["by_task"][k]["all"]["n_pairs"]
        mix1[k] = R["by_task"][k]["all"]["w0"] / R["by_task"][k]["all"]["n_pairs"]
    R["reference_mix"] = {"b12g_control_pct": 100 * float(np.mean(list(rate.values()))), "with_n1_here_pct": 100 * float(np.mean(list(mix1.values()))),
                          "with_n8_pct": 100 * float(np.mean(list(mix8.values()))), "per_task_control": ctrl}
    gates = {x: json.load(open(RES / f"b15_{x}.json")) for x in ("gateA1", "clf", "gateB") if (RES / f"b15_{x}.json").exists()}
    R["gates"] = {x: g.get("pass_tasks") for x, g in gates.items()}
    R["job"] = os.environ.get("PBS_JOBID", "")
    dump(R, RES / "b15_summary.json")
    row = lambda name, x: f"| {name} | {x['w0']}/{x['n_pairs']} ({100 * x['w0'] / x['n_pairs']:.1f}%) | {x['sel']}/{x['n_pairs']} ({100 * x['sel'] / x['n_pairs']:.1f}%) | {pp(x['diff_pp'])} [{pp(x['ci_pp'][0])}, {pp(x['ci_pp'][1])}] | {x['mcnemar_p']:.3g} |"
    L = ["# [15] (b15) 미는 대신 고르기 — 본 평가 (N=1 대 N=8)", "",
         f"판정: **{verdict}** — 주 비교 (관문을 통과한 task {tasks} 합계, 초기 상태 25–49): (N=8 − N=1) = **{pp(P['diff_pp'])}%p [95% CI {pp(lo)}, {pp(hi)}]**, McNemar exact p = {P['mcnemar_p']:.3g}", "",
         "| 비교 | N=1 (대조군) | N=8 (점수 최고를 실행) | 차이 (%p) [95% CI] | McNemar p |", "|---|---|---|---|---|",
         row(f"**주 비교: t{'·t'.join(map(str, tasks))} 합계, 초기 상태 25–49 (분류기가 못 본 것)**", P), row("합계, 초기 상태 0–24 (분류기 학습에 쓴 것; 기록)", R["seen_0_24"]), row("합계, 초기 상태 0–49 (기록)", R["all_0_49"])]
    for k in tasks:
        L += [row(f"t{k}, 25–49 (기록)", R["by_task"][k]["25_49"]), row(f"t{k}, 0–24 (기록)", R["by_task"][k]["0_24"])]
    L += ["", "task 별 차이와 초기 상태 0–24 의 차이는 기록만 하고 판정에 쓰지 않는다. CI = task 층화, (task, 초기 상태) 단위 짝 부트스트랩 10,000번 (default_rng(0)). 짝 = (task, 초기 상태, 반복).", "",
          "## 고르기가 실제로 한 일 (N=8 실행)", "", "| task | 호출 | 고른 후보의 점수 이득 (최댓값 − 8개 평균) | 8개 점수 표준편차 | 고른 후보 번호 분포 (0–7) | 회전 \\|ã\\|>1 (N=1 / N=8) |", "|---|---|---|---|---|---|"]
    for k in tasks:
        b = bon[k]
        L.append(f"| t{k} | {b['calls']} | {b['picked_minus_mean']:.3f} | {b['std8_mean']:.3f} | {' '.join(map(str, b['pick_hist']))} | {100 * b['rot_gt1_n1']:.2f}% / {100 * b['rot_gt1_n8']:.2f}% |")
    m = R["reference_mix"]
    L += ["", f"참고 계산 (보고 task 4개 평균): b12g 대조군 {m['b12g_control_pct']:.1f}% → t5·t7 을 이번 N=1 로 바꾸면 {m['with_n1_here_pct']:.1f}%, N=8 로 바꾸면 {m['with_n8_pct']:.1f}% "
          f"(t1·t3 는 b12g 대조군 그대로 {m['per_task_control'][1]}·{m['per_task_control'][3]}/100; 초기 상태 0–49 전체).", ""]
    (RES / "b15_table.md").write_text("\n".join(L))
    print("\n".join(L[2:9]))
    print(f"VERDICT {verdict} | 주 비교 {pp(P['diff_pp'])}%p [{pp(lo)}, {pp(hi)}] | N=1 {P['w0']}/{P['n_pairs']} N=8 {P['sel']}/{P['n_pairs']} | McNemar p {P['mcnemar_p']:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("a1")
    c = sp.add_parser("clf"); c.add_argument("--tasks", nargs="+", type=int, required=True); c.add_argument("--out", required=True)
    b = sp.add_parser("gateb"); b.add_argument("--tasks", nargs="+", type=int, required=True)
    f = sp.add_parser("final"); f.add_argument("--tasks", nargs="+", type=int, required=True)
    a = ap.parse_args()
    {"a1": a1, "clf": clf, "gateb": gateb, "final": final}[a.cmd](a)
