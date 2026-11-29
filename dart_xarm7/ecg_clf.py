"""[12] DART + ECG 1단계 — 분류기 ℓ_φ(x_t, t): 노이즈를 섞은 0.5초 행동 묶음(10×7, 정규화 공간)만 보고 성공 쪽인지 가른다.

구조·학습 설정은 프롬프트 값으로 고정 (AUC 를 보고 바꾸지 않는다):
  걸음마다 7→128 선형 + 위치 임베딩 10개 + t 임베딩(사인·코사인 → MLP) → transformer 블록 4개 (폭 128, 헤드 4, MLP 4배, pre-LN)
  → (마지막 LN) → 평균 → 선형 → 스칼라.  이미지·지시문·state·task 정보는 넣지 않는다.
  데이터: A = θ* 가 낸 모든 묶음 (라벨 0), B = 성공 에피소드의 묶음 (라벨 1), logistic loss. 배치 512 = A 256 + B 256,
          A·B 각각에서 task 를 균등하게 고른 뒤 그 task 의 묶음을 균등하게 뽑는다 (가중 추출로 구현).
  노이즈: t ~ U(0,1), ε ~ N(0,I), x_t = (1−t)·x_0 + t·ε  (openpi pi0.py 와 같은 규약: t=1 이 노이즈).
  학습: AdamW lr 3e-4, weight decay 0.01 (전 파라미터), 최대 20,000 스텝. 학습 쪽 (task, 초기 상태) 묶음의 10% (task 마다) 를 떼어
        1,000 스텝마다 검증 loss (고정 표본 8×512) 를 보고 가장 낮은 지점의 가중치를 쓴다. 시드 0.
기록용 변형 (판정에 쓰지 않음): mode=hist (직전 실행 40걸음만, 깨끗한 값 + 마스크), mode=hist+chunk (과거 + 지금 묶음).

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/ecg_clf.py --tags b12_cal_dart_rep1 b12_cal_dart_rep2 \
      --out $DART_ROOT/b12/clf --final ~/hayeon/dart_xarm7/results/b12_clf_final.npz
  → <out>/{fold0..4, loto_t<k>, hist_fold*, histchunk_fold*, final}.npz + train_log.json + splits.json  (평가는 ecg_auc.py)
serve_ecg.py 는 apply() 와 load_npz() 만 가져다 쓴다 (--clf <npz>).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time

import numpy as np

D, HEADS, NBLOCK, MLP_MULT = 128, 4, 4, 4
H, ADIM, HIST, REPLAN = 10, 7, 40, 5
LR, WD, BATCH, MAX_STEPS, EVAL_EVERY, VAL_FRAC, VAL_BATCHES, SEED = 3e-4, 0.01, 512, 20_000, 1_000, 0.10, 8, 0
NFOLD, MIN_EP = 5, 8  # 5-폴드, 판정 대상 task = 실패·성공 에피소드가 각각 8개 이상
MODES = ("chunk", "hist", "hist+chunk")
RESULTS = pathlib.Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- 모델 (순수 JAX, 파라미터 = dict)
def init(seed: int = 0, mode: str = "chunk") -> dict:
    rng = np.random.default_rng(seed)

    def dense(i, o):
        lim = math.sqrt(6.0 / (i + o))  # Glorot uniform
        return {"w": rng.uniform(-lim, lim, (i, o)).astype(np.float32), "b": np.zeros(o, np.float32)}

    def ln():
        return {"g": np.ones(D, np.float32), "b": np.zeros(D, np.float32)}

    p = {}
    if "chunk" in mode:
        p["in"] = dense(ADIM, D)
        p["pos"] = (0.02 * rng.standard_normal((H, D))).astype(np.float32)
    if "hist" in mode:
        p["hist_in"] = dense(ADIM + 1, D)  # 행동 7 + 마스크 1
        p["hist_pos"] = (0.02 * rng.standard_normal((HIST, D))).astype(np.float32)
    p["t1"], p["t2"] = dense(D, D), dense(D, D)
    p["blocks"] = {str(i): {"ln1": ln(), "attn": {k: dense(D, D) for k in "qkvo"}, "ln2": ln(),
                            "mlp1": dense(D, MLP_MULT * D), "mlp2": dense(MLP_MULT * D, D)} for i in range(NBLOCK)}
    p["ln_f"] = ln()
    p["head"] = dense(D, 1)
    return p


def n_params(p) -> int:
    return int(sum(np.size(v) for v in flatten(p).values()))


def flatten(p, pre=""):
    out = {}
    for k, v in p.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{pre}{k}/"))
        else:
            out[f"{pre}{k}"] = v
    return out


def unflatten(flat):
    p = {}
    for k, v in flat.items():
        d = p
        *path, last = k.split("/")
        for s in path:
            d = d.setdefault(s, {})
        d[last] = v
    return p


def save_npz(path, p):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v, np.float32) for k, v in flatten(p).items()})


def load_npz(path) -> dict:
    with np.load(path) as z:
        return unflatten({k: z[k] for k in z.files})


def apply(p, x, t, hist=None, hist_mask=None):
    """ℓ_φ: x (B,10,7) 노이즈 섞인 묶음, t (B,) → (B,) 로짓. hist (B,40,7)·hist_mask (B,40) 는 변형에서만.
    p 가 {"fake_dim0": …} 이면 단위 시험용 가짜 분류기 ℓ(x) = 0번 차원의 10걸음 평균."""
    import jax
    import jax.numpy as jnp

    if "fake_dim0" in p:
        return jnp.mean(x[..., 0], axis=-1)

    def dense(q, h):
        return h @ q["w"] + q["b"]

    def ln(q, h):
        m = jnp.mean(h, -1, keepdims=True)
        v = jnp.mean(jnp.square(h - m), -1, keepdims=True)
        return (h - m) * jax.lax.rsqrt(v + 1e-6) * q["g"] + q["b"]

    toks = []
    if "hist_in" in p:
        toks.append(dense(p["hist_in"], jnp.concatenate([hist, hist_mask[..., None]], -1)) + p["hist_pos"])
    if "in" in p:
        toks.append(dense(p["in"], x) + p["pos"])
    h = jnp.concatenate(toks, axis=1)
    # t 임베딩: openpi posemb_sincos 와 같은 식 (min_period 4e-3, max_period 4.0) → MLP
    period = 4e-3 * (4.0 / 4e-3) ** jnp.linspace(0.0, 1.0, D // 2)
    ang = t[:, None] / period * (2 * jnp.pi)
    te = dense(p["t2"], jax.nn.swish(dense(p["t1"], jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], -1))))
    h = h + te[:, None, :]
    b, n, _ = h.shape
    dh = D // HEADS
    for i in range(NBLOCK):
        q = p["blocks"][str(i)]
        y = ln(q["ln1"], h)
        qq, kk, vv = (dense(q["attn"][c], y).reshape(b, n, HEADS, dh).transpose(0, 2, 1, 3) for c in "qkv")
        a = jax.nn.softmax(qq @ kk.transpose(0, 1, 3, 2) / math.sqrt(dh), axis=-1)
        h = h + dense(q["attn"]["o"], (a @ vv).transpose(0, 2, 1, 3).reshape(b, n, D))
        h = h + dense(q["mlp2"], jax.nn.gelu(dense(q["mlp1"], ln(q["ln2"], h))))
    return dense(p["head"], jnp.mean(ln(p["ln_f"], h), axis=1))[:, 0]


# ---------------------------------------------------------------- 데이터
def load_tags(tags, results=RESULTS) -> dict:
    """results/<태그>/chunks.npz 들을 이어 붙인다. 묶음 단위 배열(X, hist, hmask, t_call, ep) + 에피소드 단위 배열(ep_*)."""
    X, tc, ep, e_task, e_init, e_rep, e_succ, e_steps = [], [], [], [], [], [], [], []
    for r, tag in enumerate(tags):
        with np.load(pathlib.Path(results) / tag / "chunks.npz") as z:
            X.append(z["actions_norm"].astype(np.float32))
            tc.append(z["t_call"].astype(np.int32))
            ep.append(z["ep_index"].astype(np.int32) + len(np.concatenate(e_task)) if e_task else z["ep_index"].astype(np.int32))
            e_task.append(z["task_id"].astype(np.int32))
            e_init.append(z["episode"].astype(np.int32))
            e_succ.append(z["success"].astype(bool))
            e_steps.append(z["steps"].astype(np.int32))
            e_rep.append(np.full(len(z["task_id"]), r, np.int32))
    d = {"X": np.concatenate(X), "t_call": np.concatenate(tc), "ep": np.concatenate(ep), "ep_task": np.concatenate(e_task),
         "ep_init": np.concatenate(e_init), "ep_rep": np.concatenate(e_rep), "ep_success": np.concatenate(e_succ),
         "ep_steps": np.concatenate(e_steps), "tags": list(tags)}
    n = len(d["X"])
    assert d["X"].shape == (n, H, ADIM) and len(d["t_call"]) == n and len(d["ep"]) == n
    # 과거 문맥: 그 호출 직전에 실제로 실행한 40걸음 = 앞선 호출들의 앞 5걸음을 이어 붙인 것 (모자라면 0 + 마스크 0)
    hist, hm = np.zeros((n, HIST, ADIM), np.float32), np.zeros((n, HIST), np.float32)
    for e in range(len(d["ep_task"])):
        idx = np.flatnonzero(d["ep"] == e)
        idx = idx[np.argsort(d["t_call"][idx], kind="stable")]
        assert np.array_equal(d["t_call"][idx], REPLAN * np.arange(len(idx))), f"ep {e}: t_call 이 5 간격이 아님"
        done = d["X"][idx][:, :REPLAN].reshape(-1, ADIM)  # 실행된 걸음 (호출 순서)
        for j, i in enumerate(idx):
            past = done[max(0, REPLAN * j - HIST): REPLAN * j]
            if len(past):
                hist[i, -len(past):], hm[i, -len(past):] = past, 1.0
    d["hist"], d["hmask"] = hist, hm
    d["task"], d["success"] = d["ep_task"][d["ep"]], d["ep_success"][d["ep"]]
    d["group"] = d["ep_task"] * 1000 + d["ep_init"]  # (task, 초기 상태) — rep1·rep2 가 같은 묶음
    return d


def eligible_tasks(d) -> list[int]:
    out = []
    for k in sorted(set(d["ep_task"].tolist())):
        s = d["ep_success"][d["ep_task"] == k]
        if s.sum() >= MIN_EP and (~s).sum() >= MIN_EP:
            out.append(int(k))
    return out


def make_folds(d, seed=SEED) -> dict[int, int]:
    """(task, 초기 상태) 묶음 → 폴드 0..4. task 마다 초기 상태를 섞어 고르게 나눈다 (rep1·rep2 는 같은 폴드)."""
    rng, fold = np.random.default_rng(seed), {}
    for k in sorted(set(d["ep_task"].tolist())):
        g = np.unique(d["group"][d["ep_task"] == k])
        for j, x in enumerate(rng.permutation(g)):
            fold[int(x)] = j % NFOLD
    return fold


def split_val(d, train_groups, seed=SEED):
    """학습 쪽 묶음의 10% 를 task 마다 떼어 검증용으로. → (train_groups, val_groups)"""
    rng, tr, va = np.random.default_rng(seed), [], []
    for k in sorted({int(g) // 1000 for g in train_groups}):
        g = rng.permutation(sorted(int(x) for x in train_groups if int(x) // 1000 == k))
        nv = max(1, round(VAL_FRAC * len(g)))
        va += g[:nv].tolist()
        tr += g[nv:].tolist()
    return sorted(tr), sorted(va)


def _logw(d, groups, only_success):
    """가중 추출용 log 확률: 집합(A = 전체, B = 성공 에피소드) 안에서 task 균등 → 그 task 의 묶음 균등. 집합 밖은 −inf."""
    ep_group = d["group"]
    m = np.isin(ep_group[d["ep"]], np.asarray(groups))
    if only_success:
        m &= d["success"]
    w = np.zeros(len(m), np.float64)
    tasks = sorted(set(d["task"][m].tolist()))
    for k in tasks:
        mk = m & (d["task"] == k)
        w[mk] = 1.0 / (len(tasks) * mk.sum())
    assert tasks and abs(w.sum() - 1.0) < 1e-9
    return np.where(w > 0, np.log(np.maximum(w, 1e-300)), -np.inf).astype(np.float32), int(m.sum()), tasks


# ---------------------------------------------------------------- 학습
_TRAIN_FN = {}


def _train_fns(mode):
    """모드마다 한 번만 컴파일 (데이터·가중치는 인자로 넘겨 폴드가 바뀌어도 다시 컴파일하지 않음)."""
    if mode in _TRAIN_FN:
        return _TRAIN_FN[mode]
    import jax
    import jax.numpy as jnp
    import optax

    opt = optax.adamw(LR, weight_decay=WD)

    def batch(key, X, HI, HM, lwA, lwB):
        ka, kb, kt, ke = jax.random.split(key, 4)
        idx = jnp.concatenate([jax.random.categorical(ka, lwA, shape=(BATCH // 2,)), jax.random.categorical(kb, lwB, shape=(BATCH // 2,))])
        y = jnp.concatenate([jnp.zeros(BATCH // 2), jnp.ones(BATCH // 2)])
        t = jax.random.uniform(kt, (BATCH,))
        x0 = X[idx]
        xt = (1.0 - t)[:, None, None] * x0 + t[:, None, None] * jax.random.normal(ke, x0.shape)
        return xt, t, HI[idx], HM[idx], y

    def loss_fn(p, key, X, HI, HM, lwA, lwB):
        xt, t, hi, hm, y = batch(key, X, HI, HM, lwA, lwB)
        return jnp.mean(optax.sigmoid_binary_cross_entropy(apply(p, xt, t, hi, hm), y))

    @jax.jit
    def run(p, st, key, X, HI, HM, lwA, lwB):  # EVAL_EVERY 스텝
        def body(c, k):
            p, st = c
            l, g = jax.value_and_grad(loss_fn)(p, k, X, HI, HM, lwA, lwB)
            up, st = opt.update(g, st, p)
            return (optax.apply_updates(p, up), st), l
        (p, st), ls = jax.lax.scan(body, (p, st), jax.random.split(key, EVAL_EVERY))
        return p, st, jnp.mean(ls)

    @jax.jit
    def val(p, key, X, HI, HM, lwA, lwB):  # 고정 표본 (같은 key) → 스텝 사이에 비교 가능
        return jnp.mean(jax.vmap(lambda k: loss_fn(p, k, X, HI, HM, lwA, lwB))(jax.random.split(key, VAL_BATCHES)))

    _TRAIN_FN[mode] = (opt, run, val)
    return _TRAIN_FN[mode]


def train(d, groups, mode="chunk", seed=SEED, max_steps=MAX_STEPS, name=""):
    """groups (학습에 쓸 (task, 초기 상태) 묶음) 로 학습 → (검증 loss 가 가장 낮은 지점의 가중치, 기록 dict)"""
    import jax
    import jax.numpy as jnp

    tr, va = split_val(d, groups, seed)
    (lwA, nA, tA), (lwB, nB, tB) = _logw(d, tr, False), _logw(d, tr, True)
    (vwA, vA, _), (vwB, vB, vtB) = _logw(d, va, False), _logw(d, va, True)
    opt, run, val = _train_fns(mode)
    X, HI, HM = jnp.asarray(d["X"]), jnp.asarray(d["hist"]), jnp.asarray(d["hmask"])
    p = jax.tree.map(jnp.asarray, init(seed, mode))
    st = opt.init(p)
    key, vkey = jax.random.key(seed), jax.random.key(seed + 10_000)
    best, best_p, hist, t0 = (math.inf, 0), p, [], time.time()
    for s in range(EVAL_EVERY, max_steps + 1, EVAL_EVERY):
        key, k = jax.random.split(key)
        p, st, tl = run(p, st, k, X, HI, HM, lwA, lwB)
        vl = float(val(p, vkey, X, HI, HM, vwA, vwB))
        hist.append((s, round(float(tl), 5), round(vl, 5)))
        if vl < best[0]:
            best, best_p = (vl, s), p
    info = {"name": name, "mode": mode, "seed": seed, "n_params": n_params(init(seed, mode)), "train_groups": len(tr), "val_groups": len(va),
            "A_train": nA, "B_train": nB, "A_val": vA, "B_val": vB, "tasks_A": tA, "tasks_B": tB, "val_tasks_B": vtB,
            "best_step": best[1], "best_val_loss": round(best[0], 5), "final_train_loss": hist[-1][1], "curve": hist,
            "sec": round(time.time() - t0, 1)}
    print(f"[clf] {name:16s} mode={mode:10s} A/B train {nA}/{nB} val {vA}/{vB} | best step {best[1]} val {best[0]:.4f} "
          f"| last train {hist[-1][1]:.4f} val {hist[-1][2]:.4f} | {info['sec']:.0f}s", flush=True)
    return jax.tree.map(np.asarray, best_p), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="폴드별 가중치를 둘 폴더 (잡 로컬, 휘발)")
    ap.add_argument("--final", required=True, help="전체 데이터로 학습한 최종 분류기 npz (git 에 포함)")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_tags(a.tags, a.results)
    fold = make_folds(d)
    groups = sorted(fold)
    elig = eligible_tasks(d)
    print(f"[clf] 묶음 {len(d['X'])} (성공 에피소드의 묶음 {int(d['success'].sum())}), 에피소드 {len(d['ep_task'])}, (task, 초기 상태) {len(groups)}, "
          f"판정 대상 task {elig}, 파라미터 {n_params(init())} (chunk) / {n_params(init(0, 'hist'))} (hist) / {n_params(init(0, 'hist+chunk'))} (hist+chunk)", flush=True)
    logs = []

    def fit(name, grp, mode="chunk"):
        p, info = train(d, grp, mode, max_steps=a.max_steps, name=name)
        save_npz(out / f"{name}.npz", p)
        logs.append(info)
        return p

    for f in range(NFOLD):  # (i) 5-폴드
        fit(f"fold{f}", [g for g in groups if fold[g] != f])
    for k in elig:  # (ii) task 하나 빼기
        fit(f"loto_t{k}", [g for g in groups if g // 1000 != k])
    for mode, pre in (("hist", "hist"), ("hist+chunk", "histchunk")):  # 기록용 변형
        for f in range(NFOLD):
            fit(f"{pre}_fold{f}", [g for g in groups if fold[g] != f], mode)
    save_npz(a.final, fit("final", groups))  # 다음 단계용 (전체 데이터, 같은 학습 절차)
    cfg = {"D": D, "HEADS": HEADS, "NBLOCK": NBLOCK, "MLP_MULT": MLP_MULT, "H": H, "ADIM": ADIM, "HIST": HIST, "lr": LR, "wd": WD, "batch": BATCH,
           "max_steps": a.max_steps, "eval_every": EVAL_EVERY, "val_frac": VAL_FRAC, "val_batches": VAL_BATCHES, "seed": SEED,
           "noise": "t~U(0,1), eps~N(0,I), x_t=(1-t)x0+t*eps (t=1 노이즈)", "labels": "B(성공 에피소드의 묶음)=1, A(모든 묶음)=0",
           "tags": a.tags, "n_params_chunk": n_params(init()), "eligible_tasks": elig, "job": os.environ.get("PBS_JOBID", "")}
    json.dump({"config": cfg, "fold": {str(k): v for k, v in fold.items()}, "runs": logs}, open(out / "train_log.json", "w"), indent=1)
    json.dump({"config": cfg, "runs": [{k: v for k, v in r.items() if k != "curve"} for r in logs]},
              open(pathlib.Path(a.final).with_suffix(".json"), "w"), indent=1, ensure_ascii=False)
    print(f"[clf] 끝: {len(logs)}개 학습, 최종 {a.final}", flush=True)


if __name__ == "__main__":
    main()
