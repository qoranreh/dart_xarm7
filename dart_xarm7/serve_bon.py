"""[15] (b15) 미는 대신 고르기 — θ* 가 낸 후보 묶음 N개 중 분류기 점수가 가장 높은 것을 실행하는 websocket 정책 서버.

serve_ckpt.py 와 같은 create_trained_policy 경로. serve_ecg.py 에서 가져온 것은 actions_norm 반환과 --seed 뿐이고, 가이던스 (기울기) 는 없다.
가중치도 샘플링도 그대로 두고, 낸 후보 중 하나를 고르기만 한다.
  --n <int> (기본 1) : 같은 관측을 N번 복제해 배치 N 으로 sample_actions 를 한 번 부른다
                       (models/pi0.py 의 sample_actions 는 batch_size = observation.state.shape[0], 노이즈 (배치, 10, 32).
                        policies/policy.py 의 Policy.infer 는 배치 1 을 만들고 [0] 만 꺼내므로 여기서 같은 순서로 다시 구현한다)
  --clf <npz>        : ecg_clf.py 가 저장한 분류기. 없으면 채점하지 않고 후보 0 을 쓴다
  점수: 후보 i 의 정규화 공간 묶음 x_i (10×7) 에 대해 s_i = ℓ_φ((1 − 0.1)·x_i + 0.1·ε, t=0.1). ε 는 호출마다 한 번 뽑아 N개 후보에 똑같이 쓴다
        (ecg_auc.py 의 t=0.1 채점과 같은 식. ε 는 서버의 numpy 난수 default_rng(10000 + seed))
  고르기: s_i 가 가장 큰 후보의 출력을 그대로 응답 ("actions" 는 기존 output transform 을 거친 값). 응답에 actions_norm, bon_scores (N개), bon_pick 을 더한다.
  --n 1 이면 샘플러 호출이 Policy.infer 와 같다 (같은 jit 함수, 같은 key, 배치 1) → serve_ckpt.py 와 같은 "actions".

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/serve_bon.py --config pi05_libero --dir <ckpt> --port 9100 [--seed 1] [--clf <npz>] [--n 8]
  단위 시험 (STOP1 1~4번, 로봇 없음): ... serve_bon.py --config pi05_libero --dir <ckpt> --clf <npz> --selftest <out.json>
"""
import copy
import dataclasses
import json
import logging
import os
import socket
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.training import config as _config
from openpi_client import base_policy as _base_policy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_clf  # noqa: E402

ADIM = 7
T_SCORE = 0.1


@dataclasses.dataclass
class Args:
    config: str
    dir: str
    port: int = 9100
    seed: int = 0
    clf: str | None = None       # 없으면 채점하지 않음 (후보 0 을 실행)
    n: int = 1                   # 후보 수
    selftest: str | None = None  # 지정하면 서버를 띄우지 않고 단위 시험 결과를 이 json 에 쓴다


class BonPolicy(_base_policy.BasePolicy):
    """openpi Policy 를 감싸 후보 N개를 뽑고 (배치 N) 분류기 점수가 가장 높은 것을 고른다."""

    def __init__(self, policy, clf: dict | None, n: int, seed: int):
        self._policy, self._n = policy, int(n)
        self._clf = None if clf is None else jax.tree.map(jnp.asarray, clf)
        self._score = jax.jit(ecg_clf.apply)
        self._eps_rng = np.random.default_rng(10_000 + seed)

    def infer(self, obs: dict, *, noise=None, eps=None, return_all=False) -> dict:
        pol, n = self._policy, self._n
        # Policy.infer 와 같은 순서 (입력 변환 → 배치 → key 가르기 → 샘플링 → 출력 변환). 다른 것은 배치가 N 이라는 것뿐
        inputs = pol._input_transform(jax.tree.map(lambda x: x, obs))
        inputs = jax.tree.map(lambda x: jnp.repeat(jnp.asarray(x)[np.newaxis, ...], n, axis=0), inputs)
        pol._rng, key = jax.random.split(pol._rng)
        kw = dict(pol._sample_kwargs)
        if noise is not None:
            kw["noise"] = jnp.asarray(noise)  # (N, 10, 32)
        observation = _model.Observation.from_dict(inputs)
        t0 = time.monotonic()
        acts = np.asarray(pol._sample_actions(key, observation, **kw))  # (N, 10, 32) 정규화 공간
        t_model = time.monotonic() - t0
        cand = acts[:, :, :ADIM].astype(np.float32)
        scores, pick = None, 0
        if self._clf is not None:
            e = self._eps_rng.standard_normal((cand.shape[1], ADIM)).astype(np.float32) if eps is None else np.asarray(eps, np.float32)
            xt = (1.0 - T_SCORE) * cand + T_SCORE * e[None]
            scores = np.asarray(self._score(self._clf, jnp.asarray(xt), jnp.full((n,), T_SCORE, jnp.float32)), np.float32)
            pick = int(np.argmax(scores))
        out = pol._output_transform({"state": np.asarray(inputs["state"][pick]), "actions": acts[pick]})
        out["actions_norm"] = cand[pick]
        if scores is not None:
            out["bon_scores"], out["bon_pick"] = scores, pick
        out["policy_timing"] = {"infer_ms": t_model * 1000, "total_ms": (time.monotonic() - t0) * 1000}
        if return_all:
            out["_all_norm"] = cand
        return out

    @property
    def metadata(self):
        return self._policy.metadata


def build(args: Args) -> BonPolicy:
    policy = _policy_config.create_trained_policy(_config.get_config(args.config), args.dir)
    policy._rng = jax.random.key(args.seed)  # seed 0 = Policy 기본값
    clf = None
    if args.clf:
        clf = ecg_clf.load_npz(args.clf)
        assert "in" in clf and "hist_in" not in clf, "채점에는 묶음만 보는 (mode=chunk) 분류기를 쓴다"
    logging.info("BON: n=%d clf=%s seed=%d", args.n, args.clf, args.seed)
    return BonPolicy(policy, clf, args.n, args.seed)


def selftest(args: Args) -> None:
    """STOP1 1~4번. 관측·noise 는 1단계 STOP1 과 같은 방식 (시드 고정 무작위 이미지, default_rng)."""
    cfg = _config.get_config(args.config)
    rs = np.random.default_rng(0)
    obs = [{"observation/image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8), "observation/wrist_image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": rs.uniform(-0.5, 0.5, 8).astype(np.float32),
            "prompt": "pick up the black bowl on the stove and place it on the plate"} for _ in range(3)]
    noise0 = np.random.default_rng(0).standard_normal((10, 32)).astype(np.float32)
    noise8 = np.random.default_rng(200).standard_normal((8, 10, 32)).astype(np.float32)
    eps = np.random.default_rng(12).standard_normal((10, ADIM)).astype(np.float32)
    clf = ecg_clf.load_npz(args.clf)
    R = {"config": args.config, "dir": args.dir, "clf": args.clf, "job": os.environ.get("PBS_JOBID", ""), "host": socket.gethostname()}
    mx = lambda a, b: float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))

    plain = _policy_config.create_trained_policy(cfg, args.dir)  # serve_ckpt.py 방식 (bf16 서빙 가중치)
    ref = [plain.infer(o, noise=noise0)["actions"] for o in obs]
    bon1 = BonPolicy(plain, None, 1, 0)
    got = [bon1.infer(o, noise=noise0[None]) for o in obs]
    # 1. N=1 동등 (서빙 가중치 bf16 에서 바로)
    R["t1_max_diff_actions_bf16"] = max(mx(a, b["actions"]) for a, b in zip(ref, got))
    # 난수 key 경로도: noise 를 주지 않고 같은 seed 에서 시작하면 Policy.infer 와 같은 묶음
    plain._rng = jax.random.key(0); a0 = plain.infer(obs[0])["actions"]
    plain._rng = jax.random.key(0); b0 = bon1.infer(obs[0])["actions"]
    R["t1_max_diff_actions_bf16_rngpath"] = mx(a0, b0)
    R["t1_pass"] = R["t1_max_diff_actions_bf16"] == 0.0 and R["t1_max_diff_actions_bf16_rngpath"] == 0.0

    def batch_check(pol):
        one, eight = BonPolicy(pol, None, 1, 0), BonPolicy(pol, None, 8, 0)
        d, sep = 0.0, np.inf
        for o in obs:
            allc = eight.infer(o, noise=noise8, return_all=True)["_all_norm"]
            for k in range(8):
                d = max(d, mx(allc[k], one.infer(o, noise=noise8[k: k + 1])["actions_norm"]))
            sep = min(sep, min(mx(allc[i], allc[j]) for i in range(8) for j in range(i)))
        return d, float(sep)

    # 2. 배치 일치: fp32 가중치 (기준) 와 bf16 서빙 가중치 (기록)
    R["t2_max_diff_bf16"], R["t2_min_pairwise_sep_bf16"] = batch_check(plain)
    m32 = cfg.model.load(_model.restore_params(os.path.join(args.dir, "params"), dtype=jnp.float32))
    p32 = copy.copy(plain)
    p32._model, p32._sample_actions = m32, nnx_utils.module_jit(m32.sample_actions)
    R["t2_max_diff_fp32"], R["t2_min_pairwise_sep_fp32"] = batch_check(p32)
    del m32, p32
    R["t2_pass"] = bool(R["t2_max_diff_fp32"] <= 1e-4 and R["t2_min_pairwise_sep_fp32"] > 1e-3)
    # 3. 채점 일치: 서버의 bon_scores vs ecg_auc.py 와 같은 식 (같은 묶음, 같은 ε), bon_pick = argmax
    bon8 = BonPolicy(plain, clf, 8, 0)
    f = jax.jit(ecg_clf.apply)
    d3, pick_ok, act_ok, picks = 0.0, True, True, []
    for o in obs:
        out = bon8.infer(o, noise=noise8, eps=eps, return_all=True)
        X = out["_all_norm"]
        want = np.asarray(f(clf, (1.0 - T_SCORE) * X + T_SCORE * eps[None], np.full(8, T_SCORE, np.float32)))
        d3 = max(d3, mx(out["bon_scores"], want))
        pick_ok &= int(out["bon_pick"]) == int(np.argmax(want))
        act_ok &= mx(out["actions_norm"], X[int(out["bon_pick"])]) == 0.0
        picks.append({"pick": int(out["bon_pick"]), "scores": np.round(out["bon_scores"], 3).tolist()})
    R["t3_max_diff_scores"], R["t3_pick_is_argmax"], R["t3_actions_are_picked"], R["t3_examples"] = d3, bool(pick_ok), bool(act_ok), picks
    R["t3_pass"] = bool(d3 <= 1e-5 and pick_ok and act_ok)
    # 4. 지연
    lat = lambda p: float(np.median([p.infer(obs[0])["policy_timing"]["total_ms"] for _ in range(12)][2:]))
    R["t4_ms_n1"], R["t4_ms_n8"] = lat(BonPolicy(plain, clf, 1, 0)), lat(bon8)
    R["pass_all"] = bool(R["t1_pass"] and R["t2_pass"] and R["t3_pass"])
    for k, v in R.items():
        logging.info("selftest %s = %s", k, v)
    json.dump(R, open(args.selftest, "w"), indent=1)


def main(args: Args) -> None:
    if args.selftest:
        selftest(args)
        return
    policy = build(args)
    dummy = {
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
        "observation/state": np.zeros(8, np.float32),
        "prompt": "warmup",
    }
    for i in range(3):  # serve_ckpt.py 와 같은 웜업 3번 (난수 key 도 같은 횟수만큼 갈라짐)
        t0 = time.time()
        policy.infer(dummy)
        logging.info("warmup infer %d: %.2fs", i, time.time() - t0)
    logging.info("Serving config=%s dir=%s on port %d (host %s) seed=%d clf=%s n=%d", args.config, args.dir, args.port,
                 socket.gethostname(), args.seed, args.clf, args.n)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
