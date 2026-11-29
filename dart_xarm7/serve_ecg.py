"""[12] DART + ECG — serve_ckpt.py 와 같은 create_trained_policy 경로의 websocket 정책 서버 + 세 가지 추가.

  A1. 응답에 "actions_norm" (10×7 float32) 추가: Policy.infer 가 output_transform(Unnormalize → LiberoOutputs) 에 넣기 직전의
      정규화 공간 묶음 (_sample_actions 결과 1×10×32) 의 [0, :, :7]. "actions" 는 그대로.
      서버 handler (serving/websocket_policy_server.py:61) 는 async 루프 안에서 policy.infer 를 동기로 부르므로 한 번에 하나만 처리 → 값이 섞이지 않음.
  A2. 가이던스 (--clf <npz> --w <float>, 기본 꺼짐): openpi models/pi0.py 의 Pi0.sample_actions 를 복사해, step 의 마지막 줄
      `return x_t + dt * v_t, time + dt` 앞에서 v_t 의 앞 7칸만 바꾼 메서드를 실행 중에 모델 클래스에 붙이고
      nnx_utils.module_jit 로 policy._sample_actions 에 끼운다 (openpi 원본 파일은 고치지 않음). 분류기 가중치와 w 는 sample_kwargs.
          g  = ∇_x ℓ_φ(x_t[..., :7], time)
          δv = −w · time / max(1 − time, 0.05) · g
          δv ← δv · min(1, 0.2 · ‖v_t[..., :7]‖ / ‖δv‖)      (norm = 묶음 하나(10×7) 전체의 L2)
          v_t[..., :7] ← v_t[..., :7] + δv
      시간 방향: time=1 이 노이즈, 0 이 행동, dt = −1/num_steps (num_steps 10 그대로) → x 는 ℓ 이 커지는 쪽으로 밀린다.
  A3. --seed (기본 0 = serve_ckpt.py 와 같음): 정책을 만든 뒤 policy._rng = jax.random.key(seed).
  A4. [12] 2단계 --t-max <float> (기본 1.0): time 이 t-max 보다 큰 디노이징 걸음은 δv = 0 (time ≤ t-max + 1e-4 인 걸음에만 가이던스).
      1.0 = 10걸음 전부 (식 all, 1단계 그대로), 0.5 = time 0.5·0.4·0.3·0.2·0.1 의 5걸음만 (식 low). 계수·상한·앞 7칸은 그대로.
  --clf 없이 띄우면 _sample_actions 는 원본 그대로라 "actions" 가 serve_ckpt.py 와 같다 (--selftest 의 1번).

  cd $DART_REPO && .venv/bin/python ~/hayeon/dart_xarm7/serve_ecg.py --config pi05_libero --dir <ckpt> --port 9100 [--seed 1] [--clf <npz> --w 1.0]
  단위 시험 (STOP1 의 1~5번, 로봇 없음): ... serve_ecg.py --config pi05_libero --dir <ckpt> --selftest <out.json>
  3번 (w=0 = 꺼짐) 은 bf16 서빙 가중치에서는 반올림 차이 (최대 0.03~0.05) 가 나서, fp32 로 읽은 가중치에서 차이 0 인지로 판정한다 (사용자 승인 2026-11-29).
"""
import dataclasses
import json
import logging
import os
import socket
import sys
import time

import einops
import jax
import jax.numpy as jnp
import numpy as np
import tyro

from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
from openpi_client import base_policy as _base_policy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_clf  # noqa: E402

ADIM = 7        # 실제 행동 차원 (나머지 25칸은 패딩 — 건드리지 않는다)
CAP = 0.2       # ‖δv‖ ≤ CAP · ‖v_t[..., :7]‖
T_FLOOR = 0.05  # max(1 − time, T_FLOOR)


@dataclasses.dataclass
class Args:
    config: str
    dir: str
    port: int = 9100
    seed: int = 0
    clf: str | None = None      # ecg_clf.py 가 저장한 npz. 없으면 가이던스 꺼짐
    w: float = 0.0
    t_max: float = 1.0          # [12] 2단계: 디노이징 걸음의 time 이 이 값보다 크면 그 걸음의 δv = 0 (기본 1.0 = 10걸음 전부, 1단계와 같음)
    selftest: str | None = None  # 지정하면 서버를 띄우지 않고 단위 시험 결과를 이 json 에 쓴다


def _sample_ecg(self, rng, observation, *, num_steps=10, noise=None, clf=None, w=0.0, t_max=1.0):
    """Pi0.sample_actions (openpi models/pi0.py) 복사본. 다른 곳은 (가) 가이던스 블록과 (나) 걸음별 기록 diag 뿐. → (x_0, diag)"""
    observation = _model.preprocess_observation(None, observation, train=False)
    # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
    # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

    # first fill KV cache with a forward pass of the prefix
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def step(carry):
        x_t, time, k, diag = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        assert full_attn_mask.shape == (
            batch_size,
            suffix_tokens.shape[1],
            prefix_tokens.shape[1] + suffix_tokens.shape[1],
        )
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        assert prefix_out is None
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        # ---- (가) ECG 가이던스: v_t 의 앞 7칸만 바꾼다 ----
        x7 = x_t[..., :ADIM].astype(jnp.float32)
        tb = jnp.broadcast_to(time, (batch_size,)).astype(jnp.float32)
        g = jax.grad(lambda x: jnp.sum(ecg_clf.apply(clf, x, tb)))(x7)
        dv = -w * time / jnp.maximum(1.0 - time, T_FLOOR) * g
        nv = jnp.sqrt(jnp.sum(jnp.square(v_t[..., :ADIM].astype(jnp.float32)), axis=(1, 2), keepdims=True))
        nd = jnp.sqrt(jnp.sum(jnp.square(dv), axis=(1, 2), keepdims=True))
        scale = jnp.minimum(1.0, CAP * nv / jnp.maximum(nd, 1e-12))
        dv = dv * scale
        on = time <= t_max + 1e-4  # --t-max: time ≤ t_max + 1e-4 인 걸음에만 가이던스 (기본 1.0 이면 항상 참)
        dv = jnp.where(on, dv, 0.0)
        v_t = v_t.at[..., :ADIM].add(dv.astype(v_t.dtype))
        # ---- (나) 기록 (batch 0): ‖v7‖, 상한 적용 뒤 ‖δv‖, 상한이 걸렸는지 ----
        diag = diag.at[k].set(jnp.stack([nv[0, 0, 0], nd[0, 0, 0] * scale[0, 0, 0] * on, ((scale[0, 0, 0] < 1.0) & on).astype(jnp.float32)]))

        return x_t + dt * v_t, time + dt, k + 1, diag

    def cond(carry):
        x_t, time, k, diag = carry
        # robust to floating-point error
        return time >= -dt / 2

    x_0, _, _, diag = jax.lax.while_loop(cond, step, (noise, 1.0, 0, jnp.zeros((num_steps, 3), jnp.float32)))
    return x_0, diag


def sample_actions_ecg(self, rng, observation, *, num_steps=10, noise=None, clf=None, w=0.0, t_max=1.0):
    return _sample_ecg(self, rng, observation, num_steps=num_steps, noise=noise, clf=clf, w=w, t_max=t_max)[0]


def sample_actions_ecg_diag(self, rng, observation, *, num_steps=10, noise=None, clf=None, w=0.0, t_max=1.0):
    return _sample_ecg(self, rng, observation, num_steps=num_steps, noise=noise, clf=clf, w=w, t_max=t_max)


def set_guidance(policy, clf: dict, w: float, t_max: float = 1.0) -> None:
    """policy (openpi Policy) 의 샘플러를 가이던스 버전으로 갈아 끼운다."""
    model = policy._model
    type(model).sample_actions_ecg = sample_actions_ecg
    type(model).sample_actions_ecg_diag = sample_actions_ecg_diag  # 단위 시험용 (걸음별 기록)
    policy._sample_actions = nnx_utils.module_jit(model.sample_actions_ecg)
    policy._sample_kwargs = {**policy._sample_kwargs, "clf": jax.tree.map(jnp.asarray, clf), "w": jnp.float32(w), "t_max": jnp.float32(t_max)}


class EcgPolicy(_base_policy.BasePolicy):
    """안쪽 Policy 의 _sample_actions 결과(정규화 공간)를 붙잡아 응답에 "actions_norm" 으로 넣는다."""

    def __init__(self, policy):
        self._policy, self._last = policy, None
        inner = policy._sample_actions

        def capture(*a, **k):
            self._last = inner(*a, **k)
            return self._last

        policy._sample_actions = capture

    def infer(self, obs: dict, *, noise=None) -> dict:
        self._last = None
        out = self._policy.infer(obs) if noise is None else self._policy.infer(obs, noise=noise)
        assert self._last is not None
        out["actions_norm"] = np.asarray(self._last[0, :, :ADIM], dtype=np.float32)
        return out

    @property
    def metadata(self):
        return self._policy.metadata


def build(args: Args) -> EcgPolicy:
    policy = _policy_config.create_trained_policy(_config.get_config(args.config), args.dir)
    policy._rng = jax.random.key(args.seed)  # seed 0 = Policy 기본값 (rng or jax.random.key(0))
    if args.clf:
        clf = ecg_clf.load_npz(args.clf)
        assert "in" in clf and "hist_in" not in clf, "가이던스에는 mode=chunk 분류기만 쓴다"
        set_guidance(policy, clf, args.w, args.t_max)
        logging.info("ECG guidance ON: clf=%s (%d params) w=%s t_max=%s", args.clf, ecg_clf.n_params(clf), args.w, args.t_max)
    else:
        logging.info("ECG guidance OFF (sample_actions 원본)")
    return EcgPolicy(policy)


def selftest(args: Args) -> None:
    """STOP1 의 1~5번. 관측은 시드 고정 무작위 이미지 3개 (실제 화면으로는 6번에서 확인)."""
    cfg = _config.get_config(args.config)
    rs = np.random.default_rng(0)
    prompt = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    obs = [{"observation/image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rs.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": rs.uniform(-0.5, 0.5, 8).astype(np.float32), "prompt": prompt} for _ in range(3)]
    noise0 = np.random.default_rng(0).standard_normal((10, 32)).astype(np.float32)
    R = {"config": args.config, "dir": args.dir, "job": os.environ.get("PBS_JOBID", ""), "host": socket.gethostname()}
    mx = lambda a, b: float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))

    plain = _policy_config.create_trained_policy(cfg, args.dir)  # serve_ckpt.py 방식
    ref = [plain.infer(o, noise=noise0)["actions"] for o in obs]
    del plain
    ecg = build(dataclasses.replace(args, clf=None))
    off = [ecg.infer(o, noise=noise0) for o in obs]
    # 1. 동등성
    R["t1_max_diff_actions"] = max(mx(a, b["actions"]) for a, b in zip(ref, off))
    R["t1_pass"] = R["t1_max_diff_actions"] == 0.0
    # 2. 정규화 왕복
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    ns = _checkpoints.load_norm_stats(os.path.join(args.dir, "assets"), dc.asset_id)["actions"]
    q01, q99 = np.asarray(ns.q01)[:ADIM], np.asarray(ns.q99)[:ADIM]
    R["t2_max_diff_roundtrip"] = max(mx((b["actions_norm"] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, b["actions"]) for b in off)
    R["t2_shape"] = list(off[0]["actions_norm"].shape)
    R["t2_pass"] = R["t2_max_diff_roundtrip"] <= 1e-5 and R["t2_shape"] == [10, ADIM]
    # 5. 지연 (꺼짐)
    lat = lambda p, n=10: float(np.median([p.infer(obs[0], noise=noise0)["policy_timing"]["infer_ms"] for _ in range(n)]))
    R["t5_ms_off"] = lat(ecg)
    # 3. w=0 (무작위 초기화 분류기)
    pol = ecg._policy
    orig = (pol._sample_actions, dict(pol._sample_kwargs))
    set_guidance(pol, ecg_clf.init(0), 0.0)
    g = EcgPolicy(pol)
    on0 = [g.infer(o, noise=noise0) for o in obs]
    R["t3_max_diff_actions"] = max(mx(a["actions"], b["actions"]) for a, b in zip(off, on0))
    R["t3_max_diff_norm"] = max(mx(a["actions_norm"], b["actions_norm"]) for a, b in zip(off, on0))
    R["t3_bf16_pass_1e-4"] = R["t3_max_diff_actions"] <= 1e-4  # 원래 기준 (bf16 서빙 가중치). 11-29 실측 0.046 → 미달
    pol._sample_kwargs = {**pol._sample_kwargs, "w": jnp.float32(2.0)}  # 지연 (켜짐): 진짜 구조의 분류기, w=2
    lat(g, 2)
    R["t5_ms_on"] = lat(g)
    R["t5_ratio"] = R["t5_ms_on"] / R["t5_ms_off"]
    # 4. 부호와 상한: 가짜 분류기 ℓ(x) = 0번 차원 평균, w=2, 서로 다른 noise 10개
    fake = {"fake_dim0": np.float32(1.0)}
    set_guidance(pol, fake, 2.0)
    on = (pol._sample_actions, dict(pol._sample_kwargs))
    diag_fn = nnx_utils.module_jit(pol._model.sample_actions_ecg_diag)

    def run(fn_kw, o, nz):
        pol._sample_actions, pol._sample_kwargs = fn_kw[0], dict(fn_kw[1])
        return EcgPolicy(pol).infer(o, noise=nz)["actions_norm"]

    def raw_obs(o):  # Policy.infer 와 같은 입력 처리
        x = pol._input_transform(jax.tree.map(lambda v: v, o))
        return _model.Observation.from_dict(jax.tree.map(lambda v: jnp.asarray(v)[np.newaxis, ...], x))

    wins, capped, viol, tie, rows = 0, [], -np.inf, 0.0, []
    for i in range(10):
        nz = np.random.default_rng(100 + i).standard_normal((10, 32)).astype(np.float32)
        m_off, m_on = (float(run(k, obs[0], nz)[:, 0].mean()) for k in (orig, on))
        x0, diag = diag_fn(jax.random.key(0), raw_obs(obs[0]), noise=jnp.asarray(nz)[None], **on[1])
        diag = np.asarray(diag, np.float64)
        tie = max(tie, mx(np.asarray(x0)[0, :, :ADIM], run(on, obs[0], nz)))  # 기록 경로 = 서빙 경로
        viol = max(viol, float(np.max(diag[:, 1] - CAP * diag[:, 0])))
        capped.append(diag[:, 2])
        wins += m_on > m_off
        rows.append([round(m_off, 5), round(m_on, 5)])
    R.update(t4_wins=int(wins), t4_dim0_mean_off_on=rows, t4_max_dv_minus_cap=viol, t4_capped_frac=float(np.mean(capped)),
             t4_capped_frac_by_step=np.mean(capped, axis=0).round(2).tolist(), t4_diag_vs_served_max_diff=tie)
    R["t4_pass"] = bool(wins >= 9 and viol <= 1e-6 and tie <= 1e-5)
    # 3 (바꾼 기준, 사용자 승인 2026-11-29): 같은 가중치를 fp32 로 읽으면 가이던스 w=0 이 원본 sample_actions 와 정확히 같아야 한다.
    #   bf16 에서는 분류기 기울기가 같은 컴파일 단위에 들어가면서 반올림이 달라져 0.03~0.05 차이가 난다 (EXP_B12_LOG.md 4절 진단).
    m32 = cfg.model.load(_model.restore_params(os.path.join(args.dir, "params"), dtype=jnp.float32))
    f_o, f_g = nnx_utils.module_jit(m32.sample_actions), nnx_utils.module_jit(m32.sample_actions_ecg)
    c0, nz0, k0 = jax.tree.map(jnp.asarray, ecg_clf.init(0)), jnp.asarray(noise0)[None], jax.random.key(0)
    R["t3_fp32_max_diff_norm"] = max(mx(np.asarray(f_o(k0, raw_obs(o), noise=nz0))[0, :, :ADIM],
                                        np.asarray(f_g(k0, raw_obs(o), noise=nz0, clf=c0, w=jnp.float32(0.0)))[0, :, :ADIM]) for o in obs)
    R["t3_criterion"] = "fp32 가중치에서 w=0 vs 원본 차이 = 0 (사용자 승인 2026-11-29; 원래 기준 bf16 ≤ 1e-4 는 t3_bf16_pass_1e-4)"
    R["t3_pass"] = R["t3_fp32_max_diff_norm"] == 0.0
    R["pass_all"] = bool(R["t1_pass"] and R["t2_pass"] and R["t3_pass"] and R["t4_pass"])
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
    logging.info("Serving config=%s dir=%s on port %d (host %s) seed=%d clf=%s w=%s t_max=%s", args.config, args.dir, args.port,
                 socket.gethostname(), args.seed, args.clf, args.w, args.t_max)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
