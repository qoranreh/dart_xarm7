"""[14] (b14) 물리 재실행으로 장면 정보 복원 — 정책 없이, 저장된 행동 (results/<태그>/chunks.npz) 을 같은 초기 상태에서 다시 실행한다.

환경은 eval_xarm7.py 와 같게: exp6_env v0 (러너가 export), env.seed(7), X.transfer_init_state(panda, init, env) → set_init_state, 대기 10스텝 (LIBERO_DUMMY_ACTION).
다른 점은 카메라 없이 만든다는 것뿐 (ControlEnv, has_offscreen_renderer=False, use_camera_obs=False — 물리는 렌더링과 무관. 기록과의 일치로 확인).
실행할 행동: 호출 i 의 actions_norm 을 역정규화 (openpi transforms.Unnormalize 의 분위수 식 그대로: (ã + 1)/2 · (q99 − q01 + 1e-6) + q01, float64) 한 앞 5걸음.
  호출 순서대로 실행하고 done 이면 멈춘다 (eval 과 같은 순서: step → done 이면 break → 스텝 수 += 1).
호출마다, 그 호출의 행동을 실행하기 직전에 기록:
  R (8) = X.policy_state(env, obs)                      — eval 이 서버에 보내던 값 (손끝 위치 3, 회전 3, 그리퍼 2)
  G (8) = (목표 그릇 − 손끝) 3 + (접시 − 손끝) 3 + 그리퍼 2 (R 의 마지막 2칸)
  목표 그릇·접시 = env.obj_of_interest (LIBERO bddl 의 :obj_of_interest; libero_spatial 은 ['akita_black_bowl_1', 'plate_1']),
  위치 = obs["<물체>_pos"], 손끝 = obs["robot0_eef_pos"].
검증: 다시 실행한 성공 여부와 스텝 수를 results/<태그>/client*.jsonl 과 에피소드마다 비교.

  source env.sh && source client_env.sh && exp6_env v0
  $LIBERO_PY ecg_replay.py run --tag <태그> --norm-stats <norm_stats.json> --out <조각 npz> [--shard k --nshard n] [--pilot 5]
  /usr/bin/python3 ecg_replay.py merge --tag <태그> --parts <조각들> --out results/b14_scene/<태그>.npz
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys
import time

import numpy as np

H = pathlib.Path(__file__).resolve().parent
RES = H / "results"
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
NUM_STEPS_WAIT, REPLAN, SEED = 10, 5, 7


def load(tag):
    z = np.load(RES / tag / "chunks.npz")
    rows = {(x["task_id"], x["episode"]): x for f in sorted(glob.glob(f"{RES}/{tag}/client*.jsonl")) for x in map(json.loads, filter(str.strip, open(f)))}
    return z, rows


def first_n_per_task(z, eps, n):
    """시험용: 이 조각 (shard) 의 순서를 지킨 채 task 마다 앞 n 에피소드만. 뒤를 빼도 앞 에피소드의 결과는 바뀌지 않는다 (아래 '순서' 참고)."""
    seen, out = {}, []
    for e in eps:
        t = int(z["task_id"][e])
        seen[t] = seen.get(t, 0) + 1
        if seen[t] <= n:
            out.append(e)
    return out


def run(a):
    import libero_xarm7 as X
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    z, rows = load(a.tag)
    ns = json.load(open(a.norm_stats))["norm_stats"]["actions"]
    q01, q99 = np.asarray(ns["q01"], np.float64), np.asarray(ns["q99"], np.float64)
    np.random.seed(SEED)  # eval_xarm7.py main 의 np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    # 순서 (중요): LIBERO 의 env.reset() 은 np.random 으로 물체·가구 배치를 다시 뽑고 (hard_reset), 초기 상태 (qpos) 로 덮어써도 자유 관절이 없는 가구
    # (t4 의 서랍장 등) 의 위치는 그 난수에 따라 달라진다. eval 클라이언트는 task 마다 env 를 만들고 env.seed(7) (= np.random.seed) 을 한 뒤
    # 자기 몫의 에피소드 (jobs[shard::nshard]) 를 차례로 reset 했으므로, 같은 결과를 내려면 같은 조각·같은 순서로 reset 해야 한다.
    # → 조각은 eval 과 똑같이 [(task, ep) …][shard::nshard] (chunks.npz 의 에피소드 순서 = (task, ep) 순), nshard 는 수집 때의 NCLIENT (5).
    eps = list(range(len(z["task_id"])))[a.shard::a.nshard]
    if a.pilot:
        eps = first_n_per_task(z, eps, a.pilot)

    def mk(task, robot):
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        e = ControlEnv(bddl_file_name=str(bddl), robots=[robot], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        e.seed(SEED)
        return e

    envs, out, t00 = {}, [], time.time()
    for e in eps:
        task_id, ep = int(z["task_id"][e]), int(z["episode"][e])
        task = suite.get_task(task_id)
        if task_id not in envs:
            for pair in envs.values():
                for x in pair:
                    x.close()
            envs = {task_id: (mk(task, "XArm7"), mk(task, "Panda"))}
        env, panda = envs[task_id]
        idx = np.flatnonzero(z["ep_index"] == e)
        idx = idx[np.argsort(z["t_call"][idx], kind="stable")]
        bowl, plate = env.obj_of_interest
        assert "bowl" in bowl and "plate" in plate, (bowl, plate)
        flat, _ = X.transfer_init_state(panda, suite.get_task_init_states(task_id)[ep], env)
        obs = env.set_init_state(flat)
        for _ in range(NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
        R, G, P, reached, steps, done = [], [], [], [], 0, False
        for i in idx:
            if done:
                break
            r = X.policy_state(env, obs)
            eef = np.asarray(obs["robot0_eef_pos"], np.float64)
            R.append(r)
            G.append(np.concatenate([obs[f"{bowl}_pos"] - eef, obs[f"{plate}_pos"] - eef, r[6:8]]).astype(np.float32))
            P.append(np.concatenate([eef, obs[f"{bowl}_pos"], obs[f"{plate}_pos"]]).astype(np.float32))
            reached.append(int(i))
            act = (z["actions_norm"][i].astype(np.float32) + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
            for s in range(REPLAN):
                obs, _, done, _ = env.step(act[s].tolist())
                if done:
                    break
                steps += 1
        rec = rows[(task_id, ep)]
        ok = bool(done) == bool(rec["success"]) and steps == int(rec["steps"]) and len(reached) == len(idx)
        out.append({"ep_index": int(e), "task_id": task_id, "episode": ep, "replay_success": bool(done), "replay_steps": steps, "rec_success": bool(rec["success"]),
                    "rec_steps": int(rec["steps"]), "match": ok, "chunk_index": reached, "R": np.stack(R), "G": np.stack(G), "P": np.stack(P),
                    "bowl": bowl, "plate": plate, "task": str(task.language)})
        print(f"{a.tag} t{task_id} ep{ep}: 재실행 success={bool(done)} steps={steps} | 기록 success={rec['success']} steps={rec['steps']} | {'일치' if ok else '불일치'}", flush=True)
    np.save(a.out, np.array(out, dtype=object), allow_pickle=True)
    print(f"DONE {a.tag} shard {a.shard}/{a.nshard}: {len(out)} 에피소드, 일치 {sum(o['match'] for o in out)}, {time.time() - t00:.0f}s", flush=True)


def merge(a):
    z, _ = load(a.tag)
    n, ne = len(z["t_call"]), len(z["task_id"])
    parts = [o for f in a.parts for o in np.load(f, allow_pickle=True)]
    R, G, P = np.full((n, 8), np.nan, np.float32), np.full((n, 8), np.nan, np.float32), np.full((n, 9), np.nan, np.float32)
    done, match, rs, rsteps = np.zeros(ne, bool), np.zeros(ne, bool), np.zeros(ne, bool), np.full(ne, -1, np.int32)
    names = {}
    for o in parts:
        e = o["ep_index"]
        assert not done[e], f"에피소드 {e} 중복"
        done[e], match[e], rs[e], rsteps[e] = True, o["match"], o["replay_success"], o["replay_steps"]
        R[o["chunk_index"]], G[o["chunk_index"]], P[o["chunk_index"]] = o["R"], o["G"], o["P"]
        names[o["task_id"]] = (o["task"], o["bowl"], o["plate"])
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, R=R, G=G, P=P, replayed=done, match=match, replay_success=rs, replay_steps=rsteps, task_id=z["task_id"], episode=z["episode"],
                        rec_success=z["success"], rec_steps=z["steps"], objects=json.dumps({str(k): v for k, v in sorted(names.items())}, ensure_ascii=False))
    bad = [f"t{int(z['task_id'][e])}ep{int(z['episode'][e])}" for e in np.flatnonzero(done & ~match)]
    by = {int(t): f"{int(match[(z['task_id'] == t) & done].sum())}/{int(((z['task_id'] == t) & done).sum())}" for t in sorted(set(z["task_id"].tolist()))}
    print(f"MERGE {a.tag}: 재실행 {int(done.sum())}/{ne}, 일치 {int(match.sum())} ({100 * match.sum() / max(done.sum(), 1):.1f}%), task 별 {by}, 불일치 {bad[:20]}, "
          f"호출 {int(np.isfinite(R[:, 0]).sum())}/{n} → {out} ({out.stat().st_size / 2**20:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--tag", required=True); r.add_argument("--norm-stats", required=True); r.add_argument("--out", required=True)
    r.add_argument("--shard", type=int, default=0); r.add_argument("--nshard", type=int, default=1); r.add_argument("--pilot", type=int, default=0)
    m = sp.add_parser("merge"); m.add_argument("--tag", required=True); m.add_argument("--parts", nargs="+", required=True); m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": run, "merge": merge}[a.cmd](a)
