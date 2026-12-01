"""[13] 확장 B·C (b13x) 준비 확인 — 정책 없이, 새 suite 의 시작 장면을 xArm7 로 옮길 수 있는가 (CPU).

libero_goal · libero_object · libero_10 의 task 0–9, 초기 상태 0 과 25 에 대해 (eval_xarm7.py 와 같은 env·같은 옮기기):
  (a) X.transfer_init_state 가 돌려주는 missing_joints 가 비어 있다
  (b) ik_pos_err < 1e-3 m, ik_rot_err < 1e-2 rad
  (c) 대기 10스텝 (LIBERO_DUMMY_ACTION) 뒤 물체 free joint 의 위치가 Panda env 와 xArm7 env 에서 1cm 이내로 같다
      (xArm7 팔·그리퍼가 시작부터 물체를 밀지 않는다). 기록용으로 대기 10스텝 동안 각 env 에서 물체가 움직인 거리도 같이 적는다.
  (d) task 마다 (초기 상태 0) Panda / xArm7 시작 장면 (대기 10스텝 뒤 = 정책이 처음 보는 장면; 정면 + 손목, eval 과 같이 180° 회전) 을
      나란히 renders/b13x_prep/<suite>_t<k>.png 로 저장
env: OffScreenRenderEnv (agentview, robot0_eye_in_hand, 256px), env.seed(7) — eval_xarm7.make_env 와 같다. Panda env 는 그대로 Panda 기준선이자 옮기기의 원본.
출력: results/b13x_prep.json (suite·task·초기 상태 별 숫자와 통과 여부, suite 별 '10 task 전부 통과' 여부). 마지막 줄 PREP <suite>=OK|FAIL …

  source env.sh && source client_env.sh && exp6_env v0
  $LIBERO_PY ~/hayeon/dart_xarm7/b13x_prep.py [--suites libero_goal libero_object libero_10] [--inits 0 25]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import imageio
import mujoco
import numpy as np

import libero_xarm7 as X
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

H = pathlib.Path(__file__).resolve().parent
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
NUM_STEPS_WAIT, SEED = 10, 7
TOL_IK_POS, TOL_IK_ROT, TOL_OBJ = 1e-3, 1e-2, 0.01


def make_env(task, robot, res=256):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), robots=[robot], camera_heights=res, camera_widths=res,
                             camera_names=["agentview", "robot0_eye_in_hand"])
    env.seed(SEED)
    return env


def free_joints(env):
    """{물체 free joint 이름: 위치 (3,)} — 로봇·그리퍼·받침대가 아닌 free joint."""
    m, d = env.env.sim.model._model, env.env.sim.data._data
    out = {}
    for j in range(m.njnt):
        name = m.joint(j).name
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and not name.startswith(("robot0_", "gripper0_", "mount0_")):
            a = m.jnt_qposadr[j]
            out[name] = d.qpos[a: a + 3].copy()
    return out


def view(obs):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return np.concatenate([img, wrist], axis=1)


def wait(env):
    obs = None
    for _ in range(NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    return obs


def main(a):
    out_png = H / "renders" / "b13x_prep"
    out_png.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    R = {"tol": {"ik_pos_m": TOL_IK_POS, "ik_rot_rad": TOL_IK_ROT, "obj_m": TOL_OBJ}, "inits": a.inits, "suites": {}}
    for suite_name in a.suites:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        S = {"tasks": {}}
        for k in range(10):
            task = suite.get_task(k)
            t0 = time.time()
            panda, xarm = make_env(task, "Panda"), make_env(task, "XArm7")
            T = {"language": str(task.language), "inits": {}}
            for ini in a.inits:
                init = suite.get_task_init_states(k)[ini]
                # Panda: 기준선 (그대로)
                panda.reset()
                obs_p = panda.set_init_state(init)
                fp0 = free_joints(panda)
                obs_p = wait(panda)
                fp = free_joints(panda)
                # xArm7: eval 과 같은 옮기기 (transfer 안에서 Panda env 를 init 으로 다시 놓고 xArm7 env 를 reset)
                flat, info = X.transfer_init_state(panda, init, xarm)
                obs_x = xarm.set_init_state(flat)
                fx0 = free_joints(xarm)
                obs_x = wait(xarm)
                fx = free_joints(xarm)
                common = sorted(set(fp) & set(fx))
                d_px = {n: float(np.linalg.norm(fp[n] - fx[n])) for n in common}
                mv_p = {n: float(np.linalg.norm(fp[n] - fp0[n])) for n in fp}
                mv_x = {n: float(np.linalg.norm(fx[n] - fx0[n])) for n in fx}
                ok_a = len(info["missing_joints"]) == 0
                ok_b = info["ik_pos_err"] < TOL_IK_POS and info["ik_rot_err"] < TOL_IK_ROT
                ok_c = bool(common) and max(d_px.values()) <= TOL_OBJ and set(fp) == set(fx)
                worst = max(d_px, key=d_px.get) if d_px else None
                T["inits"][ini] = {"missing_joints": info["missing_joints"], "ik_pos_err": float(info["ik_pos_err"]), "ik_rot_err": float(info["ik_rot_err"]),
                                   "n_free_objects": len(fp), "free_objects_only_panda": sorted(set(fp) - set(fx)), "free_objects_only_xarm": sorted(set(fx) - set(fp)),
                                   "max_obj_diff_m": max(d_px.values()) if d_px else None, "worst_obj": worst,
                                   "max_move_panda_m": max(mv_p.values()) if mv_p else None, "max_move_xarm_m": max(mv_x.values()) if mv_x else None,
                                   "pass_a": ok_a, "pass_b": ok_b, "pass_c": ok_c, "pass": ok_a and ok_b and ok_c}
                if ini == a.inits[0]:
                    imageio.imwrite(out_png / f"{suite_name}_t{k}.png", np.concatenate([view(obs_p), view(obs_x)], axis=0))
            for e in (panda, xarm):
                e.close()
            T["pass"] = all(v["pass"] for v in T["inits"].values())
            S["tasks"][k] = T
            worst = max(T["inits"].values(), key=lambda v: v["max_obj_diff_m"] or 0)
            print(f"{suite_name} t{k} {'통과' if T['pass'] else '미달'} | ik 위치 오차 최대 {max(v['ik_pos_err'] for v in T['inits'].values()):.2e} m · 회전 "
                  f"{max(v['ik_rot_err'] for v in T['inits'].values()):.2e} rad · 빠진 조인트 {sum(len(v['missing_joints']) for v in T['inits'].values())} · "
                  f"물체 위치 차 최대 {100 * (worst['max_obj_diff_m'] or 0):.2f} cm ({worst['worst_obj']}) · 대기 중 이동 Panda {100 * max(v['max_move_panda_m'] or 0 for v in T['inits'].values()):.2f} / "
                  f"xArm7 {100 * max(v['max_move_xarm_m'] or 0 for v in T['inits'].values()):.2f} cm · 물체 {worst['n_free_objects']}개 · {time.time() - t0:.0f}s | {task.language}", flush=True)
        S["pass"] = all(T["pass"] for T in S["tasks"].values())
        S["failed_tasks"] = [k for k, T in S["tasks"].items() if not T["pass"]]
        R["suites"][suite_name] = S
        json.dump(R, open(H / "results" / "b13x_prep.json", "w"), indent=1, ensure_ascii=False)
    print("PREP " + " ".join(f"{s}={'OK' if v['pass'] else 'FAIL'}" + ("" if v["pass"] else f"(t{','.join(map(str, v['failed_tasks']))})") for s, v in R["suites"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["libero_goal", "libero_object", "libero_10"])
    ap.add_argument("--inits", nargs="+", type=int, default=[0, 25])
    main(ap.parse_args())
