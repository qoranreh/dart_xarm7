"""정답 궤적 재생 npz 두 개 (Panda / xArm7 retarget) 를 나란히 붙인 비교 영상을 만든다 (시뮬 재실행 없음, npz 의 image·wrist_image 만 사용).
위: 바깥 카메라 [Panda | xArm7], 아래: 손목 카메라 [Panda | xArm7], 맨 아래: 스텝·손끝 z·차이·그리퍼 명령 글자.
Panda 가 그리퍼를 닫기 시작한 스텝 (actions[:,6] > 0 첫 스텝) 부터 테두리를 빨갛게 칠한다.

  $LIBERO_PY oracle_compare_video.py <폴더> <이름 앞부분, 예: libero_spatial_t0_demo_0> <출력 mp4> [--xarm XArm7_retarget_rotq] [--fps 10] [--scale 2]
"""
import argparse
import os

import cv2
import imageio
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("folder"); p.add_argument("stem"); p.add_argument("out")
p.add_argument("--xarm", default="XArm7_retarget_rotq")
p.add_argument("--fps", type=int, default=10)
p.add_argument("--scale", type=int, default=2)
p.add_argument("--still", default=None, help="닫기 시작 스텝의 한 장을 이 png 로도 저장")
a = p.parse_args()

P = np.load(os.path.join(a.folder, f"{a.stem}_Panda.npz"))
X = np.load(os.path.join(a.folder, f"{a.stem}_{a.xarm}.npz"))
n = min(len(P["image"]), len(X["image"]))
close = int(np.argmax(P["actions"][:, 6] > 0))
S = 256 * a.scale
F = cv2.FONT_HERSHEY_SIMPLEX


def up(im):
    return cv2.resize(im, (S, S), interpolation=cv2.INTER_NEAREST)


def label(im, txt):
    cv2.putText(im, txt, (8, 24), F, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, txt, (8, 24), F, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return im


frames = []
for t in range(n):
    top = np.hstack([label(up(P["image"][t]), "Panda"), label(up(X["image"][t]), "xArm7 retarget")])
    bot = np.hstack([label(up(P["wrist_image"][t]), "Panda wrist"), label(up(X["wrist_image"][t]), "xArm7 wrist")])
    pz, xz = float(P["eef_pos"][t][2]), float(X["eef_pos"][t][2])
    bar = np.full((64, 2 * S, 3), 20, np.uint8)
    cv2.putText(bar, f"step {t:3d}/{n - 1}   eef z  Panda {pz:.4f}   xArm7 {xz:.4f}   diff {(xz - pz) * 1000:+.1f} mm", (10, 26), F, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    closed = t >= close
    cv2.putText(bar, f"gripper cmd  Panda {P['actions'][t, 6]:+.0f}  xArm7 {X['actions'][t, 6]:+.0f}   " + (f"CLOSING (from step {close})" if closed else f"open (closes at step {close})"),
                (10, 54), F, 0.65, (255, 90, 90) if closed else (170, 170, 170), 1, cv2.LINE_AA)
    fr = np.vstack([top, bot, bar])
    if closed:
        cv2.rectangle(fr, (0, 0), (fr.shape[1] - 1, 2 * S - 1), (255, 60, 60), 4)
    frames.append(fr)
    if a.still and t == close:
        imageio.imwrite(a.still, fr)

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
imageio.mimsave(a.out, frames, fps=a.fps, macro_block_size=1)
print(f"saved {a.out} | {n} frames {frames[0].shape[1]}x{frames[0].shape[0]} fps {a.fps} | close step {close} | {os.path.getsize(a.out) / 1e6:.2f} MB")
