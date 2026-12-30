"""Runs the controller without MuJoCo at all: here even the "world" is g1_tracker/g1body.c, but with
another contact law and 2 kg more in the trunk than the controller believes. A demo of the interface, not a test; the exam used MuJoCo as the world.
The G1 squats three times and lifts its arms.     python scripts/example.py          needs numpy, scipy, gcc"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_tracker import Body, Tracker
H, T = 0.02, 400                                                      # 50 commands a second, 8 s
world = Body(law=1, tan=1.0); world.heavier(world.id["torso_link"], 2.0); ankles = [world.id[s + "_ankle_roll_link"] for s in ("left", "right")]

# ---- the motion to follow: pose of the pelvis (place, quaternion w x y z) and 29 joint angles, 50 rows a second ----
def pose(t):
    a = 0.25 + 0.30 * (1 - np.cos(2 * np.pi * max(t - 1, 0) / 2.0)) / 2 * (t < 7)
    q = np.zeros(29); q[[0, 6]] = -a; q[[3, 9]] = 2 * a; q[[4, 10]] = -a            # hip, knee, ankle
    q[[15, 22]] = -0.2 - 1.2 * (a - .25) / .3; q[16], q[23] = 0.2, -0.2; q[[18, 25]] = 0.6   # shoulders, elbows
    d = world.state(np.concatenate([[0, 0, 0, 1, 0, 0, 0], q])); return np.concatenate([[-d.xpos[ankles, 0].mean(), 0, -d.points()[:, 2].min()], [1, 0, 0, 0], q])
R = np.array([pose(i * H) for i in range(T + 47)]); dR = np.gradient(R, H, axis=0)

# ---- what the controller sees: joints, IMU, its own last command, and the motion for the next 0.9 s. No place and no speed of the pelvis ----
def observe(k, q, v, last):
    w = slice(k, k + 46)
    return dict(q=q[7:].copy(), dq=v[6:].copy(), quat=q[3:7].copy(), gyro=v[3:6].copy(), last_action=last.copy(), ref_q=R[w, 7:], ref_dq=dR[w, 7:], ref_quat=R[w, 3:7], ref_pos=R[w, :3])

c = Tracker(); c.reset(); q, v, u, ms, err = R[0].copy(), np.zeros(35), R[0, 7:].copy(), [], []
for k in range(T):
    o = observe(k, q, v, u); t = time.perf_counter(); u = c.act(o); ms.append(1e3 * (time.perf_counter() - t))      # u: 29 joint targets for the PD motors
    q, v = world.step(q, v, u); err.append(np.abs(q[:3] - R[k + 1, :3]))
    if k % 50 == 49: print(f"{(k + 1) * H:.0f} s   pelvis height {q[2]:.3f} m (motion {R[k + 1, 2]:.3f})")
print(f"largest error of the pelvis {100 * np.max(err):.1f} cm;  {np.mean(ms[1:]):.1f} ms a step (first {ms[0]:.0f});  mujoco loaded: {'mujoco' in sys.modules}")
