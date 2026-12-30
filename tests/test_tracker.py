"""Quick checks without MuJoCo and without downloads: python -m pytest"""
import subprocess
import sys
from pathlib import Path

import numpy as np

from g1_tracker import Body, Tracker

ROOT = Path(__file__).resolve().parents[1]


def stand(body):
    """knees a little bent, soles on the floor, ankles under the pelvis"""
    q = np.zeros(29)
    q[[0, 6]], q[[3, 9]], q[[4, 10]] = -0.25, 0.5, -0.25
    s = body.state(np.concatenate([[0, 0, 0, 1, 0, 0, 0], q]))
    ankles = [body.id[x + "_ankle_roll_link"] for x in ("left", "right")]
    return np.concatenate([[-s.xpos[ankles, 0].mean(), 0, -s.points()[:, 2].min(), 1, 0, 0, 0], q])


def observation(q, v, last, ref):
    row = lambda x: np.tile(x, (46, 1))
    return dict(q=q[7:].copy(), dq=v[6:].copy(), quat=q[3:7].copy(), gyro=v[3:6].copy(), last_action=last.copy(),
                ref_q=row(ref[7:]), ref_dq=np.zeros((46, 29)), ref_quat=row(ref[3:7]), ref_pos=row(ref[:3]))


def run(steps, extra=0.0):
    world = Body(law=1, tan=1.0)
    world.heavier(world.id["torso_link"], extra)
    c = Tracker()
    c.reset()
    ref = stand(world)
    q, v, u = ref.copy(), np.zeros(35), ref[7:].copy()
    out = []
    for _ in range(steps):
        u = c.act(observation(q, v, u, ref))
        q, v = world.step(q, v, u)
        out.append(u)
    return ref, q, v, np.array(out), c


def test_robot():
    assert abs(Body().n.mass.sum() - 36.165) < 0.01


def test_no_simulator_inside():
    code = "import sys, g1_tracker; g1_tracker.Tracker(); print(any(x.split('.')[0] in ('mujoco', 'pinocchio', 'torch') for x in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip() == "False"


def test_stands_with_two_unknown_kilograms():
    ref, q, v, _, c = run(150, extra=2.0)
    assert np.abs(q[:3] - ref[:3]).max() < 0.02
    assert np.abs(c.E.v - v[:3]).max() < 0.02          # estimated against true speed of the pelvis


def test_same_input_same_output():
    assert np.array_equal(run(15)[3], run(15)[3])
