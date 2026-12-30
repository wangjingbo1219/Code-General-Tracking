"""Follow a motion in the MuJoCo scene of the public SONIC release. MuJoCo is only the world here; the controller (g1_tracker) does not use it.

    python scripts/get_data.py                                       once: scene and motions into data/
    python scripts/run_mujoco.py walk2_subject1 --start 103 --seconds 10 [--view] [--save run.npz]

Scene: scene_43dof.xml of NVlabs/GR00T-WholeBodyControl (robot with hands, 36.2 kg). Motions: lvhaidong/LAFAN1_Retargeting_Dataset, folder g1:
30 rows a second; place, quaternion x y z w, 29 joints. A path to a csv file of the same form works too.
Lost = pelvis, a hand or a foot 25 cm off in height, or the pelvis turned 57 degrees away."""
import argparse, functools, os, sys, time, numpy as np, mujoco
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from scipy.interpolate import CubicSpline
from g1_tracker import Tracker

LEG, ARM = "hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll".split(), "shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw".split()
JOINTS = [f"{s}_{j}" for s in ("left", "right") for j in LEG] + ["waist_yaw", "waist_roll", "waist_pitch"] + [f"{s}_{j}" for s in ("left", "right") for j in ARM]
SCENE = os.path.join(ROOT, "data", "scene", "scene_43dof.xml")
VIEW = 46                                                        # rows of the motion that the controller sees: now and the next 0.9 s


def load(csv, start, seconds, shift=0.0):
    """30 -> 50 rows a second: place, quaternion w x y z, joints, and the speed of each (turning rate in the frame of the pelvis).
    The motion begins at x = y = 0; shift: added to the height, so that the soles are at the floor"""
    a = np.loadtxt(csv, delimiter=","); t = np.arange(len(a)) / 30; Q = a[:, [6, 3, 4, 5]]
    for i in range(1, len(Q)):
        if Q[i] @ Q[i - 1] < 0: Q[i] *= -1
    n = int(seconds * 50); T = start + np.arange(n + VIEW) / 50
    if T[-1] > t[-1]: raise SystemExit(f"the motion ends at {t[-1]:.1f} s; {T[-1]:.1f} s are needed")
    P, S, J = CubicSpline(t, a[:, :3]), CubicSpline(t, Q), CubicSpline(t, a[:, 7:])
    q, dq = S(T), S(T, 1); s = np.linalg.norm(q, axis=1, keepdims=True); q, dq = q / s, dq / s
    w, x, y, z = q.T; dw, dx, dy, dz = dq.T
    om = 2 * np.stack([w * dx - x * dw - y * dz + z * dy, w * dy - y * dw - z * dx + x * dz, w * dz - z * dw - x * dy + y * dx], 1)
    return n, P(T) - [*P(T[0])[:2], -shift], q, J(T), P(T, 1), om, J(T, 1)


@functools.lru_cache(1)
def world(scene):
    """the scene of the release, loaded once: its meshes take half a gigabyte"""
    m = mujoco.MjModel.from_xml_path(scene); m.opt.timestep = 0.005; return m


def follow(motion, start=0.0, seconds=10.0, shift=0.0, view=False, scene=SCENE, **weights):
    """one run; returns kept, seconds until the failure, why, distance to the motion at the end (m), milliseconds of every step, path (qpos of the scene, 50 rows a second)"""
    n, pos, quat, q, vel, om, dq = load(motion, start, seconds, shift)
    m = world(scene); d, r = mujoco.MjData(m), mujoco.MjData(m)                                                      # d: the robot, r: the motion
    iq = np.array([m.joint(j + "_joint").qposadr[0] for j in JOINTS]); iv = np.array([m.joint(j + "_joint").dofadr[0] for j in JOINTS]); ia = np.array([m.actuator(j).id for j in JOINTS])
    fa = np.setdiff1d(np.arange(m.nu), ia); fj = m.actuator_trnid[fa, 0]; fq, fv = m.jnt_qposadr[fj], m.jnt_dofadr[fj]      # fingers: a weak spring holds them open
    lim, flim = m.actuator_ctrlrange[ia, 1], m.actuator_ctrlrange[fa, 1]; fz = np.clip(0, *m.jnt_range[fj].T)
    ends = [m.body(b).id for b in ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")]
    c = Tracker(**weights); c.reset(); kp, kd = c.body.n.kp, c.body.n.kd                                                      # the gains of the SONIC release

    def put(x, k): x.qpos[:3], x.qpos[3:7], x.qpos[iq], x.qpos[fq] = pos[k], quat[k], q[k], fz
    put(d, 0); d.qvel[:3], d.qvel[3:6], d.qvel[iv] = vel[0], om[0], dq[0]; floor = m.geom("floor").id
    for _ in range(3):                                                                                              # lifted, if a part starts in the floor
        mujoco.mj_forward(m, d); d.qpos[2] += min(max([-d.contact.dist[i] for i in range(d.ncon) if floor in d.contact.geom[i]] + [0]), 0.03)
    window = None
    if view:
        from mujoco import viewer
        window = viewer.launch_passive(m, d)
    u = q[0] + kd / kp * dq[0]; path, ms, lost, why, off = [d.qpos.copy()], [], None, "", []
    for k in range(n):
        w = slice(k, k + VIEW); t0 = time.perf_counter()
        # joints, IMU, its own last command, and the motion ahead. Place and speed of the pelvis are NOT given
        u = c.act(dict(q=d.qpos[iq].copy(), dq=d.qvel[iv].copy(), quat=d.qpos[3:7].copy(), gyro=d.qvel[3:6].copy(), last_action=u.copy(), ref_q=q[w], ref_dq=dq[w], ref_quat=quat[w], ref_pos=pos[w]))
        ms.append(1e3 * (time.perf_counter() - t0))
        for _ in range(4):                                                                                          # motors: 200 times a second, as in the release
            d.ctrl[ia] = np.clip(kp * (u - d.qpos[iq]) - kd * d.qvel[iv], -lim, lim); d.ctrl[fa] = np.clip(1.5 * (fz - d.qpos[fq]) - 0.1 * d.qvel[fv], -flim, flim); mujoco.mj_step(m, d)
        path.append(d.qpos.copy()); put(r, k + 1); mujoco.mj_kinematics(m, r); now = d.qpos.copy(); mujoco.mj_kinematics(m, d)
        dz = np.abs(d.xpos[ends, 2] - r.xpos[ends, 2]).max(); turn = 2 * np.arccos(min(1, abs(now[3:7] @ quat[k + 1]))); off.append(np.linalg.norm(now[:2] - pos[k + 1, :2]))
        if lost is None and (dz > 0.25 or turn > 1): lost, why = (k + 1) / 50, "height" if dz > 0.25 else "orientation"
        if window:
            window.cam.lookat[:] = now[:3]; window.sync(); time.sleep(max(0, 0.02 - (time.perf_counter() - t0)))
            if not window.is_running(): break
        elif lost is not None: break
    return dict(kept=lost is None and len(off) == n, seconds=lost or len(off) / 50, why=why, off=float(off[-1]), ms=ms, path=np.array(path))


def main():
    p = argparse.ArgumentParser(); p.add_argument("motion", help="name (walk2_subject1) or path of a csv file"); p.add_argument("--start", type=float, default=0); p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--view", action="store_true"); p.add_argument("--save"); p.add_argument("--scene", default=SCENE); o = p.parse_args()
    f = o.motion if os.path.exists(o.motion) else os.path.join(ROOT, "data", "g1", o.motion + ".csv")
    if not os.path.exists(f) or not os.path.exists(o.scene): raise SystemExit("not found: " + (f if not os.path.exists(f) else o.scene) + "   (python scripts/get_data.py)")
    x = follow(f, o.start, o.seconds, view=o.view, scene=o.scene)
    if o.save: np.savez_compressed(o.save, qpos=x["path"])
    print(f"{'KEPT' if x['kept'] else 'LOST'}  {x['seconds']:.2f} s  {x['why']};  {x['off']:.2f} m beside the motion at the end;  {np.mean(x['ms'][1:]):.1f} ms a step (first {x['ms'][0]:.0f})")


if __name__ == "__main__":
    main()
