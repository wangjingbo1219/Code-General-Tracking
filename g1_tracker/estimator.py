"""State of the robot WITHOUT A SIMULATOR: height and velocity of the trunk, and whether commands act one step late. g1body.c is its calculator.

    E = Estimator(Body())        what it learns about the masses goes into this body at once: the planner may use the same one
    q, v = E.start(obs)          first observation;  q (36) = place, quaternion w x y z, 29 joints;  v (35) = velocity (world), turning rate (pelvis frame), joint rates
    q, v = E.update(obs)         every 20 ms, after the robot moved. Read of obs: q dq quat gyro last_action; ref_pos only in start() (place and velocity of the first frame)
    E.delay                      0: a command acts at once, 1: it acts one step (20 ms) late
    E.P, E.sd                    covariance (7 x 7) and standard deviation of velocity x y z, height, error of the acceleration x y z
    E.b                          learnt: what the acceleration is wrong by (m/s2, slowly changing)
    E.friction, E.extra          learnt: dry friction of the 29 joints (Nm); mass more than in the numbers (kg): left hand, right hand, trunk
    E.force, E.pb                force of the floor (N, mean over the last step) at the ends of the capsules, and the body of each (1 = pelvis)

How: nothing is simulated. (1) Change of momentum over the last 20 ms, from two readings of joints and gyro, minus what the motors gave (their law is known) = forces from outside.
(2) Least squares: which pushing forces at points near the floor, between own limbs and at the ends of joints, and which acceleration of the pelvis, explain these 35 numbers? Robust: a row that does
not fit counts less. What stays unexplained in the same way again and again is learnt as friction of the joints and mass of hands and trunk. (3) velocity = old velocity + acceleration x 20 ms.
(4) Points that carry load for some time stand still and lie on the floor: this holds velocity and height (Kalman filter with 7 states;
the last three are the error of the acceleration, always the same way: small errors of the equations, a hand that presses on the hip)."""
import numpy as np
from scipy.optimize import nnls
from .g1body import NV

H, G = 0.02, 9.81
HEAVY = (23, 30, 16)                      # bodies whose mass is learnt: left hand, right hand, trunk
PAR = dict(
    # 2 forces
    h_c=0.015, h_soft=0.004,              # points below this height can carry (m); a force higher up costs more
    mu=1.5, s_f=400.0,                    # friction cone (wide: four edges); size of a force (N)
    s_lin=3.0, s_ang=1.5, s_leg=0.3, s_arm=0.05,      # what the rows may be wrong: force (N), moment, legs + waist, arms (Nm)
    adapt=0.3, irls=2, c_rob=3.0,         # ... more where it was wrong lately; rounds and width of the robust weights
    near=0.003, lim=0.003,                # own limbs closer than this touch (m); joint closer to its end than this (rad) is pushed back
    # what is learnt
    learn=1, l_fric=0.2, l_same=0.7, l_mass=0.4, l_noise=2.0, l_walk=0.0003,
    # 3 prediction
    q_v=0.001, q_rel=0.005, q_z=0.0003, b_0=0.1, b_w=0.02, b_t=2.0,      # what the acceleration is wrong by, always the same way: size at the start, change per step (m/s2), fades in b_t s
    # 4 points at rest: speed error n_v + t_v / steps on the floor (m/s); height n_z + t_z / steps (m); lie sink deep; heavier tails: nu
    f_on=15.0, n_v=0.005, t_v=0.2, nu=4.0, sink=0.0004, n_z=0.0005, t_z=0.005, z_low=0.02, f_up=60.0, n_one=0.001,
    delay=-1,                             # -1: find out
)
_t = (np.arange(10) / 10.0)[:, None]
_H = np.stack([2 * _t ** 3 - 3 * _t ** 2 + 1, _t ** 3 - 2 * _t ** 2 + _t, -2 * _t ** 3 + 3 * _t ** 2, _t ** 3 - _t ** 2])
Z3, D32, JJ = np.zeros(3), np.arange(32), np.arange(29)


def turn(a, b):
    """rotation vector from quaternion a to b, in the frame of a"""
    w = a @ b
    r = a[0] * b[1:] - b[0] * a[1:] - np.array([a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]])
    if w < 0: w, r = -w, -r
    n = np.sqrt(r @ r)
    return r * (2 * np.arctan2(n, w) / n if n > 1e-12 else 2.0)


def push(A, y):
    """least squares with x >= 0"""
    try:
        return nnls(A, y)[0]
    except RuntimeError:                                                # it can run in circles: leave out what pulls, one round after the other
        on = np.ones(A.shape[1], bool); x = np.zeros(A.shape[1])
        for _ in range(12):
            x[:] = 0; x[on] = np.linalg.lstsq(A[:, on], y, rcond=None)[0]
            if (x >= 0).all() or not on.any(): break
            on &= x > 0
        return np.maximum(x, 0)


class Estimator:
    def __init__(self, body, **kw):
        assert set(kw) <= set(PAR), kw
        self.p = P = dict(PAR, **kw)
        self.B, n = body, body.n
        pb, pc, pr = [], [], []                                         # points that can rest on the floor: ends of the capsules, but not the middle of the sole
        for name, b, e0, e1, r, l in zip(n.cap_name, n.cap_body, n.cap_a, n.cap_b, n.cap_rad, n.cap_len):
            for e in ((e0, e1) if l > 0 else (e0,)):
                if "foot" in name and (name[-1] in "35" or name[-1] in "17" and e[0] < 0.09): continue
                pb.append(b); pc.append(e); pr.append(r)
        self.pb, self.pc, self.pr = np.array(pb), np.array(pc), np.array(pr)
        m = P["mu"]
        self.edge = np.array([[m, 0, 1], [-m, 0, 1], [0, m, 1], [0, -m, 1.0]])
        self.s0 = np.concatenate([np.full(3, P["s_lin"]), np.full(3, P["s_ang"]), np.full(15, P["s_leg"]), np.full(14, P["s_arm"])]) ** 2
        self.extra = np.zeros(3)
        self.restarts = 0
        self.least = -0.3 * n.mass[list(HEAVY)]                         # a hand or the trunk may be learnt lighter by a third, not more; heavier by 5 kg

    def _look(self, Q, q, v=None):
        """body at the origin in this pose; the lowest point of every capsule end"""
        s = self.B.state(np.concatenate([Z3, Q, q]), v, deriv=False)
        x = s.xpos[self.pb] + (s.xmat[self.pb] @ self.pc[:, :, None])[:, :, 0]
        x[:, 2] -= self.pr
        return s, x

    @property
    def friction(self): return self.th[:29]

    @property
    def sd(self): return np.sqrt(self.P.diagonal())

    # ---- first observation ------------------------------------------------------------------------------------------------------
    def start(self, obs):
        P, B, r = self.p, self.B, obs["ref_pos"]
        self.k, self.seen = 0, [obs]
        for bd, kg in zip(HEAVY, self.extra): B.heavier(bd, -kg)        # forget what was learnt before
        self.extra = np.zeros(3)
        self.last = (obs["q"].copy(), obs["dq"].copy(), obs["quat"].copy(), obs["gyro"].copy())
        self.sent = [obs["last_action"].copy()]
        q = np.concatenate([Z3, obs["quat"], obs["q"]])
        self.x, self.L = self._look(obs["quat"], obs["q"])[1], B.limbs(q, P["near"])
        self.mom = B.momentum(q, np.concatenate([Z3, obs["gyro"], obs["dq"]]))
        self.pos = r[0].copy(); self.pos[2] += max(0.0, -(self.x[:, 2].min() + r[0, 2]))      # as the reference; lifted, if a part would be in the floor
        self.v = (-11 * r[0] + 18 * r[1] - 9 * r[2] + 2 * r[3]) / (6 * H)
        self.P = np.diag([0.02 ** 2] * 3 + [0.001 ** 2] + [P["b_0"] ** 2] * 3)
        self.b = np.zeros(3)
        self.delay, self.score = max(P["delay"], 0), np.zeros(2)
        self.on, self.force = np.zeros(len(self.pb), int), np.zeros((len(self.pb), 3))
        self.s2, self.acc = np.zeros(NV), np.zeros(3)
        self.th = np.zeros(32)                                          # friction (29), masses since they last went into the numbers (3)
        self.Pth = np.zeros((32, 32))
        self.Pth[:29, :29] = P["l_fric"] ** 2 * (P["l_same"] + (1 - P["l_same"]) * np.eye(29))      # joints of one robot are alike
        self.Pth[29:, 29:] = P["l_mass"] ** 2 * np.eye(3)
        return self._out()

    def _out(self):
        q, dq, Q, g = self.last
        return np.concatenate([self.pos, Q, q]), np.concatenate([self.v, g, dq])

    def _motors(self, q, q1, u):
        """mean torque over the step for the command u, on the smooth path q (10 points) of the joints"""
        n = self.B.n
        dq = np.diff(q, axis=0, append=q1[None]) * (10 / H)
        return np.clip(n.kp * (u - q) - n.kd * dq, -n.tmax, n.tmax).mean(0)

    # ---- one step -----------------------------------------------------------------------------------------------------------------
    def update(self, obs):
        try:
            return self._update(obs)
        except (ValueError, np.linalg.LinAlgError):                     # numbers ran away (seen only with very noisy sensors): begin again from here
            k, d, v = self.k, self.delay, self.v
            self.start(dict(obs, ref_pos=np.tile(np.where(np.isfinite(self.pos), self.pos, 0.7), (4, 1))))
            self.delay, self.k, self.v = d, max(k, 25), np.where(np.isfinite(v), v, 0)
            self.restarts += 1
            return self._out()

    def _update(self, obs, again=False):
        P, B, n_ = self.p, self.B, self.B.n
        self.k += 1; k = self.k
        if k <= 12: self.seen.append(obs)
        q0, d0, Q0, g0 = self.last
        q1, d1, Q1, g1 = self.last = (obs["q"].copy(), obs["dq"].copy(), obs["quat"].copy(), obs["gyro"].copy())
        self.sent = self.sent[-1:] + [obs["last_action"].copy()]        # the command of the step before, the command given 20 ms ago

        # ---- 1 change of momentum = motors + weight + forces from outside (N, mean over the step). The path between two readings is a cubic
        qa, va = np.concatenate([Z3, Q1, q1]), np.concatenate([Z3, g1, d1])
        s1, x1 = self._look(Q1, q1)
        L1 = B.limbs(qa, P["near"])
        p0, b0 = self.mom
        p1, b1 = self.mom = B.momentum(qa, va)
        Qm = Q0 + (1 if Q0 @ Q1 > 0 else -1) * Q1
        qm = np.concatenate([Z3, Qm / np.sqrt(Qm @ Qm), 0.5 * (q0 + q1) + H / 8 * (d0 - d1)])
        vm = np.concatenate([Z3, 1.5 * turn(Q0, Q1) / H - 0.25 * (g0 + g1), 1.5 * (q1 - q0) / H - 0.25 * (d0 + d1)])
        bm = B.momentum(qm, vm)[1]
        sm, x = self._look(qm[3:7], qm[7:], vm)
        M = sm.M
        path = _H[0] * q0 + _H[1] * H * d0 + _H[2] * q1 + _H[3] * H * d1
        tau = self._motors(path, q1, self.sent[1 - self.delay])
        need = (p1 - p0) / H - (b0 + 4 * bm + b1) / 6                   # 35 numbers; what is still missing is M[:, :3] * acceleration of the pelvis
        need[6:] -= tau

        # ---- 2a which forces are possible: columns C (each >= 0), rid: how unlikely
        height = np.minimum(np.minimum(self.pos[2] + 0.5 * H * self.v[2] + x[:, 2], self.pos[2] + self.x[:, 2]), self.pos[2] + H * self.v[2] + x1[:, 2])
        c = np.nonzero(height < P["h_c"] + 2 * np.sqrt(self.P[3, 3]))[0]
        n = len(c)
        cols, rid = [np.zeros((0, NV))], [np.zeros(0)]
        if n:
            cols.append((self.edge @ sm.jac(x[c], self.pb[c])).reshape(4 * n, NV))
            rid.append(np.repeat(np.exp(np.clip(height[c], 0, 0.05) / P["h_soft"]) / P["s_f"], 4))
        L = B.limbs(qm, P["near"])
        for o in (self.L, L1):                                          # own limbs that touch in the middle, at the beginning or at the end of the step
            have = {(a[0], a[1]) for a in L}
            L = np.concatenate([L, [a for a in o if (a[0], a[1]) not in have] or L[:0]])
        self.L = L1
        if len(L):
            i1, i2, xl, nl, gap = L[:, 0].astype(int), L[:, 1].astype(int), L[:, 2:5], L[:, 5:8], L[:, 8]
            t1 = np.cross(nl, np.where(abs(nl[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]])); t1 /= np.sqrt((t1 * t1).sum(1))[:, None]; t2 = np.cross(nl, t1)
            e = np.stack([nl + t1, nl - t1, nl + t2, nl - t2], 1)
            cols.append((e @ (sm.jac(xl, i2) - sm.jac(xl, i1))).reshape(-1, NV)); rid.append(np.repeat(np.exp(np.clip(gap, 0, 1) / 0.002) / 100, 4))
        for j, s in ((np.nonzero(np.minimum(q0, q1) < n_.lo + P["lim"])[0], 1.0), (np.nonzero(np.maximum(q0, q1) > n_.hi - P["lim"])[0], -1.0)):
            if len(j):
                e = np.zeros((len(j), NV)); e[np.arange(len(j)), 6 + j] = s; cols.append(e); rid.append(np.full(len(j), 1 / 50.0))
        cols, rid = np.concatenate(cols), np.concatenate(rid)

        # ---- 2b what this robot has more than its numbers: Y * (friction, masses)
        s = 0.5 * (np.tanh(d0 / 0.05) + np.tanh(d1 / 0.05))
        dv = np.concatenate([Z3, (g1 - g0) / H, (d1 - d0) / H])
        Y = np.zeros((NV, 32)); Y[6 + JJ, JJ] = s
        for i, bd in enumerate(HEAVY): Y[:, 29 + i] = B.share(qm, vm, dv, bd)
        Jc = sm.jac(np.array([sm.xpos[b] + sm.xmat[b] @ n_.com[b] for b in HEAVY]), HEAVY).transpose(0, 2, 1)
        M3 = M[:, :3] + np.tensordot(self.th[29:], Jc, 1)
        stick = np.zeros(NV); stick[6:] = self.th[:29] ** 2 * (1 - s ** 2)           # a joint at rest: friction has any sign
        need = need + Y @ self.th
        sig = np.sqrt(self.s0 + stick + P["adapt"] * self.s2 + Y ** 2 @ self.Pth.diagonal())

        # ---- 2c forces f and acceleration of the pelvis; rows that do not fit count less
        w = np.ones(NV)
        for it in range(P["irls"] + 1):
            W = np.sqrt(w) / sig
            A, y, C = M3 * W[:, None], need * W, cols.T * W[:, None]
            Qa, Ra = np.linalg.qr(A)
            f = push(np.vstack([C - Qa @ (Qa.T @ C), np.diag(rid)]), np.concatenate([y - Qa @ (Qa.T @ y), np.zeros(len(rid))])) if len(rid) else rid
            acc = np.linalg.solve(Ra, Qa.T @ (C @ f - y))
            res = need + M3 @ acc - cols.T @ f
            if it < P["irls"]: w = 1 / (1 + (res / (P["c_rob"] * sig)) ** 2)
        self.acc = acc
        self.force[:] = 0
        if n: self.force[c] = f[:4 * n].reshape(n, 4) @ self.edge
        on = f > 0

        # ---- 2d is it the command of now or the one of the step before? Whose residuals are smaller
        if P["delay"] < 0:
            D = np.zeros(NV); D[6:] = tau - self._motors(path, q1, self.sent[self.delay])
            Z = np.concatenate([A, C[:, on]], 1)
            BB = Z.T @ Z; i = np.arange(3, len(BB)); BB[i, i] += rid[on] ** 2
            D = D - (Z @ np.linalg.solve(BB, Z.T @ (W * D))) / W                     # forces and acceleration would have taken their part of it
            size = lambda r: np.minimum((r / sig)[6:] ** 2, 9).sum()
            self.score = 0.98 * self.score
            self.score[self.delay] += size(res); self.score[1 - self.delay] += size(res + D)
            if self.score[1 - self.delay] < self.score[self.delay] - (5 if k < 25 else 60):
                self.score, self.delay = np.zeros(2), 1 - self.delay
                if k <= 12 and not again:                                            # early: go through the first steps once more with the right command
                    seen, d = self.seen, self.delay
                    self.start(seen[0]); self.delay = d
                    for o in seen[1:]: self._update(o, True)
                    self.seen = seen
                    return self._out()

        # ---- 2e how sure is the acceleration; learn
        S = np.linalg.inv(np.eye(NV) + (C[:, on] / rid[on] ** 2) @ C[:, on].T)       # rows and unknown forces together
        SA = S @ A
        Pa = np.linalg.inv(A.T @ SA)
        if P["learn"]:
            Y[:, 29:] += (Jc @ acc).T
            HY = W[:, None] * Y
            I = HY.T @ (S - SA @ Pa @ SA.T) / P["l_noise"] ** 2                      # what is left after forces and acceleration took their part
            self.Pth[D32, D32] += P["l_walk"] ** 2
            self.Pth = np.linalg.solve(np.eye(32) + self.Pth @ (I @ HY), self.Pth); self.Pth = 0.5 * (self.Pth + self.Pth.T)
            self.th = self.th - self.Pth @ (I @ (W * res))
            self.th[:29] = np.maximum(self.th[:29], 0)
            self.th[29:] = np.clip(self.th[29:], self.least - self.extra, 5.0 - self.extra)
        self.s2 = 0.98 * self.s2 + 0.02 * np.minimum(res ** 2, 9 * (self.s0 + stick + self.s2))

        # ---- 3 predict
        v0 = self.v
        keep = np.exp(-H / P["b_t"])
        ab = acc + self.b
        X = np.concatenate([v0 + H * ab, [self.pos[2] + H * v0[2] + 0.5 * H * H * ab[2]], keep * self.b])
        F = np.eye(7); F[3, 2] = H; F[JJ[:3], JJ[4:7]] = H; F[3, 6] = 0.5 * H * H; F[JJ[4:7], JJ[4:7]] = keep
        self.P = F @ self.P @ F.T
        self.P[:3, :3] += Pa * H * H + np.eye(3) * (P["q_v"] ** 2 + (P["q_rel"] * H) ** 2 * (acc[0] ** 2 + acc[1] ** 2 + (acc[2] + G) ** 2))
        self.P[3, 3] += P["q_z"] ** 2
        self.P[JJ[4:7], JJ[4:7]] += P["b_w"] ** 2

        # ---- 4 points that carry load stand still and lie on the floor; just landed: they still move
        self.x = x = x1
        load = self.force[:, 2]
        self.on = np.where(load > P["f_on"], self.on + 1, 0)
        c = np.nonzero((self.on > 0) & (X[3] + x[:, 2] < P["h_c"] + 2 * np.sqrt(self.P[3, 3])))[0]
        if len(c):
            b, on = self.pb[c], self.on[c].astype(float)
            share = np.array([load[c][b == i].sum() for i in b]) / load[c]           # several points of one body count as one
            still = -(s1.jac(x[c], b) @ va)                                  # velocity of the pelvis, if this point stands still
            s2 = (P["n_v"] ** 2 + (P["t_v"] / on) ** 2)[:, None]
            s2 = s2 * (1 + ((still - X[:3]) ** 2 / (s2 + self.P.diagonal()[:3])).sum(1) / P["nu"])[:, None] * share[:, None]
            z = -P["sink"] - x[c, 2]                                                 # height of the pelvis, if it lies on the floor
            sz = P["n_z"] ** 2 + (P["t_z"] / on) ** 2
            sz = sz * (1 + (z - X[3]) ** 2 / (sz + self.P[3, 3]) / P["nu"]) * share
            I = np.concatenate([np.full(3, (1 / s2).sum()), [(1 / sz).sum()], Z3])
            y = np.concatenate([(still / s2).sum(0), [(z / sz).sum()], Z3])
            GP = np.linalg.solve(np.eye(7) + self.P * I, self.P)
            X = X + GP @ (y - I * X)
            self.P = 0.5 * (GP + GP.T)
        d = max(-(X[3] + x[:, 2].min() + P["z_low"]), 0)                             # nothing lies deep in the floor
        if not d:
            for i in set(self.pb[load > P["f_up"]].tolist()): d = min(d, -(X[3] + x[self.pb == i, 2].min()))      # what carries is not above it
        if d:
            g = self.P[:, 3] / (self.P[3, 3] + P["n_one"] ** 2)
            X = X + g * d; self.P = self.P - np.outer(g, self.P[3])

        if k % 10 == 0 and abs(self.th[29:]).max() > 0.01:                           # learnt masses go into the numbers of the robot
            for i, bd in enumerate(HEAVY): B.heavier(bd, self.th[29 + i])
            self.extra = self.extra + self.th[29:]; self.th[29:] = 0
            self.mom = B.momentum(qa, va)
        if not (np.isfinite(X).all() and np.isfinite(self.P).all() and np.isfinite(self.th).all() and np.isfinite(self.s2).all()): raise ValueError
        self.v, self.b = X[:3], np.clip(X[4:], -3, 3)
        self.pos = np.array([self.pos[0] + 0.5 * H * (v0[0] + X[0]), self.pos[1] + 0.5 * H * (v0[1] + X[1]), X[3]])
        return self._out()
