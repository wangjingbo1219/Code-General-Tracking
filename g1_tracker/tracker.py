"""A motion tracker for the G1 in plain code, with its OWN PHYSICS: no MuJoCo, no other library of physics, no network, no table of a clip. 28 December 2026.
The physics is g1body.c (rigid bodies + a simple contact law); the state comes from estimator.py (nothing simulated).

1. PREVIEW. The body is linearised around every step of the reference that is in view (0.86 s). Points of the body near the floor carry it, when the motion needs a push from
   the floor; their forces come from non-negative least squares inside the friction cone; in the linear model they are stiff dampers. A Riccati sweep backwards gives what an
   error costs from there on. No rule for steps, ankles or hips is written: they come out of the sweep.
2. LOOK-AHEAD. In every control step the next 20 steps (0.4 s) are simulated with our own body and contact law from the estimated state, with the exact derivative of every step, and
   the plan is improved by one Riccati pass (iLQR, warm started). The new plan is tried once in the simulation; if it is not better only 0.3 of the change is taken.
3. ESTIMATOR (estimator.py). Velocity and height of the trunk from joints, IMU and the known motors: balance of momentum + points at rest. It also finds a delay of one step, and
   learns the dry friction of the joints and the masses of hands and trunk; the planner uses both.
Files beside this one: g1body.c, g1body.py (compiles and calls it), estimator.py, g1_numbers.npz (the numbers of the robot)."""
import numpy as np
from scipy.linalg.lapack import sposv
from .estimator import Estimator, push
from .g1body import Body

H, NV, NX, NU = 0.02, 35, 70, 29
F32 = np.float32
JX, DU = np.arange(6, NV), np.arange(NU)
PAR = dict(
    n=20, late=4, sub=5, sub2=3, ls=0.3, period=6, learn=1,                                     # look-ahead: control steps; the first `late` in `sub` parts, the others in `sub2`
    w_pos=3.0, w_z=30.0, w_rot=20.0, w_leg=6.0, w_waist=10.0, w_arm=8.0, w_ankle=1.0, w_vel=2.0, w_om=0.5, w_dq=0.01, w_end=200.0,       # what an error costs
    r_u=1.0, w_foot=300.0, w_slip=10.0, f_n=40.0, f_t=25.0, D=4000.0, K_over_D=2.0, term=1.0,
    h_c=0.03, v_c=0.8, mu=0.45, need0=0.6, need1=0.45, h_max=0.10, slip_min=0.2,                     # which points carry the reference
)


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def power(A, B, n):
    """n equal steps x <- A x + B u, one after the other"""
    if n == 1:
        return A, B
    A2, B2 = power(A, B, n // 2)
    A2, B2 = A2 @ A2, A2 @ B2 + B2
    return (A @ A2, A @ B2 + B) if n % 2 else (A2, B2)


def riccati(A, B, S, s, qu, ru, sc):
    """one step backwards: S, s value after the step (with its cost); sc = S c + s"""
    SB = S @ B
    Quu = B.T @ SB
    Quu[DU, DU] += ru
    Qux = SB.T @ A
    Qu = B.T @ sc
    if qu is not None:
        Qu = Qu + qu
    _, sol, _ = sposv(Quu, np.column_stack([Qux, Qu]).astype(F32), lower=1)
    K, k = -sol[:, :-1], -sol[:, -1]
    Pm = A.T @ (S @ A) + Qux.T @ K
    return K, k, 0.5 * (Pm + Pm.T), A.T @ sc + Qux.T @ k


class Preview:
    """linear model and costs of one step of the reference"""

    def __init__(self, P, body):
        self.P, self.body, self.n = P, body, body.n
        self.weight = body.n.mass.sum() * body.n.gravity
        q = np.zeros(NX)
        q[:2] = P["w_pos"]; q[2] = P["w_z"]; q[3:6] = P["w_rot"]
        q[6:35] = ([P["w_leg"]] * 4 + [P["w_ankle"]] * 2) * 2 + [P["w_waist"]] * 3 + [P["w_arm"]] * 14
        q[35:38] = P["w_vel"]; q[38:41] = P["w_om"]; q[41:] = P["w_dq"]
        self.Qd = np.diag(q)
        mu = P["mu"] / np.sqrt(2)
        self.pyr = np.array([[mu, mu, 1], [mu, -mu, 1], [-mu, mu, 1], [-mu, -mu, 1.0]])
        self.ends = np.array([body.id[s + b] for b in ("_ankle_roll_link", "_wrist_yaw_link") for s in ("left", "right")])

    def linear(self, M, Kq, Kv, om, const, sub=10):
        """M a + Kq dq + Kv dv = motors + const -> one control step (sub implicit parts): A (70 x 70), B (70 x 29), c (70)"""
        h = H / sub
        M1, kp = M + h * Kv, self.n.kp
        Kq[JX, JX] += kp
        M1[JX, JX] += h * self.n.kd
        rhs = np.zeros((NV, NX + NU + 1))
        rhs[:, :NV] = -h * Kq
        rhs[:, NV:NX] = M
        rhs[JX, NX + DU] = h * kp
        rhs[:, -1] = h * const
        X = np.linalg.solve(M1.astype(F32), rhs.astype(F32))
        A = np.concatenate([h * X[:, :NX], X[:, :NX]])
        B = np.concatenate([h * X[:, NX:], X[:, NX:]])
        i = np.arange(NV)
        A[i, i] += 1
        A[3:6, 3:6] -= h * skew(om)
        A, B = power(A, B, sub)
        return A, B[:, :-1], B[:, -1]

    def knot(self, qm, vm, am):
        """reference in the middle of a step (pose, velocity, acceleration)"""
        P, n_ = self.P, self.n
        d = self.body.state(qm, vm, am)
        r, bodies = d.tau, self.body.pt_body
        # which points carry the robot: near the lowest point of the body, slow, and only if the motion needs a push from the floor
        p = d.points()
        zl = max(p[:, 2].min(), 0.0)
        load = r[2] / self.weight                                          # captured flights of a small robot look like 0.6 g: they ask for a push of about 0.35
        need = 0.0 if zl > P["h_max"] else min(max(load * 3 - P["need0"], 0), 1)
        top = P["h_c"] + min(max((load - P["need1"]) * 5, 0), 1) * zl
        c = np.nonzero(p[:, 2] < top)[0] if need > 0 else np.zeros(0, int)
        if len(c):
            Jp = d.jac(p[c], bodies[c])
            vel = Jp @ vm
            s = np.clip(1.5 * (top - p[c, 2]) / P["h_c"], 0, 1) * np.clip(2 - np.linalg.norm(vel, axis=1) / P["v_c"], P["slip_min"], 1) * need
            keep = s > 0.05
            c, Jp, vel, s = c[keep], Jp[keep], vel[keep], s[keep]
        n = len(c)
        Kq, Kv, ext = d.Dq, d.Dv, np.zeros(NV)
        Je = d.jac(d.xpos[self.ends], self.ends)[:, 2]
        Q, ql = self.Qd.copy(), np.zeros(NX)
        Q[:NV, :NV] += P["w_end"] * Je.T @ Je
        Q0, q0 = Q, ql
        if n:
            z = p[c, 2]
            S6 = np.array([1, 1, 1, 6, 6, 6.0])
            N = np.zeros((6 + 4 * n, 4 * n))
            N[:6] = ((self.pyr @ Jp[:, :, :6]).reshape(-1, 6) * S6).T
            N[np.arange(6, 6 + 4 * n), np.arange(4 * n)] = 0.03 / np.sqrt(np.repeat(s, 4))
            y = np.zeros(6 + 4 * n)
            y[:6] = r[:6] * S6
            f = push(N, y).reshape(n, 4) @ self.pyr
            Jf = Jp.reshape(3 * n, NV)
            ext = f.reshape(-1) @ Jf
            Kq -= d.geometric(p[c], bodies[c], f)
            Dd = np.repeat(P["D"] * s / max(1.0, n / 4), 3)
            Kv += (Jf.T * Dd) @ Jf
            Jn = Jp[:, 2]
            Kn = Dd[2::3] * P["K_over_D"]
            Kq += (Jn.T * Kn) @ Jn
            f0 = -Dd * vel.reshape(-1)
            f0[2::3] -= Kn * z
            four = 4 / max(n, 4)
            wz = P["w_foot"] * s * four                                    # the points of contact shall be at the floor
            Q[:NV, :NV] += (Jn.T * wz) @ Jn
            ql[:NV] += (wz * z) @ Jn
            Q0, q0 = Q.copy(), ql.copy()
            sl = P["w_slip"] * np.repeat(s, 3) * four                      # near future: they shall not slip (the forces come from the simulated contacts)
            Q0[NV:, NV:] += (Jf.T * sl) @ Jf
            q0[NV:] += (sl * vel.reshape(-1)) @ Jf
            F = np.zeros((3 * n, NX))                                      # far future: a change of the forces costs (centre of pressure, friction)
            F[:, NV:] = -Dd[:, None] * Jf
            F[2::3, :NV] = -Kn[:, None] * Jn
            wf = np.tile([1 / P["f_t"] ** 2, 1 / P["f_t"] ** 2, 1 / P["f_n"] ** 2], n) * four
            Q += (F.T * wf) @ F
            ql += (wf * f0) @ F
        tau = r - ext
        tj = np.clip(tau[6:], -n_.tmax, n_.tmax)
        const = np.concatenate([-tau[:6], tj - tau[6:]])
        if n:
            const = const + f0 @ Jf
        A, B, cc = self.linear(d.M, Kq, Kv, vm[3:6], const)
        return dict(A=A, B=B, c=cc, Q=Q.astype(F32), q=ql.astype(F32), Q0=Q0.astype(F32), q0=q0.astype(F32), u=qm[7:] + (tj + n_.kd * vm[6:]) / n_.kp)


class Tracker:
    def __init__(self, body=None, est=None, **kw):
        assert set(kw) <= set(PAR), kw
        self.P = P = dict(PAR, **kw)
        self.body = Body(**(body or {}))
        self.pre = Preview(P, self.body)
        self.E = Estimator(self.body if P["learn"] else Body(), **(est or {}))      # the same body: the masses that the estimator learns are those of the planner
        self.sub = [P["sub"] if i < P["late"] else P["sub2"] for i in range(P["n"])]
        self.reset()

    def reset(self):
        self.k = self.delay = 0
        self.rows, self.vb, self.knots, self.val, self.pol, self.plan = {}, {}, {}, {}, {}, {}      # reference, its velocity, linear models, value and policy of the preview, plan
        self.sw = None

    # ---- reference --------------------------------------------------------------------------------------------------------------
    def _row(self, i, obs, j):
        q = np.concatenate([obs["ref_pos"][j], obs["ref_quat"][j], obs["ref_q"][j]])
        self.rows[i] = (q, obs["ref_dq"][j].copy())
        if i - 1 in self.rows:
            self.vb[i - 1] = self.body.diff(self.rows[i - 1][0], q)[:6] / H

    def _vg(self, i):
        """velocity of the reference at row i (35)"""
        a, b = self.vb.get(i - 1), self.vb.get(i)
        base = b if a is None else a if b is None else 0.5 * (a + b)
        return np.concatenate([base, self.rows[i][1]])

    def _ref(self, i):
        i = min(i, self.last - 1)
        return self.rows[i][0], self._vg(i)

    def _error(self, i, q, v):
        """state minus reference i (70)"""
        qr, vr = self._ref(i)
        return np.concatenate([self.body.diff(qr, q), v - vr])

    def _knot(self, i):
        (q0, dq0), (q1, dq1) = self.rows[i], self.rows[i + 1]
        qm = 0.5 * (q0 + q1)
        a = q0[3:7] + (1 if q0[3:7] @ q1[3:7] > 0 else -1) * q1[3:7]
        qm[3:7] = a / np.linalg.norm(a)
        qm[7:] += H / 8 * (dq0 - dq1)
        vm = np.concatenate([self.vb[i], (q1[7:] - q0[7:]) / H])
        lo = max(i - 1, self.first)
        self.knots[i] = self.pre.knot(qm, vm, (self._vg(i + 2) - self._vg(lo)) / ((i + 2 - lo) * H))

    def _sweep(self, count):
        """the Riccati sweep over the preview, from its end backwards, a few steps at a time"""
        s = self.sw
        while count > 0 and s["i"] >= s["low"]:
            i = s["i"]
            kn = self.knots[i]
            S, l = s["P"] + kn["Q"], s["p"] + kn["q"]
            K, k, s["P"], s["p"] = riccati(kn["A"], kn["B"], S, l, None, self.P["r_u"], S @ kn["c"] + l)
            s["pol"][i], s["val"][i] = (K, k), (s["P"], s["p"])
            s["i"] -= 1
            count -= 1

    def _new_sweep(self, low):
        self.sw = dict(i=self.last - 3, low=low, P=np.eye(NX, dtype=F32) * self.P["term"], p=np.zeros(NX, F32), pol={}, val={})

    # ---- one step ------------------------------------------------------------------------------------------------------------------
    @np.errstate(over="ignore", invalid="ignore")
    def act(self, obs):
        P, k, N, W = self.P, self.k, self.P["n"], self.P["period"]
        if k == 0:
            self.last, self.first = 45, 0
            for j in range(46):
                self._row(j, obs, j)
            for i in range(43):
                self._knot(i)
            self._new_sweep(0); self._sweep(99)
            self.val, self.pol = self.sw["val"], self.sw["pol"]
            q, v = self.E.start(obs)
        else:
            self.last, self.first = k + 45, max(0, k - 3)
            self._row(self.last, obs, 45)
            self._knot(k + 42)
            for t in (self.rows, self.vb, self.knots):
                t.pop(k - 5, None)
            q, v = self.E.update(obs)
            self.delay = self.E.delay
            if k % W == 1:                                      # the Riccati sweep over the preview runs in W parts; a finished one is used for the next W steps
                self.val, self.pol = self.sw["val"], self.sw["pol"]
                self._new_sweep(k + W + N - 1)
            self._sweep(-(-(self.last - 2 - self.sw["low"]) // W))
        s = k + self.delay
        if self.delay:                                          # the last action still acts for one step: look one step ahead
            q, v = self.body.step(q, v, self.sent)
        self._improve(q, v, s)
        u = self.plan[s][1]
        if not np.all(np.isfinite(u)):                          # numbers ran away in a fall: start again from the preview
            u = self.knots[s]["u"].copy()
            self.plan = {}
        self.sent = u
        self.k += 1
        return u + P["learn"] * self.E.friction * np.tanh(obs["dq"] / 0.05) / self.body.n.kp

    # ---- look-ahead ------------------------------------------------------------------------------------------------------------------
    def _simulate(self, q, v, s, plan, lin):
        """the next N steps under a plan {step: (error e, command u, feedback K)}: command = u + K (error - e)"""
        N = self.P["n"]
        ref = [self._ref(s + i) for i in range(N + 1)]
        e, u, K = zip(*(plan[s + i] for i in range(N)))
        return self.body.roll(q, v, np.array(u), self.sub, qr=np.array([a[0] for a in ref]), vr=np.array([a[1] for a in ref]), e0=np.array(e), K=np.array(K), lin=lin)

    def _cost(self, r, s):
        t, N = 0.0, self.P["n"]
        for i in range(N):
            kn = self.knots[s + i]
            e = r.E[i + 1].astype(F32)
            du = r.U[i] - kn["u"]
            t += 0.5 * e @ (kn["Q0"] @ e) + kn["q0"] @ e + 0.5 * self.P["r_u"] * du @ du
        S, l = self.val[s + N]
        return t + 0.5 * e @ (S @ e) + l @ e

    def _improve(self, q, v, s):
        """simulate under the last plan (where it ends: the preview policy) from the state q, v at step s; one Riccati pass over the simulated steps, with the value of the preview at their end"""
        N, ru, plan = self.P["n"], self.P["r_u"], {}
        for j in range(s, s + N):
            K, k = self.pol[j if j in self.pol else min(self.pol)]
            plan[j] = self.plan.get(j) or (np.zeros(NX), self.knots[j]["u"] + k, K)
        r = self._simulate(q, v, s, plan, 1)
        E = r.E.astype(F32)
        S, l = self.val[s + N]
        l = l + S @ E[N]
        new = {}
        for i in range(N - 1, -1, -1):
            kn = self.knots[s + i]
            S = S + kn["Q0"]
            l = l + kn["Q0"] @ E[i + 1] + kn["q0"]
            K, k, S, l = riccati(r.A[i], r.B[i], S, l, (ru * (r.U[i] - kn["u"])).astype(F32), ru, l)
            new[s + i] = (r.E[i], r.U[i] + k, K)
        if self._cost(r, s) < self._cost(self._simulate(q, v, s, new, None), s):       # is the new plan really better in the simulation? else a shorter step
            for i in range(N):
                e, u, K = new[s + i]
                new[s + i] = (e, r.U[i] + self.P["ls"] * (u - r.U[i]), K)
        self.plan = new
