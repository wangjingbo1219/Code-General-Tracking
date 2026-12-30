"""The body of the Unitree G1 in our own formulas (g1body.c). Needs numpy and gcc, no MuJoCo.

    B = Body()                                  numbers from g1_numbers.npz;  Body(mu=0.6), Body(numbers=dict(mass=...)) change them
    s = B.state(q, v, a)                        s.xpos s.xmat s.xquat s.cdof s.com s.M s.tau s.Dq s.Dv   (tau = inverse dynamics; Dq, Dv: its derivatives, [i, j] = tau i with j)
    J = s.jac(points, bodies)                   n x 3 x 35
    q1 = B.integrate(q, dq);  dq = B.diff(q, q1)
    q1, v1 = B.step(q, v, u, n=10, h=0.002)     with motors, floor, limits, own limbs
    r = B.roll(q, v, u0, sub=[5]*4 + [3]*11, lin=True, qr=..., vr=..., e0=..., K=...)     r.Q r.V r.E r.U r.A r.B
q (36), v (35) as in MuJoCo: position, quaternion w x y z, joints; velocity in the world, turning rate in the frame of the pelvis, joint rates."""
import ctypes as ct
import os
import subprocess
from types import SimpleNamespace
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NQ, NV, NU, NX = 36, 35, 29, 70

# the contact law and the solver; the order is that of the enum P_... in g1body.c
PAR = dict(law=0, w=60.0, soft=0.04, tan=0.6, k=1e5, damp=2e3, mu=0.8, mu_self=1.0, limbs=1, w_lim=50.0, soft_lim=0.05, theta=0.0, tol=1e-9, maxit=30)


OUT = [(k, s, int(np.prod(s))) for k, s in dict(xpos=(31, 3), xquat=(31, 4), xmat=(31, 3, 3), cdof=(NV, 6), com=(3,), M=(NV, NV), tau=(NV,), Dq=(NV, NV), Dv=(NV, NV)).items()]
SIZE = [sum(x[2] for x in OUT[:n]) for n in (5, 7, 9)]


def _lib():
    c, so = os.path.join(HERE, "g1body.c"), os.path.join(HERE, "libg1.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
        tmp = f"{so}.{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-fno-signed-zeros", "-fassociative-math", "-std=gnu11", "-Wall", "-Wno-misleading-indentation", "-shared", "-fPIC",
                        "-o", tmp, c, "-lm"], check=True)
        os.replace(tmp, so)                                     # several processes may do this at the same time
    l = ct.CDLL(so)
    l.g1_new.restype = ct.c_void_p
    l.g1_free.argtypes = [ct.c_void_p]
    return l


def _d(a):
    return None if a is None else ct.c_void_p(a.ctypes.data)


def _in(a, *shape):
    a = np.ascontiguousarray(a, float)
    assert a.shape == shape, (a.shape, shape)
    return a


class State(SimpleNamespace):
    def jac(self, p, b):
        """how the points p (n x 3, world) on the bodies b (n) move with each dof: n x 3 x 35"""
        p, b = np.ascontiguousarray(p, float), np.ascontiguousarray(b, np.int32)
        J = np.empty((len(p), 3, NV))
        self.body.l.g1_jac(self.body.h, _d(self.cdof), _d(self.com), len(p), _d(b), _d(p), _d(J))
        return J

    def geometric(self, p, b, f):
        """derivative of sum J' f with the pose, for forces f (n x 3) that stay as they are in the world"""
        p, b, f, G = np.ascontiguousarray(p, float), np.ascontiguousarray(b, np.int32), np.ascontiguousarray(f, float), np.empty((NV, NV))
        self.body.l.g1_geometric(self.body.h, _d(self.cdof), _d(self.com), len(p), _d(b), _d(p), _d(f), _d(G))
        return G

    def points(self):
        """the 44 touching points of the preview: lowest place of each end of a capsule (n x 3); their bodies: Body.pt_body"""
        B = self.body
        p = self.xpos[B.pt_body] + (self.xmat[B.pt_body] @ B.pt_pos[:, :, None])[:, :, 0]
        p[:, 2] -= B.pt_rad
        return p


class Body:
    def __init__(self, numbers=None, drop=(3, 5), **par):
        z = np.load(os.path.join(HERE, "g1_numbers.npz"))
        n = {k: z[k] for k in z.files}
        n.update(numbers or {})
        self.n = SimpleNamespace(**n)
        self.names, self.joints = [str(x) for x in n["names"]], [str(x) for x in n["joints"]]
        self.id = {x: i for i, x in enumerate(self.names)}
        self.pt_body, self.pt_pos, self.pt_rad = n["pt_body"], n["pt_pos"], n["pt_rad"]
        self.P = dict(PAR, mu=float(n["mu"]), mu_self=float(n["mu_self"]))
        assert set(par) <= set(PAR), set(par) - set(PAR)
        self.P.update(par)
        self.par = np.array([float(self.P[k]) for k in PAR])
        # capsules in the middle of the sole are left out: the outer ones carry the same
        keep = np.array([not any(str(c).endswith(f"foot{i}") for i in drop) for c in n["cap_name"]])
        new = np.cumsum(keep) - 1
        pair = n["pair"][keep[n["pair"]].all(1)]
        a = lambda x: np.ascontiguousarray(x, float)
        i = lambda x: np.ascontiguousarray(x, np.int32)
        self.l = _lib()
        motor = a(np.stack([n[k] for k in ("armature", "kp", "kd", "tmax", "lo", "hi")]))
        arr = [i(n["parent"])] + [a(n[k]) for k in ("pos", "quat", "axis", "mass", "com", "inertia")] + [motor]
        cap = [i(n["cap_body"][keep])] + [a(n[k][keep]) for k in ("cap_a", "cap_b", "cap_rad", "cap_len")]
        pr = i(new[pair])
        self.h = ct.c_void_p(self.l.g1_new(*map(_d, arr), ct.c_double(n["gravity"]), int(keep.sum()), *map(_d, cap), len(pr), _d(pr)))
        assert self.h

    def __del__(self):
        if getattr(self, "h", None):
            self.l.g1_free(self.h)

    def state(self, q, v=None, a=None, deriv=True):
        """everything about one state. Without v only the kinematics; without a: tau = gravity and inertia forces"""
        q = _in(q, NQ)
        if v is not None:
            v = _in(v, NV)
        if a is not None:
            a = _in(a, NV)
        o, i = np.empty(SIZE[0] if v is None else SIZE[2] if deriv else SIZE[1]), 0
        self.l.g1_state(self.h, _d(q), _d(v), _d(a), int(deriv), _d(o))
        s = State(body=self)
        for name, shape, n in OUT[:5 if v is None else 9 if deriv else 7]:
            s.__dict__[name] = o[i:i + n].reshape(shape)
            i += n
        return s

    def integrate(self, q, v, h=1.0):
        o = np.empty(NQ)
        self.l.g1_integrate(_d(_in(q, NQ)), _d(_in(v, NV)), ct.c_double(h), _d(o))
        return o

    def diff(self, q0, q1):
        """the v with integrate(q0, v) = q1"""
        o = np.empty(NV)
        self.l.g1_diff(_d(_in(q0, NQ)), _d(_in(q1, NQ)), _d(o))
        return o

    def roll(self, q, v, u0, sub, H=0.02, qr=None, vr=None, e0=None, K=None, lin=None):
        """N control steps of H seconds, step i in sub[i] parts, command u0[i] + K[i] (e_i - e0[i]) with e_i = state - reference i.
        Q (N+1 x 36), V (N+1 x 35), E (N+1 x 70), U (N x 29); where lin[i]: A (N x 70 x 70), B (N x 70 x 29), single precision, the derivative of step i with state and command."""
        u0 = np.ascontiguousarray(u0, float)
        N = len(u0)
        sub = np.ascontiguousarray(np.broadcast_to(sub, N), np.int32)
        r = SimpleNamespace(Q=np.empty((N + 1, NQ)), V=np.empty((N + 1, NV)), U=np.empty((N, NU)), E=None, A=None, B=None)
        if qr is not None:
            qr, vr, r.E = _in(qr, N + 1, NQ), _in(vr, N + 1, NV), np.empty((N + 1, NX))
        if K is not None:
            K = _in(K, N, NU, NX); e0 = np.zeros((N, NX)) if e0 is None else _in(e0, N, NX)
            assert qr is not None
        if lin is not None and np.any(lin):
            lin = np.ascontiguousarray(np.broadcast_to(lin, N), np.int32)
            r.A, r.B = np.empty((N, NX, NX), np.float32), np.empty((N, NX, NU), np.float32)
        else:
            lin = None
        info = np.zeros(3, np.int32)
        q, v = _in(q, NQ), _in(v, NV)
        r.ok = bool(self.l.g1_roll(self.h, _d(self.par), _d(q), _d(v), N, _d(sub), ct.c_double(H), _d(qr), _d(vr), _d(_in(u0, N, NU)), _d(e0), _d(K), _d(lin),
                                   *map(_d, (r.Q, r.V, r.E, r.U, r.A, r.B, info))))
        r.rounds, r.most_contacts, r.limbs = map(int, info)
        return r

    def step(self, q, v, u, n=10, h=0.002):
        """n steps of h seconds with the constant command u (29 joint targets)"""
        r = self.roll(q, v, np.asarray(u, float)[None], [n], n * h)
        return r.Q[1], r.V[1]

    def heavier(self, b, kg):
        """body b gets kg more (the same shape)"""
        f = 1 + kg / self.n.mass[b]
        self.n.mass[b] *= f; self.n.inertia[b] *= f
        self.l.g1_heavier(self.h, int(b), ct.c_double(f))

    def momentum(self, q, v):
        """p = M v and b: dp/dt = b + motors + forces from outside"""
        o = np.empty((2, NV))
        self.l.g1_momentum(self.h, _d(q), _d(v), _d(o), ct.c_void_p(o.ctypes.data + 8 * NV))
        return o

    def share(self, q, v, a, b):
        """what body b alone adds to the equation of motion, for each kg"""
        o = np.empty(NV)
        self.l.g1_share(self.h, _d(q), _d(v), _d(a), int(b), _d(o))
        return o

    def limbs(self, q, near):
        """own limbs nearer than near: n x (body 1, body 2, place 3, direction from 1 to 2, gap)"""
        o = np.empty((96, 9))
        return o[:self.l.g1_limbs(self.h, _d(q), ct.c_double(near), _d(o))]

    def contacts(self, q, v, u, h=0.002):
        """list of (body 1 (0 = floor), body 2, place, force on body 2) in the next step"""
        o = np.empty((96, 8))
        n = self.l.g1_contacts(self.h, _d(self.par), _d(_in(q, NQ)), _d(_in(v, NV)), _d(_in(u, NU)), ct.c_double(h), _d(o))
        return [(int(x[0]), int(x[1]), x[2:5].copy(), x[5:].copy()) for x in o[:n]]
