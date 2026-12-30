/* The body of the Unitree G1 in our own formulas: rigid bodies on a tree, soft motors, a simple contact law. No library but libc.  (g1body.py compiles and calls it)

   Conventions (those of MuJoCo): q = position 3, quaternion w x y z, 29 joints; v = velocity of the pelvis in the WORLD, its turning rate in its OWN frame, 29 joint rates.
   A twist or a column S of a joint is 6 numbers (turning, velocity of the point O that moves with the body); a wrench is (moment about O, force). O = centre of mass, world axes.
   dof 0-2 move the pelvis, 3-5 turn it, dof j >= 6 turns body j - 4. Two dofs act on each other only if one is an ancestor of the other: all loops run over ancestors.

   Parts: 1 vectors   2 the robot   3 kinematics   4 dynamics and derivatives   5 factorisation   6 contacts   7 one step and its derivative   8 calls from outside            */
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { NB = 31, NV = 35, NJ = 29, NX = 70, NU = 29, NC = 104 /* 70 + 29, padded */, MAXCAP = 64, MAXPAIR = 1600, MAXCON = 96 };
typedef double D;
typedef float F;                                   /* the linear models are multiplied in single precision */
#define BOD(j) ((j) < 6 ? 1 : (j) - 4)
#define DOF(b) ((b) == 1 ? 5 : (b) + 4)            /* last dof of a body */
#define FOR(i, n) for (int i = 0; i < (n); i++)
#define ALIGNED __attribute__((aligned(64)))

/* ---- 1 vectors ------------------------------------------------------------------------------------------------------------------------------------- */
static inline D dot(const D *a, const D *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline D dot6(const D *a, const D *b) { return dot(a, b) + dot(a + 3, b + 3); }
static inline void cross(D *o, const D *a, const D *b) { D x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0]; o[0] = x; o[1] = y; o[2] = z; }
static inline void addcross(D *o, const D *a, const D *b) { o[0] += a[1] * b[2] - a[2] * b[1]; o[1] += a[2] * b[0] - a[0] * b[2]; o[2] += a[0] * b[1] - a[1] * b[0]; }
static inline void mv(D *o, const D *R, const D *a) { D x = dot(R, a), y = dot(R + 3, a), z = dot(R + 6, a); o[0] = x; o[1] = y; o[2] = z; }
static inline void mtv(D *o, const D *R, const D *a) { D t[3]; FOR(i, 3) t[i] = R[i] * a[0] + R[3 + i] * a[1] + R[6 + i] * a[2]; memcpy(o, t, 24); }
static inline void crossm(D *o, const D *V, const D *X) { cross(o, V, X); cross(o + 3, V, X + 3); addcross(o + 3, V + 3, X); }        /* change of the twist X carried along by V */
static inline void crossf(D *o, const D *V, const D *W) { cross(o, V, W); addcross(o, V + 3, W + 3); cross(o + 3, V, W + 3); }       /* change of the wrench W carried along by V */
static inline void qmul(D *o, const D *a, const D *b) {
    D w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    D y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
    o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
static inline void qmat(D *R, const D *q) {
    D w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = w * w + x * x - y * y - z * z; R[4] = w * w - x * x + y * y - z * z; R[8] = w * w - x * x - y * y + z * z;
    R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y); R[3] = 2 * (x * y + w * z); R[5] = 2 * (y * z - w * x); R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x);
}
static inline void qexp(D *q, const D *w, D h) {                                                /* turning by w h */
    D n = sqrt(dot(w, w)), s = n > 1e-15 ? sin(0.5 * n * h) / n : 0.5 * h;
    q[0] = cos(0.5 * n * h); FOR(i, 3) q[1 + i] = s * w[i];
}
static inline void qnorm(D *q) { D n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]); if (n < 1e-15) { q[0] = 1; q[1] = q[2] = q[3] = 0; } else FOR(i, 4) q[i] /= n; }

/* ---- 2 the robot ------------------------------------------------------------------------------------------------------------------------------------ */
typedef struct {
    int parent[NB], ncap, cbody[MAXCAP], npair, pair[MAXPAIR][2];
    D pos[NB][3], quat[NB][4], axis[NB][3], mass[NB], com[NB][3], inertia[NB][9], arm[NJ], kp[NJ], kd[NJ], tmax[NJ], lo[NJ], hi[NJ], grav;
    D ca[MAXCAP][3], cb[MAXCAP][3], crad[MAXCAP], clen[MAXCAP], cmid[MAXCAP][3];
    /* found by g1_new */
    int na[NV], anc[NV][NV], nall[NV], all[NV + 1][NV], nrel[NV], rel[NV][NV], nc[NB], chain[NB][NV];   /* ancestors of a dof (without itself); all[j] = 0 ... j-1; ancestors, itself and what is
                                                                                                     behind it; dofs that move a body */
    D wb[NB], wj[NJ];                                                                             /* how easily a body / a joint moves in the straight pose (1/kg, 1/(kg m2)) */
} G1;

typedef struct { D p[NB][3], quat[NB][4], R[NB][9], O[3], S[NV][6]; } Kin;                        /* positions, orientations, centre of mass, columns of the joints */
typedef D Mat[NV][NV];

/* ---- 3 kinematics ----------------------------------------------------------------------------------------------------------------------------------- */
static void kin(const G1 *g, const D *q, Kin *k) {
    memset(k->p[0], 0, 24); memset(k->R[0], 0, 72); k->R[0][0] = k->R[0][4] = k->R[0][8] = 1; k->quat[0][0] = 1; k->quat[0][1] = k->quat[0][2] = k->quat[0][3] = 0;
    memcpy(k->p[1], q, 24); memcpy(k->quat[1], q + 3, 32); qnorm(k->quat[1]); qmat(k->R[1], k->quat[1]);
    for (int b = 2; b < NB; b++) {
        int p = g->parent[b];
        D t[4], s = sin(0.5 * q[b + 5]), r[4] = {cos(0.5 * q[b + 5]), s * g->axis[b][0], s * g->axis[b][1], s * g->axis[b][2]};
        mv(k->p[b], k->R[p], g->pos[b]); FOR(i, 3) k->p[b][i] += k->p[p][i];
        qmul(t, k->quat[p], g->quat[b]); qmul(k->quat[b], t, r); qmat(k->R[b], k->quat[b]);
    }
    D O[3] = {0, 0, 0}, m = 0, c[3];
    for (int b = 1; b < NB; b++) { mv(c, k->R[b], g->com[b]); m += g->mass[b]; FOR(i, 3) O[i] += g->mass[b] * (k->p[b][i] + c[i]); }
    FOR(i, 3) k->O[i] = O[i] / m;
    memset(k->S, 0, sizeof k->S);
    FOR(j, 3) k->S[j][3 + j] = 1;
    for (int j = 3; j < NV; j++) {
        int b = BOD(j); D *s = k->S[j], d[3];
        if (j < 6) FOR(i, 3) s[i] = k->R[1][3 * i + j - 3]; else mv(s, k->R[b], g->axis[b]);
        FOR(i, 3) d[i] = k->O[i] - k->p[b][i];
        cross(s + 3, s, d);
    }
}
static void twists(const G1 *g, const Kin *k, const D *v, D V[NB][6]) {                           /* twist of every body */
    memset(V[0], 0, 48); memset(V[1], 0, 48); memcpy(V[1] + 3, v, 24);
    for (int j = 3; j < 6; j++) FOR(i, 6) V[1][i] += k->S[j][i] * v[j];
    for (int b = 2; b < NB; b++) FOR(i, 6) V[b][i] = V[g->parent[b]][i] + k->S[b + 4][i] * v[b + 4];
}

/* ---- 4 dynamics: tau = M a + (gravity and inertia forces). Derivatives with q (pose turned in the frame of the pelvis) and v: Dq, Dv; [i][j] = change of tau i with j ------
   A body's inertia about O: J (xx yy zz xy xz yz), m c, m. If joint j moves, everything behind it moves along like one rigid piece; what remains is the change of its twist, P, and of its
   acceleration, Q. The forces of all bodies behind j are linear in P and Q: with the sum of the inertias (I) and the sum of the velocity terms (Bw, pm). One pass out, one pass in. */
static inline void inert(D *o, const D *I, const D *X) {                                          /* I X */
    const D *c = I + 6, *w = X, *u = X + 3;
    o[0] = I[0] * w[0] + I[3] * w[1] + I[4] * w[2]; o[1] = I[3] * w[0] + I[1] * w[1] + I[5] * w[2]; o[2] = I[4] * w[0] + I[5] * w[1] + I[2] * w[2];
    addcross(o, c, u); cross(o + 3, w, c); FOR(i, 3) o[3 + i] += I[9] * u[i];
}
static void inertias(const G1 *g, const Kin *k, D I[NB][10]) {
    memset(I[0], 0, 80);
    for (int b = 1; b < NB; b++) {
        const D *R = k->R[b], *J = g->inertia[b]; D T[9], c[3], m = g->mass[b], *o = I[b];
        FOR(r, 3) FOR(s, 3) T[3 * r + s] = R[3 * r] * J[s] + R[3 * r + 1] * J[3 + s] + R[3 * r + 2] * J[6 + s];
        mv(c, R, g->com[b]); FOR(i, 3) c[i] += k->p[b][i] - k->O[i];
        D cc = dot(c, c);
        o[0] = dot(T, R) + m * (cc - c[0] * c[0]); o[1] = dot(T + 3, R + 3) + m * (cc - c[1] * c[1]); o[2] = dot(T + 6, R + 6) + m * (cc - c[2] * c[2]);
        o[3] = dot(T, R + 3) - m * c[0] * c[1]; o[4] = dot(T, R + 6) - m * c[0] * c[2]; o[5] = dot(T + 3, R + 6) - m * c[1] * c[2];
        FOR(i, 3) o[6 + i] = m * c[i]; o[9] = m;
    }
}
/* a = NULL: no acceleration. Dq = NULL: no derivatives. M: lower triangle and its mirror. */
static void dyn(const G1 *g, const Kin *k, const D *v, const D *a, Mat M, D *tau, Mat Dq, Mat Dv) {
    D V[NB][6], A[NB][6], W[NB][6], I[NB][10], Bw[NB][9], pm[NB][3], P[NV][6], Q[NV][6], Sd[NV][6], T[6], U[6], X[6], Lr[3][6], LBr[3][3];
    const D (*S)[6] = k->S;
    int der = Dq != NULL;
    inertias(g, k, I); memset(P, 0, sizeof P); memset(Q, 0, sizeof Q); memset(Sd, 0, sizeof Sd);
    D V0[6] = {0, 0, 0, v[0], v[1], v[2]}, A0[6] = {0, 0, 0, a ? a[0] : 0, a ? a[1] : 0, (a ? a[2] : 0) + g->grav};
    memcpy(V[1], V0, 48); memcpy(A[1], A0, 48); memset(T, 0, 48);
    for (int j = 3; j < 6; j++) FOR(i, 6) { T[i] += S[j][i] * v[j]; if (a) A[1][i] += S[j][i] * a[j]; }
    FOR(i, 6) V[1][i] += T[i];
    crossm(X, V[1], T); FOR(i, 6) A[1][i] += X[i];
    for (int j = 3; j < 6; j++) { crossm(P[j], V0, S[j]); crossm(Sd[j], V[1], S[j]); crossm(Q[j], A0, S[j]); crossm(X, V0, P[j]); FOR(i, 6) Q[j][i] += X[i]; }
    for (int b = 2; b < NB; b++) {
        int j = b + 4, p = g->parent[b];
        crossm(P[j], V[p], S[j]); memcpy(Sd[j], P[j], 48);
        if (der) { crossm(Q[j], A[p], S[j]); crossm(X, V[p], P[j]); FOR(i, 6) Q[j][i] += X[i]; }
        FOR(i, 6) { V[b][i] = V[p][i] + S[j][i] * v[j]; A[b][i] = A[p][i] + P[j][i] * v[j] + (a ? S[j][i] * a[j] : 0); }
    }
    for (int b = 1; b < NB; b++) {
        inert(T, I[b], V[b]); inert(W[b], I[b], A[b]); crossf(X, V[b], T); FOR(i, 6) W[b][i] += X[i];
        if (!der) continue;
        const D *J = I[b], *w = V[b], *u = V[b] + 3, *mc = J + 6; D tr = J[0] + J[1] + J[2], K[9] = {2 * J[0] - tr, 2 * J[3], 2 * J[4], 2 * J[3], 2 * J[1] - tr, 2 * J[5], 2 * J[4], 2 * J[5], 2 * J[2] - tr};
        D *B = Bw[b], s = 2 * dot(mc, u);
        FOR(c, 3) { B[c] = w[1] * K[6 + c] - w[2] * K[3 + c]; B[3 + c] = w[2] * K[c] - w[0] * K[6 + c]; B[6 + c] = w[0] * K[3 + c] - w[1] * K[c]; }
        FOR(r, 3) FOR(c, 3) B[3 * r + c] -= 2 * u[r] * mc[c];
        B[0] += s; B[4] += s; B[8] += s; memcpy(pm[b], T + 3, 24);
    }
    memset(M, 0, sizeof(Mat)); if (der) { memset(Dq, 0, sizeof(Mat)); memset(Dv, 0, sizeof(Mat)); }
    for (int j = NV - 1; j >= 0; j--) {
        int b = BOD(j), n = g->na[j]; const int *an = g->anc[j]; const D *s = S[j]; D L[6];
        inert(L, I[b], s);
        FOR(c, n) { int i = an[c]; M[j][i] = M[i][j] = dot6(S[i], L); }
        M[j][j] = dot6(s, L) + (j > 5 ? g->arm[j - 6] : 0);
        tau[j] = dot6(s, W[b]) + (j > 5 && a ? g->arm[j - 6] * a[j] : 0);
        if (der) {
            const D *B = Bw[b], *p = pm[b]; D LB[3], y[3], PS[6];
            FOR(i, 6) PS[i] = P[j][i] + Sd[j][i];
            crossf(U, s, W[b]); inert(X, I[b], Q[j]); FOR(i, 6) U[i] += X[i];
            mv(y, B, P[j]); FOR(i, 3) U[i] += y[i]; cross(y, P[j], p); FOR(i, 3) U[3 + i] += 2 * y[i];
            inert(T, I[b], PS); mv(y, B, s); FOR(i, 3) T[i] += y[i]; cross(y, s, p); FOR(i, 3) T[3 + i] += 2 * y[i];
            mtv(LB, B, s); cross(y, p, s + 3); FOR(i, 3) LB[i] += 2 * y[i];
            FOR(c, n + 1) {
                int i = c < n ? an[c] : j;
                Dq[j][i] = dot6(L, Q[i]) + dot(LB, P[i]);
                Dv[j][i] = dot6(L, P[i]) + dot6(L, Sd[i]) + dot(LB, S[i]);
                if (c < n) { Dq[i][j] = dot6(S[i], U); Dv[i][j] = dot6(S[i], T); }
            }
            if (j > 2 && j < 6) { memcpy(Lr[j - 3], L, 48); memcpy(LBr[j - 3], LB, 24); }
        }
        if (j > 5) {                                                                                /* hand everything to the parent */
            int p = g->parent[b];
            FOR(i, 10) I[p][i] += I[b][i];
            FOR(i, 6) W[p][i] += W[b][i];
            if (der) { FOR(i, 9) Bw[p][i] += Bw[b][i]; FOR(i, 3) pm[p][i] += pm[b][i]; }
        }
    }
    if (der) FOR(r, 3) FOR(c, 3) Dq[3 + r][3 + c] = dot6(Lr[r], Q[3 + c]) + dot(LBr[r], P[3 + c]);      /* the three turns of the pelvis turn each other's axes */
}

/* ---- 5 factorisation H = L' D L from the hands and feet inwards: no fill-in, because no dof is touched that is not an ancestor. In place, lower triangle. ----------------- */
typedef struct { const int *n; const int (*a)[NV]; } Tree;                                        /* the ancestors; or, when two limbs touch each other, simply all dofs before */
static void factor(Mat H, Tree t) {
    for (int i = NV - 1; i >= 0; i--) {
        D d = 1 / H[i][i]; const int *an = t.a[i];
        for (int c = t.n[i] - 1; c >= 0; c--) {
            int k = an[c]; D x = H[i][k] * d;
            if (x == 0) continue;
            FOR(e, c + 1) H[k][an[e]] -= x * H[i][an[e]];
            H[i][k] = x;
        }
    }
}
static void solve(Mat H, Tree t, D *x) {
    for (int i = NV - 1; i >= 0; i--) { FOR(c, t.n[i]) x[t.a[i][c]] -= H[i][t.a[i][c]] * x[i]; x[i] /= H[i][i]; }
    FOR(i, NV) FOR(c, t.n[i]) x[i] -= H[i][t.a[i][c]] * x[t.a[i][c]];
}
static void solve_many(Mat H, Tree t, F X[NV][NC]) {
    for (int i = NV - 1; i >= 0; i--) {
        F *y = X[i], d = 1 / H[i][i];
        FOR(c, t.n[i]) { F *z = X[t.a[i][c]], h = H[i][t.a[i][c]]; if (h != 0) FOR(e, NC) z[e] -= h * y[e]; }
        FOR(e, NC) y[e] *= d;
    }
    FOR(i, NV) FOR(c, t.n[i]) { F *z = X[t.a[i][c]], *y = X[i], h = H[i][t.a[i][c]]; if (h != 0) FOR(e, NC) y[e] -= h * z[e]; }
}

/* ---- 6 contacts --------------------------------------------------------------------------------------------------------------------------------------
   Touching points: the ends of the capsules under the floor, and the nearest points of two capsules of the body that overlap. A contact wants the speed us (6b) and is a little soft:
   y = (us - u) / eps; the force is the point of the friction cone nearest to y: stick, slide or open. The force is the slope of a convex function: one solution, and Newton finds it.
   6a  law 0, "come to rest": the overlap z dies out like a critically damped spring of rate w (1/s), whatever the mass: us = (u_before - h w^2 z) / (1 + h w)^2;  eps = h soft / (effective mass)
       law 1, spring and damper with fixed numbers per point:   force = - k (z + h u) - d u   ->   us = - k z / (d + h k);  eps = 1 / (d + h k)                                                  */
enum { P_LAW, P_W, P_SOFT, P_TAN, P_K, P_DAMP, P_MU, P_MUSELF, P_LIMBS, P_WLIM, P_SOFTLIM, P_THETA, P_TOL, P_MAXIT, P_N };
typedef struct { int b1, b2, c1, c2; D n[3], r[3], re[3], z, eps, mu, al, ka, us[3], u[3], f[3], C[9]; } Con;  /* force f on body b2, -f on b1 (0 = floor), at O + r; re: the end of the capsule */

static inline void pvel(D *u, const D *V, const D *r) { cross(u, V, r); FOR(i, 3) u[i] += V[3 + i]; }  /* velocity of the point O + r of a body with twist V */

/* f and C = - (change of f with u). tan: the contact is 1 / tan^2 times softer across than along its normal */
static void law(Con *c, const D *V1, const D *V2, D tan) {
    D a[3], y[3], e = 1 / c->eps, mu = c->mu / tan;
    pvel(c->u, V2, c->r); if (c->b1) { pvel(a, V1, c->r); FOR(i, 3) c->u[i] -= a[i]; }
    FOR(i, 3) y[i] = (c->us[i] - c->u[i]) * e;
    D yn = dot(y, c->n), t[3]; FOR(i, 3) t[i] = tan * (y[i] - yn * c->n[i]);
    D tt = sqrt(dot(t, t)); const D *n = c->n;
    if (tt <= mu * yn) { FOR(i, 3) { c->f[i] = yn * n[i] + tan * t[i]; FOR(j, 3) c->C[3 * i + j] = e * ((1 - tan * tan) * n[i] * n[j] + (i == j ? tan * tan : 0)); } }
    else if (mu * tt <= -yn) { memset(c->f, 0, 24); memset(c->C, 0, 72); }
    else {
        D s = (yn + mu * tt) / (1 + mu * mu), w[3], G[3], k1 = e / (1 + mu * mu), k2 = e * tan * tan * mu * s / tt;
        FOR(i, 3) { w[i] = t[i] / tt; G[i] = n[i] + c->mu * w[i]; }
        FOR(i, 3) { c->f[i] = s * (n[i] + c->mu * w[i]); FOR(j, 3) c->C[3 * i + j] = k1 * G[i] * G[j] + k2 * ((i == j) - n[i] * n[j] - w[i] * w[j]); }
    }
}
static D segments(const D *a0, const D *a1, const D *b0, const D *b1, D *pa, D *pb) {             /* nearest points of two straight lines a0-a1, b0-b1; distance */
    D u[3], v[3], w[3]; FOR(i, 3) { u[i] = a1[i] - a0[i]; v[i] = b1[i] - b0[i]; w[i] = a0[i] - b0[i]; }
    D a = dot(u, u), b = dot(u, v), c = dot(v, v), d = dot(u, w), e = dot(v, w), D0 = a * c - b * b, s, t;
#define CLIP(x) ((x) < 0 ? 0 : (x) > 1 ? 1 : (x))
    s = D0 > 1e-10 * a * c && a > 0 ? CLIP((b * e - c * d) / D0) : 0.5;
    t = c > 1e-12 ? CLIP((b * s + e) / c) : 0;
    s = a > 1e-12 ? CLIP((b * t - d) / a) : 0;
    D n = 0; FOR(i, 3) { pa[i] = a0[i] + s * u[i]; pb[i] = b0[i] + t * v[i]; n += (pa[i] - pb[i]) * (pa[i] - pb[i]); }
    return sqrt(n);
}
static void aim(Con *c, const G1 *g, const D *P, const D *V1, const D *V2, D h) {                 /* 6b: the speed that the contact wants; V1, V2: twists before the step */
    D a[3];
    if (P[P_LAW] == 0) { D q = 1 + h * P[P_W]; c->al = 1 / (q * q); c->ka = h * P[P_W] * P[P_W] * c->al; c->eps = h * P[P_SOFT] * (g->wb[c->b2] + g->wb[c->b1]); }
    else { D q = P[P_DAMP] + h * P[P_K]; c->al = 0; c->ka = P[P_K] / q; c->eps = 1 / q; }
    pvel(c->us, V2, c->r); if (c->b1) { pvel(a, V1, c->r); FOR(i, 3) c->us[i] -= a[i]; }
    FOR(i, 3) c->us[i] = c->al * c->us[i] - c->ka * c->z * c->n[i];
}
static int limbs(Con *c, const G1 *g, const D *O, const D *a0, const D *a1, const D *b0, const D *b1) { /* capsule c2 (ends a0, a1) against capsule c1 (b0, b1): place, normal, depth */
    D pa[3], pb[3], R1 = g->crad[c->c1], l = segments(a0, a1, b0, b1, pa, pb);
    c->z = l - R1 - g->crad[c->c2]; if (l < 1e-9) return 0;
    FOR(s, 3) { c->n[s] = (pa[s] - pb[s]) / l; c->r[s] = pb[s] + c->n[s] * (R1 + 0.5 * c->z) - O[s]; }
    return c->z < 0;
}
static int contacts(const G1 *g, const Kin *k, const D *P, const D V[NB][6], D h, Con *C, int *self) {
    int n = 0; D A[MAXCAP][3], B[MAXCAP][3], M[MAXCAP][3];
    FOR(i, g->ncap) {
        int b = g->cbody[i];
        FOR(e, g->clen[i] > 0 ? 2 : 1) {
            D *x = e ? B[i] : A[i]; mv(x, k->R[b], e ? g->cb[i] : g->ca[i]); FOR(s, 3) x[s] += k->p[b][s];
            D z = x[2] - g->crad[i];
            if (z >= 0 || n == MAXCON) continue;
            Con *c = C + n++; c->b1 = 0; c->b2 = b; c->z = z; c->mu = P[P_MU]; c->n[0] = c->n[1] = 0; c->n[2] = 1;
            FOR(s, 3) c->r[s] = c->re[s] = x[s] - k->O[s]; c->r[2] -= g->crad[i];
            aim(c, g, P, V[0], V[b], h);
        }
        if (!(g->clen[i] > 0)) memcpy(B[i], A[i], 24);
        FOR(s, 3) M[i][s] = 0.5 * (A[i][s] + B[i][s]);
    }
    *self = 0;
    if (P[P_LIMBS] > 0) FOR(e, g->npair) {
        int i = g->pair[e][0], j = g->pair[e][1]; D d[3], far = g->crad[i] + g->crad[j] + 0.5 * (g->clen[i] + g->clen[j]);
        FOR(s, 3) d[s] = M[i][s] - M[j][s];
        if (dot(d, d) > far * far || n == MAXCON) continue;
        Con *c = C + n; c->c2 = i; c->c1 = j; c->b2 = g->cbody[i]; c->b1 = g->cbody[j]; c->mu = P[P_MUSELF];
        if (!limbs(c, g, k->O, A[i], B[i], A[j], B[j])) continue;
        n++; *self = 1; aim(c, g, P, V[c->b1], V[c->b2], h);
    }
    return n;
}

/* ---- 7 one step ----------------------------------------------------------------------------------------------------------------------------------------
   M (x - v) + h (gravity and inertia forces) = h (motors(x) + joint limits(x) + J' f(x)),   then   q <- q + h x.      x: velocity at the end of the step. All forces on the right are taken at x.
   This is the minimum of a convex function of x; Newton's method with a line search finds it in 2 to 4 rounds. The matrix H of the last round is the one that the derivative needs.           */
typedef struct {
    Kin k; Mat M, H; D V[NB][6], b[NV], v[NV], x[NV], r[NV]; Con C[MAXCON]; int nc, self, rounds; D h;
    D t0[NJ], ts[NJ];                                                                             /* motor torque t0 - ts x, cut */
    D ls[NJ], lu[NJ], la, lk; int lim[NJ];                                                        /* joint limits: +1 at the lower, -1 at the upper end */
    int cut[NJ], act[NJ]; Tree t;
} Step;

static int between(const G1 *g, const Kin *k, const Con *c, int *li, D *sg, D u[NV][3]) {            /* dofs that move one of the two limbs and not the other; sign; speed of the point */
    int n = 0, m1 = g->nc[c->b1], m2 = g->nc[c->b2], a = 0, b = 0; const int *l1 = g->chain[c->b1], *l2 = g->chain[c->b2];
    while (a < m1 || b < m2) {
        int j1 = a < m1 ? l1[a] : NV, j2 = b < m2 ? l2[b] : NV;
        if (j1 == j2) { a++; b++; continue; }
        if (j1 < j2) { li[n] = j1; sg[n] = -1; a++; } else { li[n] = j2; sg[n] = 1; b++; }
        pvel(u[n], k->S[li[n]], c->r); FOR(i, 3) u[n][i] *= sg[n];
        n++;
    }
    return n;
}
static void residual(const G1 *g, const D *P, Step *s) {                                          /* at s->x: r = left side - right side, and its derivative H */
    D V[NB][6], W[NB][6], d[NV], h = s->h; const Kin *k = &s->k; static __thread D K[NB][36]; int has[NB];
    twists(g, k, s->x, V); memset(W, 0, sizeof W); memset(has, 0, sizeof has);
    FOR(i, NV) { d[i] = s->x[i] - s->v[i]; s->r[i] = h * s->b[i]; }
    FOR(i, NV) { D y = s->M[i][i] * d[i]; FOR(c, g->na[i]) { int j = g->anc[i][c]; y += s->M[i][j] * d[j]; s->r[j] += s->M[i][j] * d[i]; } s->r[i] += y; }
    FOR(i, NV) { FOR(c, s->t.n[i]) s->H[i][s->t.a[i][c]] = 0; FOR(c, g->na[i]) s->H[i][g->anc[i][c]] = s->M[i][g->anc[i][c]]; s->H[i][i] = s->M[i][i]; }
    FOR(e, s->nc) {
        Con *c = s->C + e; D m[3], cw[6][3]; law(c, V[c->b1], V[c->b2], P[P_TAN]); cross(m, c->r, c->f);
        FOR(i, 3) { W[c->b2][i] += m[i]; W[c->b2][3 + i] += c->f[i]; W[c->b1][i] -= m[i]; W[c->b1][3 + i] -= c->f[i]; }
        if (c->C[0] + c->C[4] + c->C[8] == 0) continue;
        if (!c->b1) {                                                                             /* floor: a 6 x 6 stiffness of the body */
            if (!has[c->b2]) { memset(K[c->b2], 0, 288); has[c->b2] = 1; }
            const D *r = c->r, *C = c->C; D *Kb = K[c->b2];
            FOR(j, 3) { cw[3 + j][0] = C[j]; cw[3 + j][1] = C[3 + j]; cw[3 + j][2] = C[6 + j]; }
            FOR(i, 3) { const D *l = C + 3 * i; cw[0][i] = l[2] * r[1] - l[1] * r[2]; cw[1][i] = l[0] * r[2] - l[2] * r[0]; cw[2][i] = l[1] * r[0] - l[0] * r[1]; }   /* C (e_j x r) */
            FOR(j, 6) { D n[3]; cross(n, r, cw[j]); FOR(i, 3) { Kb[6 * i + j] += n[i]; Kb[18 + 6 * i + j] += cw[j][i]; } }
        } else {                                                                                  /* two limbs: every dof of the one with every dof of the other */
            int li[NV]; D sg[NV], u[NV][3], w[NV][3]; int n = between(g, k, c, li, sg, u);
            FOR(j, n) mv(w[j], c->C, u[j]);
            FOR(i, n) FOR(j, i + 1) s->H[li[i]][li[j]] += h * dot(u[i], w[j]);
        }
    }
    for (int j = NV - 1; j >= 0; j--) {
        int b = BOD(j);
        s->r[j] -= h * dot6(k->S[j], W[b]);
        if (has[b]) {
            D y[6]; FOR(i, 6) { y[i] = 0; FOR(c, 6) y[i] += K[b][6 * i + c] * k->S[j][c]; }
            FOR(c, g->na[j]) { int i = g->anc[j][c]; s->H[j][i] += h * dot6(k->S[i], y); }
            s->H[j][j] += h * dot6(k->S[j], y);
        }
        if (j > 5) {
            int p = g->parent[b]; FOR(i, 6) W[p][i] += W[b][i];
            if (has[b]) { if (has[p]) FOR(i, 36) K[p][i] += K[b][i]; else { memcpy(K[p], K[b], 288); has[p] = 1; } }
        }
    }
    FOR(j, NJ) {
        D x = s->x[6 + j], t = s->t0[j] - s->ts[j] * x, m = g->tmax[j], slope = s->ts[j];
        s->cut[j] = 0; if (t > m) { t = m; slope = 0; s->cut[j] = 1; } else if (t < -m) { t = -m; slope = 0; s->cut[j] = 1; }
        s->act[j] = 0;
        if (s->lim[j]) { D l = (s->lu[j] - s->lim[j] * x) * s->ls[j]; if (l > 0) { t += s->lim[j] * l; slope += s->ls[j]; s->act[j] = 1; } }
        s->r[6 + j] -= h * t; s->H[6 + j][6 + j] += h * slope;
    }
}
/* q, v: in and out. acc: acceleration of the last step in, as a first guess, and of this step out. keep: s->H shall stay factored for carry() */
static void one_step(const G1 *g, const D *P, Step *s, D *q, D *v, const D *u, D h, D *acc, int keep) {
    D dx[NV], x0[NV]; int done = 0;
    kin(g, q, &s->k); dyn(g, &s->k, v, NULL, s->M, s->b, NULL, NULL); twists(g, &s->k, v, s->V);
    memcpy(s->v, v, sizeof s->v); s->h = h;
    s->nc = contacts(g, &s->k, P, s->V, h, s->C, &s->self);
    s->t = s->self ? (Tree){g->nall, g->all} : (Tree){g->na, g->anc};
    D w = P[P_WLIM]; s->la = 1 / ((1 + h * w) * (1 + h * w)); s->lk = h * w * w * s->la;
    FOR(j, NJ) {
        D z1 = q[7 + j] - g->lo[j], z2 = g->hi[j] - q[7 + j], z = z1 < z2 ? z1 : z2;
        s->t0[j] = g->kp[j] * (u[j] - q[7 + j]); s->ts[j] = g->kd[j] + P[P_THETA] * h * g->kp[j];
        s->lim[j] = z >= 0 ? 0 : z1 < z2 ? 1 : -1;
        if (s->lim[j]) { s->lu[j] = s->la * s->lim[j] * v[6 + j] - s->lk * z; s->ls[j] = 1 / (h * P[P_SOFTLIM] * g->wj[j]); }
    }
    FOR(i, NV) s->x[i] = v[i] + h * acc[i];
    residual(g, P, s);
    int it = 0;
    for (; it < (int)P[P_MAXIT]; it++) {
        FOR(i, NV) dx[i] = -s->r[i];
        factor(s->H, s->t); solve(s->H, s->t, dx);
        D g0 = 0; FOR(i, NV) g0 += dx[i] * s->r[i];                                                /* slope at the start of the line: negative */
        if (!(g0 < -P[P_TOL])) { FOR(i, NV) s->x[i] += dx[i]; done = 1; it++; break; }
        memcpy(x0, s->x, sizeof x0);
        D lo = 0, hi = 0, ga = g0, gb = 0, al = 1;
        FOR(l, 12) {                                                                              /* along the line the slope only grows: find a place where it is small */
            FOR(i, NV) s->x[i] = x0[i] + al * dx[i];
            residual(g, P, s);
            D gs = 0; FOR(i, NV) gs += dx[i] * s->r[i];
            if (fabs(gs) <= 0.3 * -g0 || !isfinite(gs)) break;
            if (gs < 0) { if (hi == 0) break; lo = al; ga = gs; } else { hi = al; gb = gs; }
            al = lo + (hi - lo) * -ga / (gb - ga); if (al - lo < 0.05 * (hi - lo)) al = lo + 0.05 * (hi - lo);
        }
    }
    s->rounds += it;
    FOR(i, NV) acc[i] = (s->x[i] - v[i]) / h;
    if (keep && !done) { residual(g, P, s); factor(s->H, s->t); }
    D e[4]; memcpy(v, s->x, NV * 8); FOR(i, 3) q[i] += h * v[i];
    qexp(e, v + 3, h); qnorm(q + 3); qmul(q + 3, q + 3, e); qnorm(q + 3); FOR(j, NJ) q[7 + j] += h * v[6 + j];
}
/* derivative of the step: T, B are the lines "pose" and "velocity" of d(state now) / d(state and command at the start of the control step); they are carried over this step.
   Written out for the floor, motors and limits; the turning of a contact between two limbs is found by moving it a little (carry_limbs). */
static void carry_limbs(const G1 *g, const D *P, Step *s, const Con *c, const D X[NB][6], Mat Rq, Mat Rv) {
    int li[NV], b1 = c->b1, b2 = c->b2; D sg[NV], u[NV][3], w[6], E[4][3]; const Kin *k = &s->k; int n = between(g, k, c, li, sg, u);
    cross(w, c->r, c->f); memcpy(w + 3, c->f, 24);
    FOR(e, 4) { int i = e < 2 ? c->c2 : c->c1, b = g->cbody[i]; mv(E[e], k->R[b], e % 2 ? g->cb[i] : g->ca[i]); FOR(i1, 3) E[e][i1] += k->p[b][i1]; }
    FOR(m, n) {
        int j = li[m], b = sg[m] > 0 ? b2 : b1, p = g->parent[BOD(j)]; const D eps = 1e-6, *S = k->S[j];
        D d[6], y[6], VV[4][6], G[4][3], dw[6], t[6], cu[3];
        memcpy(VV[0], X[b1], 48); memcpy(VV[1], X[b2], 48); memcpy(VV[2], s->V[b1], 48); memcpy(VV[3], s->V[b2], 48); memcpy(G, E, sizeof G);
        FOR(i, 6) d[i] = X[b][i] - X[p][i]; crossm(y, S, d); FOR(i, 6) VV[b == b2][i] += eps * y[i];
        FOR(i, 6) d[i] = s->V[b][i] - s->V[p][i]; crossm(y, S, d); FOR(i, 6) VV[2 + (b == b2)][i] += eps * y[i];
        for (int e = b == b2 ? 0 : 2, f = e + 2; e < f; e++) { D r[3], x[3]; FOR(i, 3) r[i] = E[e][i] - k->O[i]; pvel(x, S, r); FOR(i, 3) G[e][i] += eps * x[i]; }
        Con a = *c; limbs(&a, g, k->O, G[0], G[1], G[2], G[3]); aim(&a, g, P, VV[2], VV[3], s->h); law(&a, VV[0], VV[1], P[P_TAN]);
        cross(dw, a.r, a.f); memcpy(dw + 3, a.f, 24); FOR(i, 6) dw[i] = (dw[i] - w[i]) / eps;
        crossf(t, S, w); mv(cu, c->C, u[m]);
        FOR(o, n) { int i = li[o]; Rq[i][j] -= sg[o] * (dot6(k->S[i], dw) - (sg[o] == sg[m] && o >= m ? dot6(k->S[i], t) : 0)); Rv[i][j] -= c->al * dot(u[o], cu); }
    }
}
static void carry(const G1 *g, const D *P, Step *s, const D *acc, F T[NV][NC], F B[NV][NC]) {
    static __thread Mat M, Rq, Rv; static __thread F N[NV][NC] ALIGNED; D tau[NV], X[NB][6], h = s->h; const Kin *k = &s->k; const D (*S)[6] = k->S;
    dyn(g, k, s->v, acc, M, tau, Rq, Rv);
    twists(g, k, s->x, X);
    int done[NB]; memset(done, 0, sizeof done);
    FOR(e0, s->nc) {
        int b = s->C[e0].b2;
        if (s->C[e0].b1) { carry_limbs(g, P, s, s->C + e0, X, Rq, Rv); continue; }
        if (done[b]) continue;
        done[b] = 1;
        int n = g->nc[b]; const int *ch = g->chain[b]; D w[6] = {0}, dW[NV][6], dU[NV][6];
        D Yp[NV][6], Ym[NV][6]; memset(dW, 0, sizeof dW); memset(dU, 0, sizeof dU);
        FOR(c, n) {                                                                               /* dof j moves the pose: what the twist of the body gains after joint j moves along with S */
            int j = ch[c]; D d[6], X0[6] = {0, 0, 0, s->x[0], s->x[1], s->x[2]}, V0[6] = {0, 0, 0, s->v[0], s->v[1], s->v[2]};
            const D *xp = j < 6 ? X0 : X[g->parent[BOD(j)]], *vp = j < 6 ? V0 : s->V[g->parent[BOD(j)]];
            FOR(i, 6) d[i] = X[b][i] - xp[i]; crossm(Yp[c], S[j], d);
            FOR(i, 6) d[i] = s->V[b][i] - vp[i]; crossm(Ym[c], S[j], d);
        }
        for (int e = e0; e < s->nc; e++) {
            Con *p = s->C + e; if (p->b1 || p->b2 != b) continue;
            D m[3]; cross(m, p->r, p->f); FOR(i, 3) { w[i] += m[i]; w[3 + i] += p->f[i]; }
            if (p->C[0] + p->C[4] + p->C[8] == 0) continue;
            FOR(c, n) {
                D dr[3], a[3], o[3], df[3]; const D *sj = S[ch[c]];
                pvel(dr, sj, p->re);
                pvel(a, Yp[c], p->r); addcross(a, X[b], dr);                                       /* speed after, */
                pvel(o, Ym[c], p->r); addcross(o, s->V[b], dr);                                    /* speed before */
                FOR(i, 3) a[i] += -p->al * o[i] + p->ka * dr[2] * p->n[i];
                mv(df, p->C, a);                                                                  /* the force changes by - df */
                D *y = dW[c]; addcross(y, dr, p->f); FOR(i, 3) df[i] = -df[i]; addcross(y, p->r, df); FOR(i, 3) y[3 + i] += df[i];
                pvel(o, sj, p->r); mv(df, p->C, o); FOR(i, 3) df[i] *= p->al;
                y = dU[c]; addcross(y, p->r, df); FOR(i, 3) y[3 + i] += df[i];
            }
        }
        FOR(c, n) {
            D t[6]; crossf(t, S[ch[c]], w);
            FOR(d, n) { int i = ch[d], j = ch[c]; Rq[i][j] -= dot6(S[i], dW[c]) - (d >= c || (i > 2 && i < 6 && j > 2 && j < 6) ? dot6(S[i], t) : 0); Rv[i][j] -= dot6(S[i], dU[c]); }
        }
    }
    FOR(j, NJ) {
        int i = 6 + j; if (!s->cut[j]) Rq[i][i] += g->kp[j];
        if (s->act[j]) { D w = s->ls[j]; Rq[i][i] += w * s->lk; Rv[i][i] -= w * s->la; }
    }
    /* right side = - h Rq T - (h Rv - M) B - h du; then H^-1 */
    FOR(i, NV) {
        F *o = N[i]; const int *l = s->self ? g->all[NV] : g->rel[i]; memset(o, 0, sizeof N[i]);
        FOR(c, s->self ? NV : g->nrel[i]) {
            int j = l[c]; F a = -h * Rq[i][j], b = M[i][j] - h * Rv[i][j]; const F *x = T[j], *y = B[j];
            FOR(e, NC) o[e] += a * x[e] + b * y[e];
        }
        if (i > 5 && !s->cut[i - 6]) o[NX + i - 6] += h * g->kp[i - 6];
    }
    solve_many(s->H, s->t, N);
    memcpy(B, N, sizeof N);
    /* pose: q + h x; the turn: E' T + h Jr N with E = exp(h w), Jr its right Jacobian */
    D w[3], n2, a, c1, c2, E[9], Jr[9], q[4]; FOR(i, 3) w[i] = h * s->x[3 + i];
    n2 = dot(w, w); a = sqrt(n2); c1 = a > 1e-4 ? (1 - cos(a)) / n2 : 0.5 - n2 / 24; c2 = a > 1e-4 ? (a - sin(a)) / (n2 * a) : 1.0 / 6 - n2 / 120;
    D sk[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    FOR(i, 3) FOR(j, 3) Jr[3 * i + j] = (i == j) - c1 * sk[3 * i + j] + c2 * (w[i] * w[j] - (i == j) * n2);
    qexp(q, s->x + 3, h); qmat(E, q);
    F tr[3][NC]; memcpy(tr, T[3], sizeof tr);
    FOR(i, NV) if (i < 3 || i > 5) FOR(e, NC) T[i][e] += (F)h * N[i][e];
    FOR(i, 3) FOR(e, NC) { D y = 0; FOR(j, 3) y += E[3 * j + i] * tr[j][e] + h * Jr[3 * i + j] * N[3 + j][e]; T[3 + i][e] = y; }
}

/* ---- 8 calls from outside --------------------------------------------------------------------------------------------------------------------------------- */
/* everything about one state, one after the other in out: positions 31 x 3, quaternions 31 x 4, matrices 31 x 9, columns S 35 x 6, O 3; with v: M 35 x 35, tau 35; with deriv: Dq, Dv 35 x 35 */
void g1_state(const G1 *g, const D *q, const D *v, const D *a, int deriv, D *out) {
    Kin k; kin(g, q, &k);
    memcpy(out, k.p, sizeof k.p); out += 3 * NB; memcpy(out, k.quat, sizeof k.quat); out += 4 * NB; memcpy(out, k.R, sizeof k.R); out += 9 * NB;
    memcpy(out, k.S, sizeof k.S); out += 6 * NV; memcpy(out, k.O, 24); out += 3;
    if (v) dyn(g, &k, v, a, (void *)out, out + NV * NV, deriv ? (void *)(out + NV * NV + NV) : NULL, deriv ? (void *)(out + 2 * NV * NV + NV) : NULL);
}
void g1_jac(const G1 *g, const D *S, const D *O, int n, const int *body, const D *p, D *J) {        /* n x 3 x 35: velocity of the points p of the bodies per dof */
    memset(J, 0, sizeof(D) * n * 3 * NV);
    FOR(e, n) {
        int b = body[e]; D r[3], u[3]; FOR(i, 3) r[i] = p[3 * e + i] - O[i];
        FOR(c, g->nc[b]) { int j = g->chain[b][c]; pvel(u, S + 6 * j, r); FOR(i, 3) J[(3 * e + i) * NV + j] = u[i]; }
    }
}
void g1_geometric(const G1 *g, const D *S, const D *O, int n, const int *body, const D *p, const D *f, D *G) {   /* change of J' f with the pose, forces fixed in the world */
    memset(G, 0, sizeof(Mat));
    FOR(e, n) {
        int b = body[e]; D r[3], u[3], m[3], w[6]; FOR(i, 3) r[i] = p[3 * e + i] - O[i]; cross(w, r, f + 3 * e); memcpy(w + 3, f + 3 * e, 24);
        FOR(c, g->nc[b]) {
            int j = g->chain[b][c]; D t[6]; pvel(u, S + 6 * j, r); cross(m, u, f + 3 * e); crossf(t, S + 6 * j, w);
            FOR(d, g->nc[b]) { int i = g->chain[b][d]; G[i * NV + j] += dot(S + 6 * i, m) - (d >= c || (i > 2 && i < 6 && j > 2 && j < 6) ? dot6(S + 6 * i, t) : 0); }
        }
    }
}
void g1_integrate(const D *q, const D *v, D h, D *o) {                                              /* pose q moved by v for the time h */
    D e[4], t[4]; FOR(i, 3) o[i] = q[i] + h * v[i];
    memcpy(t, q + 3, 32); qexp(e, v + 3, h); qmul(o + 3, t, e); qnorm(o + 3); FOR(j, NJ) o[7 + j] = q[7 + j] + h * v[6 + j];
}
void g1_diff(const D *q0, const D *q1, D *v) {                                                      /* the v that moves q0 to q1 in the time 1 */
    D c[4] = {q0[3], -q0[4], -q0[5], -q0[6]}, r[4]; FOR(i, 3) v[i] = q1[i] - q0[i];
    qmul(r, c, q1 + 3); D n = sqrt(dot(r + 1, r + 1)), a = 2 * atan2(n, r[0]); if (a > M_PI) a -= 2 * M_PI;
    FOR(i, 3) v[3 + i] = n > 1e-15 ? r[1 + i] / n * a : 0;
    FOR(j, NJ) v[6 + j] = q1[7 + j] - q0[7 + j];
}
/* N control steps of the length H; step i in sub[i] parts. Command u_i = u0_i + K_i (e_i - e0_i), e_i = state - reference i (tangent space, 70 numbers). K, e0, qr = NULL: u = u0.
   Out: Q (N+1) x 36, V (N+1) x 35, E (N+1) x 70, U N x 29; A N x 70 x 70, B N x 70 x 29 where lin[i]. info: Newton rounds, most contacts, steps where two limbs touched. */
int g1_roll(const G1 *g, const D *P, const D *q0, const D *v0, int N, const int *sub, D H, const D *qr, const D *vr, const D *u0, const D *e0, const D *K, const int *lin,
            D *Q, D *V, D *E, D *U, F *A, F *B, int *info) {
    Step *s = aligned_alloc(64, (sizeof(Step) + 63) / 64 * 64); D q[NV + 1], v[NV], acc[NV], u[NU]; static __thread F T[NV][NC] ALIGNED, Y[NV][NC] ALIGNED; int ok = 1;
    memcpy(q, q0, sizeof q); memcpy(v, v0, sizeof v); memset(acc, 0, sizeof acc); s->rounds = 0; info[0] = info[1] = info[2] = 0;
    FOR(i, N + 1) {
        memcpy(Q + 36 * i, q, sizeof q); memcpy(V + 35 * i, v, sizeof v);
        if (qr) { g1_diff(qr + 36 * i, q, E + NX * i); FOR(j, NV) E[NX * i + NV + j] = v[j] - vr[35 * i + j]; }
        if (i == N) break;
        memcpy(u, u0 + NU * i, sizeof u);
        if (K) { D d[NX]; FOR(j, NX) d[j] = E[NX * i + j] - e0[NX * i + j]; FOR(m, NU) { const D *l = K + NX * (NU * i + m); D y = 0; FOR(j, NX) y += l[j] * d[j]; u[m] += y; } }
        memcpy(U + NU * i, u, sizeof u);
        int l = lin && lin[i]; D h = H / sub[i];
        if (l) { memset(T, 0, sizeof T); memset(Y, 0, sizeof Y); FOR(j, NV) T[j][j] = Y[j][NV + j] = 1; }
        FOR(e, sub[i]) {
            one_step(g, P, s, q, v, u, h, acc, l);
            if (s->nc > info[1]) info[1] = s->nc; info[2] += s->self;
            if (l) carry(g, P, s, acc, T, Y);
        }
        if (!isfinite(v[0]) || !isfinite(v[NV - 1])) {                                            /* the numbers ran away: the rest is NaN */
            ok = 0; for (int m = i + 1; m <= N; m++) { FOR(j, 36) Q[36 * m + j] = NAN; FOR(j, NV) V[NV * m + j] = NAN; if (qr) FOR(j, NX) E[NX * m + j] = NAN; }
            for (int m = i; m < N; m++) { FOR(j, NU) U[NU * m + j] = NAN; if (A) FOR(j, NX * NX) A[NX * NX * m + j] = NAN; if (B) FOR(j, NX * NU) B[NX * NU * m + j] = NAN; }
            break;
        }
        if (l) FOR(j, NV) {
            memcpy(A + NX * (NX * i + j), T[j], NX * 4); memcpy(A + NX * (NX * i + NV + j), Y[j], NX * 4);
            memcpy(B + NU * (NX * i + j), T[j] + NX, NU * 4); memcpy(B + NU * (NX * i + NV + j), Y[j] + NX, NU * 4);
        }
    }
    info[0] = s->rounds; free(s);
    return ok;
}
/* forces of the contacts at a state, for looking at: n x (body1, body2, point 3, force 3) after one step of the length h with the command u */
int g1_contacts(const G1 *g, const D *P, const D *q0, const D *v0, const D *u, D h, D *out) {
    Step *s = aligned_alloc(64, (sizeof(Step) + 63) / 64 * 64); D q[NV + 1], v[NV], acc[NV] = {0}; memcpy(q, q0, sizeof q); memcpy(v, v0, sizeof v); s->rounds = 0;
    one_step(g, P, s, q, v, u, h, acc, 0);
    int n = s->nc; FOR(i, n) { D *o = out + 8 * i; Con *c = s->C + i; o[0] = c->b1; o[1] = c->b2; FOR(j, 3) { o[2 + j] = c->r[j] + s->k.O[j]; o[5 + j] = c->f[j]; } }
    free(s); return n;
}
/* ---- 9 for the estimator: everything relative to the pelvis (q starts with 0 0 0, v too) ------------------------------------------------------------------- */
void g1_heavier(G1 *g, int b, D f) { g->mass[b] *= f; FOR(i, 9) g->inertia[b][i] *= f; }              /* body b gets f times as heavy (the same shape) */
/* p = M v, the momentum of what hangs on each dof;  d p / dt = b + motors + forces from outside   (b: turning axes and weight) */
void g1_momentum(const G1 *g, const D *q, const D *v, D *p, D *b) {
    Kin k; D V[NB][6], I[NB][10], h[NB][6]; kin(g, q, &k); twists(g, &k, v, V); inertias(g, &k, I);
    for (int i = 1; i < NB; i++) inert(h[i], I[i], V[i]);
    for (int j = NV - 1; j >= 0; j--) {
        int i = BOD(j); D sd[6] = {0}, r[3], *mc = I[i] + 6; const D *s = k.S[j];
        if (j > 2) crossm(sd, V[i], s);
        cross(r, s, mc);                                                                          /* m x velocity of the centre of what hangs on this dof */
        p[j] = dot6(s, h[i]) + (j > 5 ? g->arm[j - 6] * v[j] : 0); b[j] = dot6(sd, h[i]) - g->grav * (r[2] + I[i][9] * s[5]);
        if (j > 5) { int m = g->parent[i]; FOR(e, 6) h[m][e] += h[i][e]; FOR(e, 10) I[m][e] += I[i][e]; }
    }
}
/* what body b alone adds to the equation of motion, for each kg: Y (35), with the acceleration a */
void g1_share(const G1 *g, const D *q, const D *v, const D *a, int b, D *Y) {
    Kin k; D V[NB][6], I[NB][10], A[6] = {0, 0, 0, 0, 0, g->grav}, W[6], T[6], X[6]; kin(g, q, &k); twists(g, &k, v, V); inertias(g, &k, I); memset(Y, 0, NV * 8);
    FOR(c, g->nc[b]) { int j = g->chain[b][c]; if (j > 2) { crossm(X, V[BOD(j)], k.S[j]); FOR(i, 6) A[i] += X[i] * v[j]; } FOR(i, 6) A[i] += k.S[j][i] * a[j]; }
    inert(T, I[b], V[b]); inert(W, I[b], A); crossf(X, V[b], T); FOR(i, 6) W[i] += X[i];
    FOR(c, g->nc[b]) { int j = g->chain[b][c]; Y[j] = dot6(k.S[j], W) / g->mass[b]; }
}
/* own limbs nearer than near: n x (body 1, body 2, place 3, direction from 1 to 2, gap) */
int g1_limbs(const G1 *g, const D *q, D near, D *out) {
    Kin k; D A[MAXCAP][3], B[MAXCAP][3], O[3] = {0, 0, 0}; int n = 0; kin(g, q, &k);
    FOR(i, g->ncap) { int b = g->cbody[i]; mv(A[i], k.R[b], g->ca[i]); mv(B[i], k.R[b], g->cb[i]); FOR(s, 3) { A[i][s] += k.p[b][s]; B[i][s] += k.p[b][s]; } }
    FOR(e, g->npair) {
        int i = g->pair[e][0], j = g->pair[e][1]; D d2 = 0, far = near + g->crad[i] + g->crad[j] + 0.5 * (g->clen[i] + g->clen[j]); Con c;
        FOR(s, 3) { D x = 0.5 * (A[i][s] + B[i][s] - A[j][s] - B[j][s]); d2 += x * x; }
        if (d2 > far * far || n == MAXCON) continue;
        c.c2 = i; c.c1 = j; limbs(&c, g, O, A[i], B[i], A[j], B[j]);
        if (c.z >= near) continue;
        D *o = out + 9 * n++; o[0] = g->cbody[j]; o[1] = g->cbody[i]; FOR(s, 3) { o[2 + s] = c.r[s]; o[5 + s] = c.n[s]; } o[8] = c.z;
    }
    return n;
}
G1 *g1_new(const int *parent, const D *pos, const D *quat, const D *axis, const D *mass, const D *com, const D *inertia, const D *motor /* 6 x 29: armature kp kd tmax lo hi */, D grav,
           int ncap, const int *cbody, const D *ca, const D *cb, const D *crad, const D *clen, int npair, const int *pair) {
    if (ncap > MAXCAP || npair > MAXPAIR) return NULL;
    G1 *g = aligned_alloc(64, (sizeof(G1) + 63) / 64 * 64); memset(g, 0, sizeof *g);
    memcpy(g->parent, parent, sizeof g->parent); memcpy(g->pos, pos, sizeof g->pos); memcpy(g->quat, quat, sizeof g->quat); memcpy(g->axis, axis, sizeof g->axis);
    memcpy(g->mass, mass, sizeof g->mass); memcpy(g->com, com, sizeof g->com); memcpy(g->inertia, inertia, sizeof g->inertia); g->grav = grav;
    memcpy(g->arm, motor, 232); memcpy(g->kp, motor + 29, 232); memcpy(g->kd, motor + 58, 232); memcpy(g->tmax, motor + 87, 232); memcpy(g->lo, motor + 116, 232); memcpy(g->hi, motor + 145, 232);
    g->ncap = ncap; g->npair = npair; memcpy(g->cbody, cbody, 4 * ncap); memcpy(g->pair, pair, 8 * npair);
    memcpy(g->ca, ca, 24 * ncap); memcpy(g->cb, cb, 24 * ncap); memcpy(g->crad, crad, 8 * ncap); memcpy(g->clen, clen, 8 * ncap);
    FOR(j, NV) {
        g->nall[j] = j; FOR(i, j) g->all[j][i] = i;
        if (j < 6) { g->na[j] = j; FOR(i, j) g->anc[j][i] = i; }
        else { int p = DOF(parent[BOD(j)]); g->na[j] = g->na[p] + 1; memcpy(g->anc[j], g->anc[p], 4 * g->na[p]); g->anc[j][g->na[p]] = p; }
    }
    FOR(i, NV) g->all[NV][i] = i;
    FOR(j, NV) { FOR(c, g->na[j]) { int i = g->anc[j][c]; g->rel[j][g->nrel[j]++] = i; g->rel[i][g->nrel[i]++] = j; } g->rel[j][g->nrel[j]++] = j; }
    for (int b = 1; b < NB; b++) { int j = DOF(b); g->nc[b] = g->na[j] + 1; memcpy(g->chain[b], g->anc[j], 4 * g->na[j]); g->chain[b][g->na[j]] = j; }
    /* how easily each body and joint moves, in the straight pose: 1/3 trace of J M^-1 J' at its centre of mass; diagonal of M^-1 */
    D q[36] = {0}, v[NV] = {0}, tau[NV]; q[3] = 1; Kin k; Mat M; kin(g, q, &k); dyn(g, &k, v, NULL, M, tau, NULL, NULL); Tree t = {g->na, g->anc}; factor(M, t);
    for (int b = 1; b < NB; b++) {
        D c[3]; mv(c, k.R[b], g->com[b]); FOR(i, 3) c[i] += k.p[b][i] - k.O[i];
        FOR(i, 3) { D x[NV] = {0}, y[NV]; FOR(d, g->nc[b]) { D u[3]; pvel(u, k.S[g->chain[b][d]], c); x[g->chain[b][d]] = u[i]; } memcpy(y, x, sizeof y); solve(M, t, x); FOR(j, NV) g->wb[b] += x[j] * y[j] / 3; }
    }
    FOR(j, NJ) { D x[NV] = {0}; x[6 + j] = 1; solve(M, t, x); g->wj[j] = x[6 + j]; }
    return g;
}
void g1_free(G1 *g) { free(g); }
