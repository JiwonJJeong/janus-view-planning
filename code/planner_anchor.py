"""Anchored misread risk (new; planner.py and run.py are not changed).

Idea. The teacher works out which view it is looking at from what it can
recognise in the noised render. A view that already shows well-determined
(low-entropy) Gaussians gives it something to recognise, so the view can be
used at a higher noise level; a view that shows only blob cannot.

Anchored information of view c (bits the belief already holds about what
the view shows, weighted by how much each Gaussian contributes to it):

    K(c) = sum_i  dH_i  h_i(c) / r,       dH_i = 1/2 log2(J_i / J0)

(dH_i = 1/2 log2 det(J_i) / J0^3 for the 3x3 belief). The teacher sees it
through the noise, so what counts is the anchored signal-to-noise ratio

    kappa(c, t) = K(c) / R(t),            R(t) = sigma_t^2 / alpha_t^2 + nu.

Misread model. Deciding between the correct view and a wrong one is a
two-hypothesis test whose log-likelihood ratio grows with kappa, so the
log-odds of a misread fall with it:

    logit P_J(c, t) = a_s(c) - b ln(1 + kappa(c, t)).

a_s is the log-odds of a misread on a blob for prompt sector s (front,
side, back); b >= 0 is how fast recognisable content removes it. Both are
learned online from the planner's own readings y_k of the teacher's
outputs (Bayesian logistic regression, Laplace / EKF update), so nothing
about the teacher is read except its public noise schedule.

Noise ceiling. P_J(c, t) <= p is the same as

    R(t) <= R*(c) = K(c) / (exp((a_s - logit p) / b) - 1),

so every view has a highest usable noise level, and it rises in
proportion to the anchored information K(c): side and back views are
released to higher t as soon as they contain enough low-entropy Gaussians.

Filter. w = [a_front, a_side, a_back, b] ~ N(mu, Lam^-1).
  predict: Lam <- lam Lam + (1 - lam) Lam0   (forget toward the prior;
           bounded, unlike S <- S / lam, which blows up for a sector that
           is not visited for a while)
  update:  Lam += p (1 - p) f f^T,  mu += Lam^-1 f (y - p),
           f = [onehot(s), -ln(1 + kappa)].
Decisions use a Thompson sample of w.
"""

import numpy as np

from teacher import sector


def entropy_drop(bel):
    """Bits each Gaussian's belief has lost since the prior (>= 0).
    Works for run.GSBelief (scalar J) and run.GSBeliefDir (3x3 J)."""
    if hasattr(bel, "Jm"):
        det = np.linalg.det(bel.Jm) / bel.J0 ** 3
        return 0.5 * np.log2(np.maximum(det, 1.0))
    return 0.5 * np.log2(np.maximum(bel.J / bel.J0, 1.0))


def anchored_info(bel):
    """K(c) for every pose: entropy-weighted visibility, in units of r."""
    return bel.h @ entropy_drop(bel) / bel.r


class AnchorRisk:
    def __init__(self, cam, a0=(0.0, 0.0, 0.0), b0=1.0, s0=1.0, lam=0.995):
        """a0: prior mean of the blob log-odds per prompt sector
        (front, side, back). (0, 0, 0) is the agnostic prior P_J = 0.5.
        b0: prior mean of b. s0: prior standard deviation of every weight."""
        az = np.array([p[0] for p in cam.poses])
        self.onehot = np.eye(3)[sector(az)]
        self.mu0 = np.array([*a0, b0], float)
        self.mu = self.mu0.copy()
        self.Lam0 = np.eye(4) / s0 ** 2
        self.Lam = self.Lam0.copy()
        self.lam = lam

    @staticmethod
    def _sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    def feats(self, K, R):
        return np.column_stack([self.onehot, -np.log1p(K / R)])

    def mean(self, K, R):
        return self._sig(self.feats(K, R) @ self.mu)

    def sample(self, K, R, rng):
        w = rng.multivariate_normal(self.mu, np.linalg.inv(self.Lam))
        w[3] = max(w[3], 0.0)              # content never raises the risk
        return self._sig(self.feats(K, R) @ w)

    def update(self, k, K, R, y):
        f = np.append(self.onehot[k], -np.log1p(K[k] / R))
        self.Lam = self.lam * self.Lam + (1 - self.lam) * self.Lam0
        p = self._sig(f @ self.mu)
        self.Lam = self.Lam + p * (1 - p) * np.outer(f, f)
        self.mu = self.mu + np.linalg.solve(self.Lam, f) * (y - p)
        self.mu[3] = max(self.mu[3], 0.0)

    def noise_ceiling(self, K, p=0.5):
        """R*(c): the largest measurement noise at which view c is still
        read correctly with probability 1 - p."""
        a = self.onehot @ self.mu[:3]
        b = max(self.mu[3], 1e-6)
        return K / np.maximum(np.expm1((a - np.log(p / (1 - p))) / b), 1e-9)


class FastDir:
    """Same expected entropy reduction as run.GSBeliefDir.eer, computed
    with one matrix product instead of a three-operand einsum.

        B_cn = E_c^T S_n E_c  is linear in the 9 entries of S_n = J_n^-1.
    """

    def __init__(self, bel):
        E = bel.E                                         # (C, 3, 2)
        self.M = np.einsum("cap,cbq->cpqab", E, E).reshape(len(E), 4, 9)

    def eer(self, bel, R=1.0):
        S = np.linalg.inv(bel.Jm).reshape(-1, 9)          # (N, 9)
        B = np.einsum("cjk,nk->cnj", self.M, S, optimize=True)   # (C,N,4)
        s = bel.h / (R * bel.r)
        det = ((1 + s * B[..., 0]) * (1 + s * B[..., 3])
               - (s * B[..., 1]) ** 2)
        return 0.5 * np.log2(np.maximum(det, 1.0)).sum(1)
