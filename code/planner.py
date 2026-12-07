"""The camera as a sensing robot: one probabilistic model, two beliefs.

Probabilistic measurement model. One SDS call at camera c and noise level t
(t is drawn by DreamFusion, not chosen) is a measurement of the asset from a
sensor that sometimes misreads the view. As in a LIDAR beam model it is
a mixture,

    z | theta, c, t ~ (1 - P_J(c,t)) N(A(c) theta + b(c), R(t))     correct view
                    +      P_J(c,t)  q_wrong(z | c, t)                wrong view

with R(t) = sigma_t^2 / alpha_t^2 + nu (z_t = alpha x + sigma eps carries
information alpha^2 / sigma^2 about the render) and P_J the Janus
probability: the teacher's posterior mass on views more than 45 deg away.
Both unknowns of this model are tracked with Bayes filters, each a Markov
model (predict) plus a measurement update:

  * Asset belief, Gaussian with diagonal information J_i. The asset changes
    only through the measurements, so the predict step is the identity and
    the update adds the Fisher information of the mixture. A wrong-view
    measurement carries no information about this asset, so to first order
    the Fisher information is scaled by the probability the measurement is
    correct: J_i += (1 - y_k) h_i(c_k) / (R(t_k) r), with h_i = diag(A^T A)
    (or sum_p (T_ip alpha_ip)^2 for 3DGS).

  * Janus belief, Beta per (pose, noise band). P_J drifts as the student
    changes, which we model as a slowly varying Markov process; its predict
    step is exponential forgetting toward the prompt prior, and its update
    is the conjugate Beta-Bernoulli update with the observed y_k.

Information gain. The expected entropy reduction (EER) of view c at noise t
is the mutual information between the asset and a correct measurement,

    EER(c, t) = 1/2 sum_i log2(1 + h_i(c) / (R(t) r J_i))      [bits].

Policy. A greedy (one-step) choice in the Markov decision process whose
state is (asset belief, Janus belief) and whose action is c given t:
maximise expected correct information minus beta times expected wrong
information,

    S(c, t) = (1 - P_J) EER - beta P_J EER = EER(c, t) [1 - (1 + beta) P_J(c, t)].

beta prices the long-run cost of a wrong-view step: once a face is painted
on the back, the teacher reads the back as a front and P_J there goes to 1,
an absorbing Janus state that a one-step score cannot see by itself.

(The texture-student path also keeps two earlier risk estimators,
JanusModel, a self-model that proved miscalibrated, and ObservedRisk, an
azimuth-kernel moving average; BetaRisk replaces both for the 3DGS runs.)
"""

import numpy as np

from teacher import alpha_sigma, sector
from scene import wrap, cam_dir

T_QUAD = np.array([0.2, 0.4, 0.6, 0.8])      # noise levels averaged for P_J


class Belief:
    def __init__(self, cam, J0=1.0, snr=10.0):
        """snr: information a texel at the image centre gains from one view,
        relative to the prior (h_max / (r J0))."""
        self.cam = cam
        self.J0 = J0
        self.r = cam.h.max() / (snr * J0)
        self.J = np.full(cam.h.shape[1], J0)

    def eer(self):
        """EER(c) for every candidate pose (bits)."""
        return 0.5 * np.log2(1 + self.cam.h / (self.r * self.J[None])).sum(1)

    def update(self, k):
        self.J = self.J + self.cam.h[k] / self.r

    def confidence(self):
        return 1 - self.J0 / self.J

    def entropy(self):
        """Differential entropy of the belief, up to a constant (bits)."""
        return -0.5 * np.log2(self.J).sum()


class JanusModel:
    """Predicts P_J(c) for every candidate from the student's state."""

    def __init__(self, cam, teacher):
        self.cam, self.T = cam, teacher
        self.el_groups = {}
        for el in sorted({p[1] for p in cam.poses}):
            ks = [cam.index[(a, el)] for a in teacher.psi]
            self.el_groups[el] = np.array(ks)
        # pixel weight sums, to turn texel confidence into pixel confidence
        self.rowsum = [A.rowsum() for A in cam.A]
        self.lp = np.stack([teacher.log_prior(a) for a in teacher.psi])
        self.far = np.abs(wrap(teacher.psi[None] - teacher.psi[:, None])) > 45

    def predict(self, theta, conf):
        out = np.empty(len(self.cam.poses))
        T = self.T
        for el, ks in self.el_groups.items():
            X = np.stack([self.cam.render(theta, k) for k in ks])      # (36,P,3)
            C = np.stack([(self.cam.A[k] @ conf) /
                          np.maximum(self.rowsum[k], 1e-12) for k in ks])  # (36,P)
            S = (X ** 2).sum(2)
            # d2[a, b] = sum_p C_a C_b |x_a - x_b|^2, as matrix products
            d2 = (C * S) @ C.T + C @ (C * S).T
            for ch in range(3):
                CX = C * X[:, :, ch]
                d2 -= 2 * CX @ CX.T
            d2 = np.maximum(d2, 0)
            pj = np.zeros(len(ks))
            for t in T_QUAD:
                al, si = alpha_sigma(t)
                var = si ** 2 + al ** 2 * T.s ** 2
                lw = self.lp - T.gamma * al ** 2 * d2 / (2 * var)
                lw -= np.logaddexp.reduce(lw, axis=1, keepdims=True)
                pj += (np.exp(lw) * self.far).sum(1)
            out[ks] = pj / len(T_QUAD)
        return out


def choose(policy, rng, step, belief=None, pj=None, beta=0.0, cam=None,
           sweep_steps=None):
    """Return the pose index for this iteration."""
    n = len(cam.poses)
    if policy == "random":                         # vanilla DreamFusion
        return int(rng.integers(n))
    if policy == "sweep":                          # hand-made curriculum
        # azimuth range widens linearly from +-30 to +-180 deg
        lim = 30 + 150 * min(1.0, step / sweep_steps)
        ok = [k for k, (a, e) in enumerate(cam.poses) if abs(a) <= lim]
        return int(rng.choice(ok))
    eer = belief.eer()
    if policy == "eer":                            # next-best-view, no Janus term
        score = eer
    elif policy == "janus":                        # linear form (can go negative)
        score = eer * (1 - (1 + beta) * pj)
    elif policy == "janus_pow":                    # sign-safe form
        score = eer * (1 - pj) ** (1 + beta)
    else:
        raise ValueError(policy)
    best = np.flatnonzero(score >= score.max() - 1e-12)
    return int(rng.choice(best))


class ObservedRisk:
    """P_J(c) measured from the teacher's own view posterior.

    Each SDS call returns p(psi | z_t, prompt) for the camera it used (in a
    real text-to-image model this is a diffusion classifier over the view
    prompts). Its mass more than 45 deg off the camera is an observation of
    P_J at that pose. The estimate starts at the prompt-only prior (what the
    teacher believes before it sees any content) and is updated by an
    exponential moving average, spread to nearby azimuths at the same
    elevation with a Gaussian kernel of width `width` deg.
    """

    def __init__(self, cam, teacher, eta=0.3, width=20.0):
        self.cam, self.eta = cam, eta
        poses = np.array(cam.poses)
        self.p = np.array([teacher.wrong_view_mass(np.exp(teacher.log_prior(a)), a)
                           for a, _ in cam.poses])
        da = np.abs(wrap(poses[:, None, 0] - poses[None, :, 0]))
        same = poses[:, None, 1] == poses[None, :, 1]
        self.K = np.exp(-0.5 * (da / width) ** 2) * same

        self.prior = self.p.copy()
        self.known = None          # EMA of P_J observed on all visits

    def update(self, k, p_obs):
        g = self.eta * self.K[k]
        self.p = (1 - g) * self.p + g * p_obs
        self.known = p_obs if self.known is None else (
            (1 - 0.05) * self.known + 0.05 * p_obs)

    def overlap(self, h, conf):
        """FOV-weighted risk: prior on the unknown part of each view,
        observed risk on the part already known.

        f(c) = sum_i h_i(c) conf_i / sum_i h_i(c) is the fraction of view c's
        information that falls on elements the belief already knows
        (conf_i = 1 - J0 / J_i), and
        P_J(c) = (1 - f(c)) P_prior(c) + f(c) P_known.
        """
        f = (h * conf[None]).sum(1) / np.maximum(h.sum(1), 1e-12)
        pk = self.prior.min() if self.known is None else self.known
        return (1 - f) * self.prior + f * pk, f


# --------------------------------------------------------------------------
# t-conditioned planning. DreamFusion draws the noise level t ~ U(0.02, 0.98)
# itself; the robot does not control it. It sees t first and then picks the
# camera, so both the risk and the information are functions of (c, t).

T_EDGES = np.linspace(0.02, 0.98, 9)          # 8 noise bands


def t_band(t):
    return int(np.clip(np.searchsorted(T_EDGES, t) - 1, 0, len(T_EDGES) - 2))


class BetaRisk:
    """Bayes filter for the Janus probability P_J(c, t).

    Each teacher call at (c_k, t_k) returns y_k = posterior mass on views
    more than 45 deg from c_k (a fractional Bernoulli outcome). Per cell
    (pose, t band) the belief is Beta(a, b):

      prior:   a = n0 p0(c), b = n0 (1 - p0(c)), p0 = prompt-only prior mass
      update:  a += w y_k, b += w (1 - y_k),  w = K_az(c, c_k) K_t(t, t_k)
      predict: (a, b) <- lam (a, b) + (1 - lam) (a, b)_prior

    The predict step is the Markov model of P_J: the student changes every
    step, so old evidence loses weight and the belief relaxes toward the
    prompt prior (the usual forgetting approximation for a Beta filter on a
    slowly drifting parameter). The kernel shares evidence between nearby
    azimuths and noise bands. Decisions
    use a Thompson sample P~_J ~ Beta(a, b), which explores cells whose risk
    is uncertain.
    """

    def __init__(self, cam, teacher=None, n0=2.0, width=20.0, t_width=1.0,
                 lam=0.995, p0=0.5):
        """teacher=None: a flat prior, P_J = p0 everywhere (the planner does
        not know the teacher's bias). With a teacher, p0(c) is that
        teacher's prompt-only prior mass off the view (an oracle prior,
        kept only to reproduce the earlier runs)."""
        poses = np.array(cam.poses)
        if teacher is None:
            p0 = np.full(len(cam.poses), p0)
        else:
            p0 = np.array([teacher.wrong_view_mass(
                np.exp(teacher.log_prior(a)), a) for a, _ in cam.poses])
        nb = len(T_EDGES) - 1
        self.a0 = np.repeat((n0 * p0)[:, None], nb, 1)
        self.b0 = np.repeat((n0 * (1 - p0))[:, None], nb, 1)
        self.a, self.b, self.lam = self.a0.copy(), self.b0.copy(), lam
        da = np.abs(wrap(poses[:, None, 0] - poses[None, :, 0]))
        same = poses[:, None, 1] == poses[None, :, 1]
        self.Kaz = np.exp(-0.5 * (da / width) ** 2) * same
        bi = np.arange(nb)
        self.Kt = np.exp(-0.5 * ((bi[:, None] - bi[None]) / t_width) ** 2)

    def mean(self, t):
        j = t_band(t)
        return self.a[:, j] / (self.a[:, j] + self.b[:, j])

    def sample(self, t, rng):
        j = t_band(t)
        return rng.beta(self.a[:, j], self.b[:, j])

    def update(self, k, t, y):
        w = self.Kaz[k][:, None] * self.Kt[t_band(t)][None]
        self.a = self.lam * self.a + (1 - self.lam) * self.a0 + w * y
        self.b = self.lam * self.b + (1 - self.lam) * self.b0 + w * (1 - y)


def meas_noise(t, nu=0.1, schedule=None):
    """Variance of the teacher's x0 measurement at noise t, relative units.

    z_t = alpha x + sigma eps carries Fisher information alpha^2 / sigma^2
    about x, so the measurement noise is sigma^2 / alpha^2; nu is a floor
    for the teacher's own model error (it is never exact even at t -> 0).
    """
    if schedule is None:
        from teacher import alpha_sigma as schedule
    al, si = schedule(t)
    return si ** 2 / al ** 2 + nu


class ViewClassifier:
    """A view classifier that reads only the teacher's denoised image.

    Black-box observation of the Janus outcome: after a teacher call the
    planner has x0_hat (any diffusion model returns it, as
    x0_hat = (z_t - sigma eps_hat) / alpha). The classifier says which
    view x0_hat shows, p(psi | x0_hat) ~ exp(-d(x0_hat, T_psi) / tau),
    with d the squared distance between coarse (blurred, grayscale)
    images, and y = its mass more than 45 deg from the camera.

    T_psi are coarse reference views of the object class, the stand-in
    for a zero-shot classifier such as CLIP ("a photo of the back of a
    rabbit") or a pose estimator. They are blurred so they carry layout,
    not detail, and tau = 3 was set once on the head and frozen. The
    classifier never sees the teacher's internal posterior, bias or
    temperature.
    """

    def __init__(self, refs, psi, tau=3.0, blur=2.0, tol=45.0):
        from scene import IMG
        # tau and blur were set at 40 x 40; scale them with the image so the
        # classifier sees the same coarse picture at any resolution
        tau = tau * IMG * IMG / 1600.0
        blur = blur * IMG / 40.0
        self.img, self.psi, self.tau, self.tol = IMG, psi, tau, tol
        r = np.arange(-int(3 * blur), int(3 * blur) + 1)
        g = np.exp(-r ** 2 / (2 * blur ** 2))
        self.g = g / g.sum()
        self.T = {el: self._coarse(v) for el, v in refs.items()}

    def _coarse(self, v):
        im = np.asarray(v).reshape(-1, self.img, self.img, 3).mean(-1)
        for ax in (1, 2):
            im = np.apply_along_axis(
                lambda a: np.convolve(a, self.g, mode="same"), ax, im)
        return im.reshape(len(im), -1)

    def posterior(self, x0, el):
        d = ((self._coarse(x0[None]) - self.T[el]) ** 2).sum(1)
        l = -(d - d.min()) / self.tau
        p = np.exp(l)
        return p / p.sum()

    def wrong_mass(self, x0, az, el):
        p = self.posterior(x0, el)
        return float(p[np.abs(wrap(self.psi - az)) > self.tol].sum())


class RenderRisk:
    """Misread risk as a function of the render and t: P_J(A(c) theta, t).

    The planner simulates its own sensor model on its own render: the
    teacher effectively measures x~ = A(c) theta + v, v ~ N(0, R(t)),
    R(t) = sigma_t^2 / alpha_t^2 (z_t / alpha_t). It draws S such x~ per
    pose and noise level, reads each with the frozen view classifier, and
    takes the mean wrong-view mass p^(A(c) theta, t). A clearly formed
    back is still classified "back" at fairly high t; a blob, or a back
    with a face starting to form, is not. The logistic model

        P_J = sigmoid(f^T w),  f = [front, side, back prompt one-hot,
                                    logit p^(A(c) theta, t)]

    calibrates that simulation against the classifier's readings of the
    teacher's actual outputs: Gaussian belief w ~ N(mu, S), prior mean
    w = [0, 0, 0, 1] (trust the simulation), Laplace / EKF update
    S^-1 += p(1-p) f f^T, mu += S f (y - p), forgetting S /= lam, and
    Thompson samples of w for decisions. Only the render, t, the prompt
    label and the planner's own classifier enter; never the teacher.
    """

    T_GRID = np.linspace(0.02, 0.98, 13)

    def __init__(self, cam, schedule, vcls, S=6, s0=1.0, lam=0.995, seed=0):
        from teacher import sector
        poses = np.array(cam.poses)
        self.az, self.el = poses[:, 0], poses[:, 1]
        self.onehot = np.eye(3)[sector(self.az)]
        self.sched, self.vcls, self.lam = schedule, vcls, lam
        rng = np.random.default_rng(10_000 + seed)
        P = vcls.img * vcls.img
        # coarse(x + r eps) = coarse(x) + r coarse(eps): one noise bank
        self.E = vcls._coarse(rng.normal(size=(S, P, 3)))     # (S, P)
        self.mu = np.array([0.0, 0.0, 0.0, 1.0])
        self.S = s0 ** 2 * np.eye(4)
        self.L = np.zeros((len(poses), len(self.T_GRID)))     # logit p^

    def set_renders(self, X):
        """X: (C, P, 3) current renders at every pose."""
        v = self.vcls
        CX = v._coarse(X)                                     # (C, P)
        out = np.zeros_like(self.L)
        for el in np.unique(self.el):
            idx = np.flatnonzero(self.el == el)
            Tr = v.T[el]                                      # (N, P)
            far = np.abs(wrap(v.psi[None] - self.az[idx][:, None])) > v.tol
            for j, t in enumerate(self.T_GRID):
                al, si = self.sched(t)
                Z = CX[idx][:, None] + (si / al) * self.E[None]   # (G,S,P)
                d = ((Z ** 2).sum(-1)[..., None] + (Tr ** 2).sum(-1)
                     - 2 * Z @ Tr.T)                           # (G,S,N)
                l = -(d - d.min(-1, keepdims=True)) / v.tau
                q = np.exp(l)
                q /= q.sum(-1, keepdims=True)
                pw = (q * far[:, None]).sum(-1).mean(1)
                pw = np.clip(pw, 1e-3, 1 - 1e-3)
                out[idx, j] = np.log(pw / (1 - pw))
        self.L = out

    def feats(self, t):
        j = int(np.argmin(np.abs(self.T_GRID - t)))
        return np.column_stack([self.onehot, self.L[:, j]])

    def mean(self, t):
        return 1 / (1 + np.exp(-self.feats(t) @ self.mu))

    def sample(self, t, rng):
        w = rng.multivariate_normal(self.mu, self.S)
        return 1 / (1 + np.exp(-self.feats(t) @ w))

    def update(self, k, t, y):
        f = self.feats(t)[k]
        self.S = self.S / self.lam
        p = 1 / (1 + np.exp(-f @ self.mu))
        Si = np.linalg.inv(self.S) + p * (1 - p) * np.outer(f, f)
        self.S = np.linalg.inv(Si)
        self.mu = self.mu + self.S @ f * (y - p)
