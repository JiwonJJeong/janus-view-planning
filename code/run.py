"""The DreamFusion loop with a choice of camera policy.

Each iteration: choose a camera (the robot's action), render the student,
call the teacher once (one score-distillation step = one unit of compute),
back-propagate through the linear renderer, take an Adam step.
"""

import numpy as np

from scene import Camera, true_texture, N_TEX
from teacher import Teacher
from planner import Belief, JanusModel, ObservedRisk, choose
import metrics


class Adam:
    def __init__(self, shape, lr=0.03, b1=0.9, b2=0.99, eps=1e-8):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.lr, self.b1, self.b2, self.eps, self.n = lr, b1, b2, eps, 0

    def step(self, theta, g):
        self.n += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.n)
        vh = self.v / (1 - self.b2 ** self.n)
        return theta - self.lr * mh / (np.sqrt(vh) + self.eps)


_CACHE = {}


def setup(asset="head", janus_paint=False, **teacher_kw):
    """Camera and teacher for an asset: "head" (the textured sphere) or
    "bunny" (the Stanford Bunny mesh, assets.py)."""
    key = (asset, janus_paint) + tuple(sorted(teacher_kw.items()))
    if "cam" not in _CACHE:
        _CACHE["cam"] = Camera()
        _CACHE["true"] = true_texture()
    if key not in _CACHE:
        cam = _CACHE["cam"]
        if asset == "head":
            _CACHE[key] = Teacher(cam, _CACHE["true"], **teacher_kw)
        else:
            import assets
            from scene import AZIMUTHS, wrap
            lib = assets.library(cam.poses, asset)
            means = {el: np.stack([lib[(a, el)] for a in AZIMUTHS])
                     for el in sorted({p[1] for p in cam.poses})}
            jm = None
            if janus_paint == "mirror":
                # Two-fronted object: from behind (|psi| > 90) the guess is
                # the true view at the mirror azimuth 180 - psi, flipped
                # left-right, i.e. the front half reflected onto the back.
                from scene import IMG
                idx = [int(np.argmin(np.abs(wrap(AZIMUTHS - (180 - a)))))
                       for a in AZIMUTHS]
                jm = {el: m[idx].reshape(len(AZIMUTHS), IMG, IMG, 3)[:, :, ::-1]
                      .reshape(m.shape) for el, m in means.items()}
            elif janus_paint:
                jl = assets.library(cam.poses, asset + "_janus")
                jm = {el: np.stack([jl[(a, el)] for a in AZIMUTHS])
                      for el in sorted({p[1] for p in cam.poses})}
            _CACHE[key] = Teacher(cam, library=means, janus=jm,
                                  janus_back=janus_paint == "mirror", **teacher_kw)
    return _CACHE["cam"], _CACHE[key]


def run(policy="random", seed=0, iters=1500, beta=1.0, snr=10.0,
        stop_bits=None, replan=1, lr=0.03, sweep_frac=0.5, eval_every=50,
        log_pj=False, teacher_kw=None, risk="observed", eta=0.3, width=20.0):
    cam, T = setup(**(teacher_kw or {}))
    rng = np.random.default_rng(seed)
    theta = np.full((N_TEX, 3), 0.5)
    opt = Adam(theta.shape, lr=lr)
    bel = Belief(cam, snr=snr)
    jm = None
    obs = ObservedRisk(cam, T, eta=eta, width=width)
    if risk == "self" and (policy == "janus" or log_pj):
        jm = JanusModel(cam, T)
    hist = dict(k=[], t=[], pj_true=[], pj_pred=[], eer=[], curve=[],
                stop=None)
    pj = None
    for it in range(iters):
        if jm is not None and (it % replan == 0 or pj is None):
            pj = jm.predict(theta, bel.confidence())
        elif risk == "observed":
            pj = obs.p.copy()
        elif risk == "overlap":
            pj, _ = obs.overlap(cam.h, bel.confidence())
        k = choose(policy, rng, it, belief=bel, pj=pj, beta=beta, cam=cam,
                   sweep_steps=sweep_frac * iters)
        az, el = cam.poses[k]
        x = cam.render(theta, k)
        g, info = T.sds(x, az, el, rng)
        theta = np.clip(opt.step(theta, cam.backproject(g, k)), 0, 1)
        if policy in ("eer", "janus") or stop_bits is not None:
            gain = bel.eer()[k]
            hist["eer"].append(float(gain))
        bel.update(k)
        obs.update(k, info["p_wrong"])
        hist["k"].append(k)
        hist["t"].append(info["t"])
        hist["pj_true"].append(info["p_wrong"])
        if pj is not None:
            hist["pj_pred"].append(float(pj[k]))
        if (it + 1) % eval_every == 0:
            e = metrics.evaluate(theta)
            hist["curve"].append((it + 1, e["psnr"], e["faces"]))
        if stop_bits is not None and policy in ("eer", "janus"):
            val = bel.eer() * (1 - pj) if pj is not None else bel.eer()
            if val.max() < stop_bits:
                hist["stop"] = it + 1
                break
    res = metrics.evaluate(theta)
    res.update(metrics.evaluate_texture(theta))
    res["iters"] = len(hist["k"])
    return theta, res, hist


if __name__ == "__main__":
    import time
    for pol in ("random", "eer", "janus"):
        t0 = time.time()
        _, r, h = run(pol, seed=0, iters=600)
        print(pol, {k: r[k] for k in ("faces", "psnr", "psnr_back", "face_lons")},
              f"{time.time() - t0:.1f}s")


# --------------------------------------------------------------------------
# The same loop with the 3DGS student (gs.py).

class GSBelief:
    """Gaussian belief (information form) over the Gaussians' colours.

    h[c, i] = sum_p (T_ip alpha_ip)^2 from gs.Gaussians.info. Geometry moves
    during training, so h is recomputed every `info_every` steps; J keeps
    accumulating h(c_k) / r at each visit.
    """

    def __init__(self, h, J0=1.0, snr=1.0):
        self.J0 = J0
        self.r = h.max() / (snr * J0)
        self.h = h
        self.J = np.full(h.shape[1], J0)

    def eer(self, R=1.0):
        """Expected entropy reduction of one view whose measurement noise
        variance is R times the base value r (R = meas_noise(t))."""
        return 0.5 * np.log2(1 + self.h / (R * self.r * self.J[None])).sum(1)

    def update(self, k, R=1.0, p_wrong=0.0):
        """Measurement update with the Fisher information of the mixture
        measurement model: a wrong-view measurement carries no information
        about this asset, so h / (R r) is scaled by 1 - p_wrong."""
        self.J = self.J + (1 - p_wrong) * self.h[k] / (R * self.r)


class GSBeliefDir:
    """Direction-aware Gaussian belief: each Gaussian's 3D position has a
    3x3 information matrix J_i. A camera looking along d pins a Gaussian
    only across its image plane, so one view adds
        H_i(c) = h_i(c) (I - d d^T) / (R r)
    (the 3x3 block of A^T A that the scalar belief collapses to h_i).
    EER of a view: 1/2 sum_i log2 det(I + J_i^-1 H_i(c)), computed with
    Sylvester's identity on the 2x2 image-plane block E^T J_i^-1 E,
    E = [right, up] of the camera."""

    def __init__(self, h, poses, J0=1.0, snr=1.0):
        from scene import cam_frame
        self.J0 = J0
        self.r = h.max() / (snr * J0)
        self.h = h
        fr = [cam_frame(a, e) for a, e in poses]
        self.E = np.stack([np.stack([f[1], f[2]], 1) for f in fr])   # (C,3,2)
        self.P = np.stack([np.eye(3) - np.outer(f[0], f[0]) for f in fr])
        self.Jm = np.tile(J0 * np.eye(3), (h.shape[1], 1, 1))       # (N,3,3)

    @property
    def J(self):                          # scalar summary, for logging
        return np.trace(self.Jm, axis1=1, axis2=2) / 3

    def eer(self, R=1.0):
        S = np.linalg.inv(self.Jm)                                   # (N,3,3)
        B = np.einsum("cap,nab,cbq->cnpq", self.E, S, self.E)       # (C,N,2,2)
        s = self.h / (R * self.r)                                    # (C,N)
        det = ((1 + s * B[..., 0, 0]) * (1 + s * B[..., 1, 1])
               - (s * B[..., 0, 1]) ** 2)
        return 0.5 * np.log2(np.maximum(det, 1.0)).sum(1)

    def update(self, k, R=1.0, p_wrong=0.0):
        w = (1 - p_wrong) * self.h[k] / (R * self.r)                 # (N,)
        self.Jm = self.Jm + w[:, None, None] * self.P[k][None]


def run_gs(policy="random", seed=0, iters=1500, beta=1.0, snr=1.0,
           n_gauss=2000, info_every=50, eta=0.3, width=20.0, eval_every=250,
           teacher_kw=None, lr_scale=1.0, risk="overlap", n0=2.0,
           lam=0.995, nu=0.1, thompson=True, t_cond=True,
           snaps=(), observe="classifier", prior="flat", gs_kw=None,
           anneal=None, info="scalar", risk_model="beta"):
    """risk_model: "beta" (P_J(c, t), Beta counts per pose and t band) or
    "render" (P_J(A(c) theta, t), planner.RenderRisk: logistic in the
    render's distinctness and the noise level).
    info: "scalar" (one information number per Gaussian) or "dir"
    (3x3 per Gaussian, a view informs only across its image plane).
    observe: how the planner sees the Janus outcome of a teacher call.
    "classifier" (default) is black-box: a frozen view classifier on the
    teacher's x0_hat (planner.ViewClassifier). "oracle" reads the
    teacher's internal view posterior (the earlier runs). prior: "flat"
    P_J = 0.5 everywhere, or "oracle" (the teacher's prompt prior). The
    planner's only other contact with the teacher is its public noise
    schedule, for R(t)."""
    import torch
    from gs import Gaussians, make_optimizer
    from scene import AZIMUTHS
    cam, T = setup(**(teacher_kw or {}))
    rng = np.random.default_rng(seed)
    model = Gaussians(n=n_gauss, seed=seed, **(gs_kw or {}))
    opt = make_optimizer(model, lr_col=0.03 * lr_scale, lr_mu=0.004 * lr_scale,
                         lr_op=0.05 * lr_scale, lr_s=0.01 * lr_scale)
    obs = ObservedRisk(cam, T, eta=eta, width=width)
    from teacher import T_MIN, T_MAX
    from planner import BetaRisk, RenderRisk, ViewClassifier, meas_noise
    tpol = policy in ("teer", "tjanus")
    if risk_model != "render":
        brisk = BetaRisk(cam, T if prior == "oracle" else None, n0=n0,
                         width=width, lam=lam)
    if observe != "classifier":
        vcls = None
    elif T.jmeans is None:
        vcls = ViewClassifier(T.means, T.psi)
    else:
        # a face classifier calls a painted face on the back end "front"
        back = np.abs(((T.psi + 180) % 360) - 180) > 90
        refs = {el: np.concatenate([T.means[el], T.jmeans[el][back]])
                for el in T.means}
        vcls = ViewClassifier(refs, np.concatenate([T.psi, 0 * T.psi[back]]))
    if risk_model == "render":
        brisk = RenderRisk(cam, T.alpha_sigma, vcls, lam=lam, seed=seed)
    lib = T.means[0.0]                       # true equator views, for eval
    # a mirrored second front is a real front view: the face count sees it
    jlib = None if T.jmeans is None or T.janus_back else T.jmeans[0.0]
    need_info = policy in ("eer", "janus", "janus_pow", "teer", "tjanus")
    bel = None
    hist = dict(k=[], t=[], pj_true=[], pj_pred=[], y_obs=[], curve=[],
                snaps={})

    def equator_views():
        with torch.no_grad():
            return np.stack([model.render(a, 0.0).numpy().astype(float)
                             for a in AZIMUTHS])

    for it in range(iters):
        if need_info and it % info_every == 0:
            h = np.stack([model.info(a, e) for a, e in cam.poses])
            if risk_model == "render":
                with torch.no_grad():
                    brisk.set_renders(np.stack([
                        model.render(a, e).numpy().astype(float)
                        for a, e in cam.poses]))
            if bel is None:
                bel = (GSBeliefDir(h, cam.poses, snr=snr) if info == "dir"
                       else GSBelief(h, snr=snr))
            else:
                bel.h = h
        # DreamFusion's own draw; anneal=(t_end, steps) shrinks the top of
        # the range linearly from T_MAX to t_end (ProlificDreamer/DreamTime)
        t_hi = (T_MAX if anneal is None else
                max(anneal[0], T_MAX - (T_MAX - anneal[0]) * it / anneal[1]))
        t = rng.uniform(T_MIN, t_hi)
        R = (meas_noise(t if t_cond else 0.5, nu, T.alpha_sigma)
             if tpol else 1.0)
        if tpol:
            tq = t if t_cond else 0.5      # ablation: ignore t when planning
            pj = brisk.sample(tq, rng) if thompson else brisk.mean(tq)
            gain = bel.eer(R)
            if policy == "teer":
                score = gain
            else:
                score = gain * (1 - (1 + beta) * pj)
            best = np.flatnonzero(score >= score.max() - 1e-12)
            k = int(rng.choice(best))
        else:
            if risk == "overlap" and bel is not None:
                pj, _ = obs.overlap(bel.h, 1 - bel.J0 / bel.J)
            else:
                pj = obs.p.copy()
            k = choose(policy, rng, it, belief=bel, pj=pj, beta=beta, cam=cam,
                       sweep_steps=0.5 * iters)
        az, el = cam.poses[k]
        x = model.render(az, el)
        g, info = T.sds(x.detach().numpy().astype(float), az, el, rng, t=t)
        opt.zero_grad()
        x.backward(torch.as_tensor(g, dtype=x.dtype))
        opt.step()
        y = (vcls.wrong_mass(info["x0"], az, el) if vcls is not None
             else info["p_wrong"])
        if bel is not None:
            bel.update(k, R, y if tpol else 0.0)
        obs.update(k, y)
        brisk.update(k, t if t_cond else 0.5, y)
        hist["y_obs"].append(y)
        hist["k"].append(k)
        hist["t"].append(info["t"])
        hist["pj_true"].append(info["p_wrong"])
        hist["pj_pred"].append(float(brisk.mean(t if t_cond else 0.5)[k] if tpol else pj[k]))
        if (it + 1) in snaps:
            hist["snaps"][it + 1] = equator_views()
            if hasattr(brisk, "a"):
                hist.setdefault("risk", {})[it + 1] = brisk.a / (brisk.a + brisk.b)
        if (it + 1) % eval_every == 0:
            e = metrics.view_outcome(equator_views(), lib, jlib)
            hist["curve"].append((it + 1, e["view_psnr"], e["faces"],
                                  e["outcome"]))
    res = metrics.view_outcome(equator_views(), lib, jlib)
    res["iters"] = iters
    return model, res, hist
