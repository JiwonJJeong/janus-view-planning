"""Teacher: a view-biased 2D diffusion prior with a closed-form denoiser.

In DreamFusion the teacher is a frozen text-to-image diffusion model
eps_phi(z_t; y, t). Here it is replaced by the exact denoiser of a Gaussian
mixture image prior,

    p(x | y) = sum_psi pi(psi | y) N(x; m_psi, s^2 I),

one component per azimuth psi, whose mean m_psi = A(psi) theta* + b(psi) is
the true asset seen from psi. The mixture weights carry the two biases that
cause the Janus effect in real text-to-image models:

  * canonical-view bias  pi(psi) ~ exp(kappa cos psi): photos of "a head"
    are mostly frontal, so the prior over the *view* leans to psi = 0;
  * weak prompt adherence: the view-dependent prompt ("front view",
    "side view", "back view") only multiplies the right sector by rho.

Under a Gaussian mixture, Tweedie's formula gives the denoised image in
closed form: the posterior over which view the noisy image is (Bayes' rule)
times the per-component posterior mean. So the teacher's "measurement" of
the student render comes out of Bayes' rule, and the Janus effect is
whatever that posterior does. It is not scripted.
"""

import numpy as np

from scene import AZIMUTHS, IMG, wrap

T_MIN, T_MAX = 0.02, 0.98          # DreamFusion's t ~ U(0.02, 0.98)


def alpha_sigma(t):
    """Variance-preserving cosine schedule, alpha^2 + sigma^2 = 1."""
    return np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)


def alpha_sigma_linear(t, b0=0.1, b1=20.0):
    """DDPM's linear-beta schedule in continuous time (Song et al. 2021):
    log alpha_bar(t) = -(b0 t + (b1 - b0) t^2 / 2). Stable Diffusion uses
    a variant of it; it is noisier than the cosine schedule at the same t."""
    ab = np.exp(-(b0 * t + 0.5 * (b1 - b0) * t ** 2))
    return np.sqrt(ab), np.sqrt(1 - ab)


SCHEDULES = {"cosine": alpha_sigma, "linear": alpha_sigma_linear}


def sector(az):
    """DreamFusion/threestudio view prompt for an azimuth (deg)."""
    a = np.abs(wrap(az))
    return np.where(a <= 45, 0, np.where(a >= 135, 2, 1))   # front/side/back


class Teacher:
    def __init__(self, cam, theta_true=None, kappa=2.0, rho=0.6, s=0.25,
                 gamma=0.02, library=None, schedule="cosine", tilt=0.0,
                 janus=None, janus_w=0.0, janus_back=False):
        """kappa: front bias; rho: prompt adherence (1/3 = ignores prompt);
        s: within-view spread of the prior (pixel units); gamma: fraction of
        pixels that are independent (images are spatially correlated, so the
        likelihood is tempered by the effective number of pixels).
        library: {elevation: (36, P, 3) true views}; if None, rendered from
        theta_true with the texture camera. schedule: the noise schedule
        (the one piece of the teacher a planner may read, as it is public
        in any diffusion model's scheduler config). tilt: an extra
        log-weight tilt * cos(2 psi) that favours profile views (tilt > 0),
        a second canonical view as for animals photographed side-on."""
        # gamma was set at 40 x 40 pixels; the number of independent pixels
        # is a property of the image content, so keep gamma * P fixed
        self.cam, self.kappa, self.rho, self.s, self.gamma = (
            cam, kappa, rho, s, gamma * 1600.0 / (IMG * IMG))
        self.alpha_sigma = SCHEDULES[schedule]
        self.psi = AZIMUTHS
        # Library of true views m_psi at every camera elevation.
        if library is None:
            library = {}
            for el in sorted({p[1] for p in cam.poses}):
                library[el] = np.stack(
                    [cam.render(theta_true, cam.index[(a, el)])
                     for a in self.psi])
        self.means = library
        rad = np.radians(self.psi)
        self.log_bias = kappa * np.cos(rad) + tilt * np.cos(2 * rad)
        self.sec_psi = sector(self.psi)
        # Optional Janus guesses: views of the same body with a face painted
        # on its back end ({elevation: (36, P, 3)}). A 2D model reads a
        # painted face as a front, so their bias is kappa |cos psi|: a face
        # at either end is "a front view". janus_w is their log weight.
        self.jmeans = janus
        self.janus_w = janus_w
        # janus_back: the guesses exist only for back views (|psi| > 90),
        # as for the mirrored second front built in run.setup.
        self.janus_back = janus_back
        self.jmask = np.where(np.abs(wrap(self.psi)) > 90, 0.0, -np.inf) \
            if janus_back else 0.0

    def log_prior(self, az):
        """log pi(psi | prompt(az)), normalised over psi."""
        match = self.sec_psi == sector(az)
        lp = self.log_bias + np.where(match, np.log(self.rho),
                                      np.log((1 - self.rho) / 2))
        return lp - np.logaddexp.reduce(lp)

    def _comps(self, az, el=None):
        """Candidate views and their log prior. The teacher sees only the
        noised render and the text prompt; the prompt carries the coarse
        view label sector(az) (DreamFusion's view-dependent prompting) and
        nothing else about the camera, so the candidates are the true
        views at every elevation (and, if any, the painted-face views),
        with no prior over elevation."""
        match = self.sec_psi == sector(az)
        pr = np.where(match, np.log(self.rho), np.log((1 - self.rho) / 2))
        els = sorted(self.means)
        ms = [self.means[e] for e in els]
        lps = [self.log_bias + pr for _ in els]
        if self.jmeans is not None:
            rad = np.radians(self.psi)
            ms += [self.jmeans[e] for e in els]
            lps += [self.kappa * np.abs(np.cos(rad)) + self.janus_w + pr
                    + self.jmask for _ in els]
        lp = np.concatenate(lps)
        return np.concatenate(ms), lp - np.logaddexp.reduce(lp)

    def view_posterior(self, z, t, az, el):
        """p(psi | z_t, prompt): which view the teacher thinks it is looking at."""
        al, si = self.alpha_sigma(t)
        m, lp = self._comps(az, el)
        var = si ** 2 + al ** 2 * self.s ** 2
        d2 = np.sum((z[None] - al * m) ** 2, axis=(1, 2))
        lw = lp - self.gamma * d2 / (2 * var)
        return np.exp(lw - np.logaddexp.reduce(lw))

    def denoise(self, z, t, az, el):
        """Tweedie / posterior-mean estimate x0_hat(z_t) and the view posterior."""
        al, si = self.alpha_sigma(t)
        w = self.view_posterior(z, t, az, el)
        m = self._comps(az, el)[0]
        k = al * self.s ** 2 / (al ** 2 * self.s ** 2 + si ** 2)
        comp = m + k * (z[None] - al * m)                # per-view posterior mean
        return np.tensordot(w, comp, axes=1), w

    def wrong_view_mass(self, w, az, tol=45.0):
        """Posterior mass on views more than tol deg from the camera: P_J.
        A painted-face guess is also wrong when its painted end faces the
        camera (|psi| > 90): it puts a face where the object has none."""
        far = np.abs(wrap(self.psi - az)) > tol
        n = len(self.psi)
        if len(w) == n:                     # prompt-only prior over psi
            return float(w[far].sum())
        ne = len(self.means)
        wt = w[:n * ne].reshape(ne, n).sum(0)          # true views, any el
        out = wt[far].sum()
        if len(w) > n * ne:                            # painted-face views
            wj = w[n * ne:].reshape(ne, n).sum(0)
            out += wj[far | (np.abs(wrap(self.psi)) > 90)].sum()
        return float(out)

    def sds(self, x, az, el, rng, t=None):
        """One score-distillation step on render x (DreamFusion Eq. 3).

        grad_x = w(t) (eps_hat - eps),  w(t) = sigma_t^2,
        eps_hat - eps = alpha_t (x - x0_hat) / sigma_t,
        so grad_x = alpha_t sigma_t (x - x0_hat).
        """
        if t is None:
            t = rng.uniform(T_MIN, T_MAX)
        al, si = self.alpha_sigma(t)
        eps = rng.normal(size=x.shape)
        z = al * x + si * eps
        x0, w = self.denoise(z, t, az, el)
        grad = al * si * (x - x0)
        return grad, dict(t=t, w=w, x0=x0,
                          p_wrong=self.wrong_view_mass(w, az))


if __name__ == "__main__":
    from scene import Camera, true_texture
    cam = Camera()
    th = true_texture()
    T = Teacher(cam, th)
    rng = np.random.default_rng(0)
    # 1) With the true asset rendered, the teacher should recognise each view
    #    at low noise (P_J ~ 0), and fall back to its biased prior at high noise.
    for t in (0.1, 0.5, 0.9):
        pj = []
        for az in (0.0, 90.0, -180.0):
            k = cam.index[(az, 0.0)]
            x = cam.render(th, k)
            al, si = alpha_sigma(t)
            w = T.view_posterior(al * x + si * rng.normal(size=x.shape),
                                 t, az, 0.0)
            pj.append(T.wrong_view_mass(w, az))
        print(f"true asset, t={t}: P_J at az 0/90/180 =", np.round(pj, 3))
    # 2) A blank (gray) render: P_J is the prior's mass off the view.
    for az in (0.0, 90.0, -180.0):
        lp = np.exp(T.log_prior(az))
        print(f"prior mass off view at az {az}:",
              round(T.wrong_view_mass(lp, az), 3))
