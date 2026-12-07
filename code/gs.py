"""Student: a basic 3D Gaussian Splatting (3DGS) model.

N isotropic Gaussians with learnable position mu_i, log-scale, opacity
logit and RGB logit. Rendering from camera c (orthographic, same image grid
as scene.py) is the 3DGS compositing rule:

    alpha_ip = o_i exp(-|q_p - P_c mu_i|^2 / (2 s_i^2))     (2D footprint)
    T_ip     = prod_{j closer than i} (1 - alpha_jp)           (transmittance)
    x_p      = sum_i T_ip alpha_ip shade_i c_i + T_p,end * bg

so field of view is the image window and line of sight is T_ip: a Gaussian
behind an opaque one has T_ip ~ 0 and contributes nothing. Each Gaussian
is shaded with the same headlight Lambert term as the true asset, using its
radial direction as the normal (exact for a star-shaped head).

Unlike the texture student, rendering is non-linear and the geometry is
learned, so the Janus effect can show up in shape as well as in colour.
This is the setting of DreamGaussian / GaussianDreamer, which replace
DreamFusion's NeRF with 3DGS but keep score distillation.
"""

import numpy as np
import torch

from scene import IMG, EXTENT, BG, AMBIENT, cam_frame

torch.set_num_threads(1)
DT = torch.float32
CUT = 3.5               # footprint cut-off, in standard deviations

_S = torch.linspace(-EXTENT, EXTENT, IMG, dtype=DT)
_V, _U = torch.meshgrid(-_S, _S, indexing="ij")
PIX = torch.stack([_U.reshape(-1), _V.reshape(-1)], 1)          # (P, 2)


class Gaussians(torch.nn.Module):
    def __init__(self, n=2000, seed=0, radius=0.9, scale=0.06, init="surface"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # Random points in a ball: the "density blob" initialisation used by
        # DreamFusion and the random-ball start of 3DGS text-to-3D.
        d = torch.randn(n, 3, generator=g, dtype=DT)
        d = d / d.norm(dim=1, keepdim=True)
        if init == "surface":
            # points near a sphere: a shape-prior start, as GaussianDreamer
            # starts from a coarse 3D shape rather than an empty blob
            r = radius + 0.03 * torch.randn(n, 1, generator=g, dtype=DT)
        else:
            r = radius * torch.rand(n, 1, generator=g, dtype=DT) ** (1 / 3)
        self.mu = torch.nn.Parameter(d * r)
        self.log_s = torch.nn.Parameter(torch.full((n,), np.log(scale),
                                                   dtype=DT))
        self.op = torch.nn.Parameter(torch.full((n,), 0.0, dtype=DT))
        self.col = torch.nn.Parameter(torch.zeros(n, 3, dtype=DT))

    @property
    def n(self):
        return self.mu.shape[0]

    def render(self, az, el, weights=False):
        """Sparse 3DGS rasterisation.

        Only (pixel, Gaussian) pairs within CUT standard deviations are kept,
        as tile-based 3DGS rasterisers do. Pairs are ordered by pixel, then
        by depth (nearest first), so the exclusive transmittance
        T_ip = exp(sum_{j before i} log(1 - alpha_jp)) is a segmented
        cumulative sum.
        """
        d, r, up = (torch.tensor(v, dtype=DT) for v in cam_frame(az, el))
        mu = self.mu
        depth = mu @ d
        order = torch.argsort(depth, descending=True)            # nearest first
        mu_o = mu[order]
        uv = torch.stack([mu_o @ r, mu_o @ up], 1)                # (N, 2)
        s = torch.exp(self.log_s[order])
        o = torch.sigmoid(self.op[order])
        nrm = mu_o / mu_o.norm(dim=1, keepdim=True).clamp_min(1e-6)
        shade = AMBIENT + (1 - AMBIENT) * torch.relu(nrm @ d)
        c = torch.sigmoid(self.col[order]) * shade[:, None]
        with torch.no_grad():
            q_all = torch.cdist(PIX, uv.detach()) ** 2            # (P, N)
            p_idx, j_idx = torch.nonzero(q_all < (CUT * s.detach()[None]) ** 2,
                                         as_tuple=True)          # row-major
        q = ((PIX[p_idx] - uv[j_idx]) ** 2).sum(1)
        a = (o[j_idx] * torch.exp(-q / (2 * s[j_idx] ** 2))).clamp(max=0.99)
        la = torch.log1p(-a)
        cs = torch.cumsum(la, 0)
        P = PIX.shape[0]
        cnt = torch.bincount(p_idx, minlength=P)
        start = torch.cumsum(cnt, 0) - cnt
        before = torch.where(start > 0, cs[(start - 1).clamp_min(0)],
                             torch.zeros((), dtype=DT))
        w = torch.exp(cs - la - before[p_idx]) * a                # T_ip alpha_ip
        x = torch.zeros(P, 3, dtype=DT).index_add(0, p_idx, w[:, None] * c[j_idx])
        T_end = torch.exp(torch.zeros(P, dtype=DT).index_add(0, p_idx, la))
        x = x + T_end[:, None] * BG
        if weights:
            h = torch.zeros(len(order), dtype=DT).index_add(0, j_idx, w ** 2)
            out = torch.empty_like(h)
            out[order] = h
            return x, out
        return x

    def info(self, az, el):
        """Per-Gaussian Fisher information of the colour from one view,
        h_i = sum_p (T_ip alpha_ip)^2: the 3DGS analogue of diag(A^T A)."""
        with torch.no_grad():
            _, h = self.render(az, el, weights=True)
            return h.numpy().astype(float)

def make_optimizer(model, lr_col=0.03, lr_mu=0.004, lr_op=0.05, lr_s=0.01):
    return torch.optim.Adam([
        dict(params=[model.col], lr=lr_col),
        dict(params=[model.mu], lr=lr_mu),
        dict(params=[model.op], lr=lr_op),
        dict(params=[model.log_s], lr=lr_s)], betas=(0.9, 0.99))


if __name__ == "__main__":
    import time
    m = Gaussians()
    t0 = time.time()
    for _ in range(20):
        x = m.render(30.0, 0.0)
        x.sum().backward()
    print("render+backward: %.1f ms" % (1000 * (time.time() - t0) / 20))
    print("image range", float(x.min().detach()), float(x.max().detach()), x.shape)
    # LOS check: a Gaussian placed directly behind an opaque one gets ~0 info.
    with torch.no_grad():
        m.mu[:] = torch.tensor([5.0, 5.0, 5.0])        # park everything off-screen
        m.mu[0] = torch.tensor([0.5, 0.0, 0.0])        # front
        m.mu[1] = torch.tensor([-0.5, 0.0, 0.0])       # directly behind it
        m.op[:2] = 6.0
        m.log_s[:2] = np.log(0.2)
    h = m.info(0.0, 0.0)
    print("info front / occluded / from behind:", h[0], h[1], m.info(180.0, 0.0)[1])
