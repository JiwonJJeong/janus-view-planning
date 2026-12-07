"""Scene: the 3D asset being generated, and the camera that looks at it.

The asset is a unit sphere ("head") with an RGB albedo texture on a
latitude-longitude grid. The geometry is fixed, so the only unknown is the
texture theta (n_tex x 3). That keeps rendering *linear*,

    x(c) = A(c) theta + b(c),

which is what lets the rest of the project use the linear-Gaussian
information tools from class. A(c) is the camera's measurement matrix:
its non-zero columns are the texels inside the field of view (FOV) that are
also in line of sight (LOS). On a convex sphere LOS is exactly the visible
hemisphere n . d > 0, so FOV and LOS are computed in closed form.

Camera state c = (azimuth phi, elevation e), orthographic, always looking at
the origin, like the DreamFusion camera sampler (which also fixes the look-at
point and samples azimuth/elevation/radius).
"""

import os

import numpy as np

N_LAT, N_LON = 32, 64          # texture grid (texels)
N_TEX = N_LAT * N_LON
IMG = int(os.environ.get("DF_IMG", 40))   # image is IMG x IMG pixels
EXTENT = 1.15                  # image half-width in object units
BG = 1.0                       # white background
AMBIENT = 0.35                 # shading = AMBIENT + (1-AMBIENT) * (n . d)

LAT_C = -90 + (np.arange(N_LAT) + 0.5) * 180 / N_LAT   # texel centres, deg
LON_C = -180 + (np.arange(N_LON) + 0.5) * 360 / N_LON

# Candidate camera poses (the robot's action set). Azimuth every 10 deg,
# two elevations. phi = 0 is the true front of the asset.
AZIMUTHS = np.arange(-180, 180, 10).astype(float)       # 36
ELEVATIONS = np.array([0.0, 30.0])
POSES = [(a, e) for e in ELEVATIONS for a in AZIMUTHS]    # 72


def wrap(a):
    """Wrap degrees to [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def cam_dir(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def cam_frame(az, el):
    d = cam_dir(az, el)
    right = np.cross([0.0, 0.0, 1.0], d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return d, right, up


def _bilinear(lat, lon):
    """Texel indices and weights (4 each) for bilinear lookup at lat/lon (deg)."""
    fi = (lat + 90) / (180 / N_LAT) - 0.5
    fj = (lon + 180) / (360 / N_LON) - 0.5
    i0 = np.floor(fi).astype(int)
    j0 = np.floor(fj).astype(int)
    di, dj = fi - i0, fj - j0
    idx, w = [], []
    for a, wa in ((0, 1 - di), (1, di)):
        ii = np.clip(i0 + a, 0, N_LAT - 1)                # clamp at the poles
        for b, wb in ((0, 1 - dj), (1, dj)):
            jj = (j0 + b) % N_LON                         # wrap in longitude
            idx.append(ii * N_LON + jj)
            w.append(wa * wb)
    return np.stack(idx, 1), np.stack(w, 1)


class View:
    """Measurement operator A(c) of one camera pose, stored as index arrays.

    Each hit pixel p looks up 4 texels idx[p] with weights wt[p] (bilinear
    weight times shading), so (A theta)_p = sum_j wt[p, j] theta[idx[p, j]].
    """

    def __init__(self, idx, wt, hit):
        self.idx, self.wt, self.hit = idx, wt, hit
        self.pix = np.nonzero(hit)[0]

    def __matmul__(self, theta):
        out = np.zeros((IMG * IMG,) + theta.shape[1:])
        w = self.wt.reshape(self.wt.shape + (1,) * (theta.ndim - 1))
        out[self.pix] = (theta[self.idx] * w).sum(1)
        return out

    def T(self, g):
        """A^T g: scatter image-space values back onto texels."""
        g = g[self.pix]
        flat = self.idx.ravel()
        if g.ndim == 1:
            return np.bincount(flat, (self.wt * g[:, None]).ravel(), N_TEX)
        return np.stack([np.bincount(flat, (self.wt * g[:, c:c + 1]).ravel(),
                                     N_TEX) for c in range(g.shape[1])], 1)

    def rowsum(self):
        out = np.zeros(IMG * IMG)
        out[self.pix] = self.wt.sum(1)
        return out


def measurement_matrix(az, el):
    """A(c) and background b(c) (IMG*IMG,) for camera pose (az, el).

    A pixel ray (u, v) hits the sphere iff u^2 + v^2 < 1 (FOV), at the
    nearest intersection p = u r + v up + sqrt(1-u^2-v^2) d (LOS), with
    surface normal n = p and headlight shading AMBIENT + (1-AMBIENT) n.d.
    """
    d, r, up = cam_frame(az, el)
    s = np.linspace(-EXTENT, EXTENT, IMG)
    u, v = np.meshgrid(s, -s)                 # row 0 is the top of the image
    u, v = u.ravel(), v.ravel()
    hit = u ** 2 + v ** 2 < 1.0
    w = np.sqrt(np.clip(1 - u ** 2 - v ** 2, 0, None))
    p = u[:, None] * r + v[:, None] * up + w[:, None] * d
    lat = np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    idx, wt = _bilinear(lat, lon)
    shade = AMBIENT + (1 - AMBIENT) * w
    wt = wt * shade[:, None]
    b = np.where(hit, 0.0, BG)
    return View(idx[hit], wt[hit], hit), b, hit


class Camera:
    """Precomputed measurement operators for every candidate pose."""

    def __init__(self, poses=POSES):
        self.poses = list(poses)
        self.A, self.b, self.hit = [], [], []
        for az, el in self.poses:
            A, b, h = measurement_matrix(az, el)
            self.A.append(A)
            self.b.append(b)
            self.hit.append(h)
        # Per-texel sensor information content of one view, sum_p A_pi^2.
        # This is diag(A^T A): the Fisher information one view carries about
        # each texel for unit measurement noise (Section 2.3).
        self.h = np.stack([np.bincount(A.idx.ravel(), (A.wt ** 2).ravel(),
                                       N_TEX) for A in self.A])
        self.index = {p: k for k, p in enumerate(self.poses)}

    def render(self, theta, k):
        """Image (IMG*IMG, 3) of texture theta (N_TEX, 3) from pose k."""
        return self.A[k] @ theta + self.b[k][:, None]

    def backproject(self, g, k):
        """A(c)^T g: chain rule from image-space gradient to texels."""
        return self.A[k].T(g)


# --------------------------------------------------------------------------
# Ground-truth asset: a head with a face at azimuth 0, ears at +-90 deg, hair
# and a blue bow at the back. The face is the "canonical view" that a
# front-biased 2D prior over-represents.

SKIN = np.array([0.93, 0.76, 0.62])
HAIR = np.array([0.30, 0.18, 0.10])


def _ang(lat, lon, lat0, lon0):
    """Great-circle angle (deg) between (lat, lon) and (lat0, lon0)."""
    a, b = np.radians(lat), np.radians(lat0)
    dl = np.radians(lon - lon0)
    c = np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(dl)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def true_texture():
    lat, lon = np.meshgrid(LAT_C, LON_C, indexing="ij")
    lat, lon = lat.ravel(), lon.ravel()
    t = np.tile(SKIN, (N_TEX, 1))
    hair = (lat > 48) | ((np.abs(lon) > 108) & (lat > -50))
    t[hair] = HAIR
    t[lat < -62] = SKIN * 0.8                                    # neck shadow
    for s in (-1, 1):
        ear = _ang(lat, lon, 5, s * 90) < 11
        t[ear] = [0.86, 0.58, 0.48]
        t[_ang(lat, lon, 5, s * 90) < 5] = [0.65, 0.38, 0.32]
        eye = _ang(lat, lon, 14, s * 21) < 9
        t[eye] = [0.97, 0.97, 0.97]
        t[_ang(lat, lon, 14, s * 21) < 4.5] = [0.10, 0.12, 0.25]
    t[_ang(lat, lon, -2, 0) < 6.5] = [0.82, 0.52, 0.42]          # nose
    mouth = (np.abs(lat + 24) < 3.5) & (np.abs(lon) < 17)
    t[mouth] = [0.78, 0.15, 0.20]
    t[_ang(lat, lon, 22, 180) < 13] = [0.20, 0.35, 0.85]         # bow
    t[_ang(lat, lon, 22, 180) < 4] = [0.10, 0.20, 0.60]
    return t


if __name__ == "__main__":
    cam = Camera()
    th = true_texture()
    k0 = cam.index[(0.0, 0.0)]
    x = cam.render(th, k0)
    # FOV/LOS check: the visible texels from the front are the hemisphere
    # lon in (-90, 90) up to the bilinear footprint.
    vis = np.bincount(cam.A[k0].idx.ravel(), minlength=N_TEX) > 0
    lon = np.tile(LON_C, N_LAT)
    print("front view sees texels with |lon| <=", np.abs(lon[vis]).max())
    print("pixels hit:", cam.hit[k0].sum(), "of", IMG * IMG)
    # adjoint check <A t, g> == <t, A^T g>
    rng = np.random.default_rng(0)
    t, g = rng.normal(size=(N_TEX, 3)), rng.normal(size=(IMG * IMG, 3))
    lhs = np.sum((cam.A[k0] @ t) * g)
    rhs = np.sum(t * cam.backproject(g, k0))
    print("adjoint check:", abs(lhs - rhs) / abs(lhs))
