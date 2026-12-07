"""Second test asset: the Stanford Bunny, a real scanned mesh.

Source: Stanford 3D Scanning Repository (bunny, zipper reconstruction,
decimated `bun_zipper_res2.ply`, 8171 vertices, 16301 faces), parsed once
into data/bunny_res2.npz. The mesh is rotated so that z is up and the face
looks along +x (camera azimuth 0, as for the head), centred and scaled to
fit the same image window, and painted with a rabbit texture: brown fur, a
white tail, dark eyes and a pink nose on the face, pink inner ears.

`views(az, el)` renders it with the same orthographic camera and headlight
shading as scene.py, by ray casting against the triangles (Moller-Trumbore)
with 2x2 supersampling. The teacher's view library and the evaluation
metric are built from these renders; the student never sees the mesh.
"""

import os

import numpy as np

from scene import IMG, EXTENT, BG, AMBIENT, cam_frame

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

FUR = np.array([0.62, 0.48, 0.36])
BELLY = np.array([0.86, 0.80, 0.72])
WHITE = np.array([0.96, 0.96, 0.94])
EYE = np.array([0.08, 0.06, 0.06])
NOSE = np.array([0.90, 0.45, 0.55])
EAR_IN = np.array([0.93, 0.66, 0.68])


def load_mesh(name="bunny"):
    if name == "dragon":
        d = np.load(os.path.join(DATA, "dragon_res4.npz"))
        V = d["V"]
        # dragon: y up, head toward DRAGON_SIGN * x  ->  z up, head toward +x
        V = np.stack([DRAGON_SIGN * V[:, 0], -DRAGON_SIGN * V[:, 2], V[:, 1]], 1)
        F = d["F"]
    else:
        d = np.load(os.path.join(DATA, "bunny_res2.npz"))
        V, F = d["V"], d["F"]
        # bunny: y up, nose toward -x  ->  ours: z up, face toward +x
        V = np.stack([-V[:, 0], V[:, 2], V[:, 1]], 1)
    V = V - 0.5 * (V.min(0) + V.max(0))
    V = V / np.abs(V).max() * 0.98
    return V, F


def paint(V, F):
    """Per-face colour from the face centroid's position."""
    C = V[F].mean(1)
    x, y, z = C.T
    col = np.tile(FUR, (len(F), 1))
    # landmarks found from the mesh: the head is the upper-front lobe
    head = (z > 0.05) & (x > 0.15)
    hc = C[head].mean(0)
    front = C[head][np.argmax(C[head][:, 0])]          # tip of the nose
    col[(z < -0.55) & (x > -0.2)] = BELLY               # chest and paws
    # tail: the rearmost bump
    tail = C[np.argmin(x)]
    col[np.linalg.norm(C - tail, axis=1) < 0.22] = WHITE
    # nose and eyes on the face
    col[np.linalg.norm(C - front, axis=1) < 0.07] = NOSE
    for s in (-1, 1):
        eye = front + np.array([-0.17, s * 0.16, 0.12])
        col[np.linalg.norm(C - eye, axis=1) < 0.075] = EYE
    # ears: everything high above the head, inner side pink
    ears = z > hc[2] + 0.35
    col[ears] = FUR * 0.92
    col[ears & (x > hc[0] - 0.05)] = EAR_IN
    return col


DRAGON_SIGN = -1.0
SCALE = np.array([0.20, 0.42, 0.28])
GREEN = np.array([0.30, 0.55, 0.32])
HORN = np.array([0.92, 0.82, 0.55])


def paint_dragon(V, F):
    """Green scales, a pale belly, a gold head with dark eyes."""
    C = V[F].mean(1)
    x, y, z = C.T
    col = np.tile(GREEN, (len(F), 1))
    col[z < np.quantile(z, 0.25)] = SCALE * 1.6                # belly/feet
    head = x > np.quantile(x, 0.90)
    col[head] = HORN
    hc = C[head]
    tip = hc[np.argmax(hc[:, 0])]
    col[np.linalg.norm(C - tip, axis=1) < 0.08] = np.array([0.80, 0.30, 0.25])
    top = hc[np.argmax(hc[:, 2])]
    for s_ in (-1, 1):
        eye = np.array([tip[0] - 0.22, hc[:, 1].mean() + s_ * 0.09, top[2] - 0.08])
        col[np.linalg.norm(C - eye, axis=1) < 0.06] = np.array([0.06, 0.05, 0.05])
    return col


def paint_back_face(V, F, col, name):
    """The teacher's Janus guess for a mesh: the same body with a face
    painted on its back end (the rearmost point), as a 2D diffusion model
    paints a face onto whatever shape it is shown."""
    C = V[F].mean(1)
    col = col.copy()
    up = C[:, 2] > (np.median(C[:, 2]) if name == "dragon" else -np.inf)
    a = C[up][np.argmin(C[up][:, 0])]              # rearmost point (dragon: upper body)
    if name == "dragon":
        skin, eye, nose, R = HORN, np.array([0.06, 0.05, 0.05]), np.array([0.80, 0.30, 0.25]), 0.30
    else:
        skin, eye, nose, R = FUR * 1.08, EYE, NOSE, 0.26
    d = np.linalg.norm(C - a, axis=1)
    col[d < R] = skin
    big = 1.5 if name == "dragon" else 1.0          # the dragon's back is narrow
    col[np.linalg.norm(C - (a + [0.0, 0.0, -0.06]), axis=1) < 0.08 * big] = nose
    for s_ in (-1, 1):
        col[np.linalg.norm(C - (a + [0.04, s_ * 0.13, 0.10]), axis=1) < 0.08 * big] = eye
    return col


class Bunny:
    def __init__(self, name="bunny"):
        janus = name.endswith("_janus")
        name = name.replace("_janus", "")
        self.V, self.F = load_mesh(name)
        self.col = paint_dragon(self.V, self.F) if name == "dragon" else paint(self.V, self.F)
        if janus:
            self.col = paint_back_face(self.V, self.F, self.col, name)
        A, B, C = (self.V[self.F[:, i]] for i in range(3))
        self.A, self.E1, self.E2 = A, B - A, C - A
        n = np.cross(self.E1, self.E2)
        self.N = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def views(self, az, el, ss=2):
        d, r, up = cam_frame(az, el)
        n = IMG * ss
        s = np.linspace(-EXTENT, EXTENT, n)
        u, v = np.meshgrid(s, -s)
        O = u.ravel()[:, None] * r + v.ravel()[:, None] * up + 3.0 * d
        D = -d
        out = np.full((n * n, 3), BG)
        best = np.full(n * n, np.inf)
        hit_f = np.full(n * n, -1)
        pvec = np.cross(D, self.E2)                      # (F, 3)
        det = (self.E1 * pvec).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        # triangle extent along the image's vertical axis: a band of pixel
        # rows only needs the triangles that overlap it
        tv_ = np.stack([self.A, self.A + self.E1, self.A + self.E2]) @ up
        vlo, vhi = tv_.min(0), tv_.max(0)
        rows, pad = 2, 1e-9
        for r0 in range(0, n, rows):
            lo, hi = r0 * n, (r0 + rows) * n
            vb = -s[r0:r0 + rows]
            sel = np.where(ok & (vhi >= vb.min() - pad) & (vlo <= vb.max() + pad))[0]
            if len(sel) == 0:
                continue
            o = O[lo:hi]
            A, E1, E2, pv, iv = (self.A[sel], self.E1[sel], self.E2[sel],
                                 pvec[sel], inv[sel])
            tv = o[:, None] - A[None]                    # (R, f, 3)
            uu = (tv * pv[None]).sum(2) * iv[None]
            q = np.cross(tv, E1[None])
            vv = (q * D).sum(2) * iv[None]
            tt = (q * E2[None]).sum(2) * iv[None]
            m = (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > 0)
            tt = np.where(m, tt, np.inf)
            j = tt.argmin(1)
            tb = tt[np.arange(len(o)), j]
            hit = np.isfinite(tb)
            best[lo:hi][hit] = tb[hit]
            hit_f[lo:hi][hit] = sel[j[hit]]
        h = hit_f >= 0
        shade = AMBIENT + (1 - AMBIENT) * np.abs(self.N[hit_f[h]] @ d)
        out[h] = self.col[hit_f[h]] * shade[:, None]
        out = out.reshape(IMG, ss, IMG, ss, 3).mean((1, 3))
        return out.reshape(IMG * IMG, 3)


def library(poses, name="bunny"):
    """True views at every pose, cached on disk."""
    tag = "" if IMG == 40 else f"_{IMG}"
    path = os.path.join(DATA, f"{name}{tag}_views.npz")
    if os.path.exists(path):
        d = np.load(path)
        return {tuple(p): v for p, v in zip(d["poses"], d["views"])}
    b = Bunny(name)
    views = np.stack([b.views(a, e) for a, e in poses])
    np.savez(path, poses=np.array(poses), views=views)
    return {tuple(p): v for p, v in zip(poses, views)}


if __name__ == "__main__":
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys
    b = Bunny(sys.argv[1] if len(sys.argv) > 1 else "bunny")
    t0 = time.time()
    ims = [b.views(a, 0.0) for a in (0, 45, 90, 135, 180, -90)]
    print("6 views: %.1fs" % (time.time() - t0))
    fig, ax = plt.subplots(1, 6, figsize=(12, 2.2))
    for a_, im, t in zip(ax, ims, (0, 45, 90, 135, 180, -90)):
        a_.imshow(np.clip(im.reshape(IMG, IMG, 3), 0, 1)); a_.set_title(t)
        a_.axis("off")
    plt.savefig("/tmp/claude-1000/s/402149413913/scratchpad/%s.png" % (sys.argv[1] if len(sys.argv) > 1 else "bunny"), dpi=110)
