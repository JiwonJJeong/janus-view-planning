"""Evaluation: how many faces does the generated head have, and how close is it?

Janus is measured in texture space, so it does not depend on where the
evaluation cameras are. A "face" is a longitude where the student texture
matches the true face patch (normalised cross-correlation of a
lat/lon window). The true head has exactly one face, at lon 0; a Janus head
has two or more.
"""

import numpy as np

from scene import LAT_C, LON_C, N_LAT, N_LON, true_texture

# Face window: lat in [-30, 24] deg, lon within +-26 deg of the centre.
_LAT_ROWS = np.nonzero((LAT_C >= -30) & (LAT_C <= 24))[0]
_HALF = int(round(26 / (360 / N_LON)))          # texels either side
NCC_FACE = 0.8                                  # face detection threshold


def _patch(tex, j):
    t = tex.reshape(N_LAT, N_LON, 3)
    cols = (np.arange(j - _HALF, j + _HALF + 1)) % N_LON
    p = t[_LAT_ROWS][:, cols].ravel()
    return p - p.mean()


_TRUE = true_texture()
_FACE = _patch(_TRUE, N_LON // 2 + 0)            # column nearest lon 0
_FACE /= np.linalg.norm(_FACE)
# Column N_LON//2 has centre lon +2.8125; use the mean of the two central
# columns' patches so the template is centred on lon 0.
_F2 = _patch(_TRUE, N_LON // 2 - 1)
_FACE = (_FACE + _F2 / np.linalg.norm(_F2))
_FACE /= np.linalg.norm(_FACE)


def face_score(tex):
    """NCC between the true face and the student patch centred at each lon."""
    out = np.empty(N_LON)
    for j in range(N_LON):
        p = _patch(tex, j)
        n = np.linalg.norm(p)
        out[j] = 0.0 if n < 1e-9 else p @ _FACE / n
    return out


def count_faces(tex, thr=NCC_FACE):
    """Number of separate longitude arcs whose face score exceeds thr."""
    above = face_score(tex) > thr
    if above.all():
        return 1
    # count rising edges on the circle
    return int(np.sum(above & ~np.roll(above, 1)))


def face_longitudes(tex, thr=NCC_FACE):
    s = face_score(tex)
    above = s > thr
    lons = []
    if not above.any():
        return lons
    # peak of each arc
    start = np.nonzero(above & ~np.roll(above, 1))[0]
    for j0 in start:
        j, best = j0, j0
        while above[j % N_LON] and j < j0 + N_LON:
            if s[j % N_LON] > s[best % N_LON]:
                best = j
            j += 1
        lons.append(float(LON_C[best % N_LON]))
    return lons


def texture_psnr(tex, mask=None):
    err = (tex - _TRUE) ** 2
    if mask is not None:
        err = err[mask]
    return float(10 * np.log10(1.0 / err.mean()))


_LON = np.tile(LON_C, N_LAT)
BACK = np.abs(_LON) >= 90          # back hemisphere texels
FRONT = ~BACK


def evaluate(tex):
    nf = count_faces(tex)
    return dict(faces=nf, janus=bool(nf >= 2),
                face_lons=face_longitudes(tex),
                psnr=texture_psnr(tex),
                psnr_front=texture_psnr(tex, FRONT),
                psnr_back=texture_psnr(tex, BACK))


if __name__ == "__main__":
    t = true_texture()
    print("true head:", evaluate(t))
    # A synthetic Janus head: copy the front half onto the back.
    tt = t.reshape(N_LAT, N_LON, 3).copy()
    tt[:, (np.arange(N_LON) + N_LON // 2) % N_LON][:, :]  # no-op view
    j = np.tile(np.roll(tt, N_LON // 2, axis=1), 1)
    jan = tt.copy()
    back = np.abs(LON_C) >= 90
    jan[:, back] = j[:, back]
    print("synthetic Janus head:", evaluate(jan.reshape(-1, 3)))
    print("gray head:", evaluate(np.full_like(t, 0.5)))


# --------------------------------------------------------------------------
# View-space evaluation (works for any student that can be rendered).
#
# Render the student at the 36 equator azimuths phi and match each view to
# the nearest true view, psi_hat(phi) (L2 over the image). A correct head
# has psi_hat(phi) = phi. A face *appears* at phi when psi_hat(phi) is within
# FACE_TOL of the true front; faces are the separate groups of such phi
# (groups more than one azimuth step apart). The outcome is
#   success   : one face, at phi = 0, and the back view matched to the back;
#   janus     : two or more faces;
#   misplaced : one face, not at phi = 0 (the head is turned);
#   faceless  : no face anywhere;
#   distorted : one face at the front but the back is not recognised.
# view_err is the mean |psi_hat(phi) - phi| in degrees.

from scene import AZIMUTHS, Camera, wrap   # noqa: E402

FACE_TOL = 10.0
BACK_TOL = 45.0
_EQ = None


def _equator():
    global _EQ
    if _EQ is None:
        cam = Camera()
        ks = [cam.index[(a, 0.0)] for a in AZIMUTHS]
        lib = np.stack([cam.render(_TRUE, k) for k in ks])
        _EQ = (cam, ks, lib)
    return _EQ


def _groups(mask):
    """Number of separate groups of True on the azimuth circle."""
    if mask.all():
        return 1
    return int(np.sum(mask & ~np.roll(mask, 1)))


def view_outcome(views, lib=None, jlib=None):
    """views: (36, P, 3) student renders at AZIMUTHS, elevation 0.
    lib: the true asset's views at the same azimuths (default: the head).
    jlib: the same body with a face painted on its back end; if the
    student's back views (|phi| >= 135) are closer to it than to the true
    back, the back carries a face."""
    if lib is None:
        _, _, lib = _equator()
    d2 = ((views[:, None] - lib[None]) ** 2).sum((2, 3))      # (phi, psi)
    psi_hat = AZIMUTHS[d2.argmin(1)]
    face = np.abs(wrap(psi_hat)) <= FACE_TOL
    faces = _groups(face)
    near0 = np.abs(AZIMUTHS) <= FACE_TOL
    ib = int(np.nonzero(np.abs(AZIMUTHS) == 180)[0][0])
    back_ok = abs(wrap(psi_hat[ib] - 180)) <= BACK_TOL
    back_face = False
    if jlib is not None:
        ib0 = int(np.nonzero(np.abs(AZIMUTHS) == 180)[0][0])
        back_face = back_face_score(views[ib0], lib[ib0], jlib[ib0]) > 0.3
        if back_face and faces >= 1 and (face & near0).any():
            faces = max(faces, 2)
    if faces == 0:
        out = "faceless"
    elif faces >= 2:
        out = "janus"
    elif not (face & near0).any():
        out = "misplaced"
    elif back_ok:
        out = "success"
    else:
        out = "distorted"
    mse = ((views - lib) ** 2).mean((1, 2))
    psnr = 10 * np.log10(1 / np.maximum(mse, 1e-10))
    return dict(outcome=out, faces=faces, psi_hat=psi_hat.tolist(), back_face=back_face,
                view_err=float(np.abs(wrap(psi_hat - AZIMUTHS)).mean()),
                view_psnr=float(psnr.mean()),
                back_psnr=float(psnr[np.abs(AZIMUTHS) >= 135].mean()))


def evaluate_texture(tex):
    cam, ks, _ = _equator()
    return view_outcome(np.stack([cam.render(tex, k) for k in ks]))


def back_face_score(v, tb, jb, thr=0.15, img=None):
    """Is there a face on the student's back view v? A face means eyes
    darker than the fur around them and a nose pinker than it. Measured on
    the painted face's eye and nose pixels against a ring of body pixels
    around them, as a fraction of the painted face's own contrast:
    0 = no face (a blur or a white tail scores <= 0), 1 = the painted face."""
    from scene import IMG
    n = img or IMG
    v, tb, jb = (np.asarray(a, float).reshape(n, n, 3) for a in (v, tb, jb))
    diff = np.abs(jb - tb).sum(-1)
    lum = lambda a: a.mean(-1)
    pink = lambda a: a[..., 0] - a[..., 1]
    face = diff > thr
    eye = face & (lum(jb) < 0.25)
    nose = face & (pink(jb) > 0.25)
    yy, xx = np.nonzero(face)
    if len(yy) == 0:
        return 0.0
    Y, X = np.mgrid[:n, :n]
    near = ((Y >= yy.min() - 3) & (Y <= yy.max() + 3) &
            (X >= xx.min() - 3) & (X <= xx.max() + 3))
    ring = near & ~face & (np.abs(jb - jb[face].mean(0)).sum(-1) < 9) & (lum(jb) < 0.95)
    ring &= ~(np.abs(jb - 1.0).sum(-1) < 0.15)          # not background
    if not ring.any():
        return 0.0
    s = []
    if eye.any():
        ref = lum(jb[ring]).mean() - lum(jb[eye]).mean()
        s.append((lum(v[ring]).mean() - lum(v[eye]).mean()) / ref)
    if nose.any():
        ref = pink(jb[nose]).mean() - pink(jb[ring]).mean()
        s.append((pink(v[nose]).mean() - pink(v[ring]).mean()) / ref)
    return float(np.mean(s)) if s else 0.0


def rescore(r, tb, jb, cut=0.5):
    """Outcome from the stored psi_hat (the original rule) plus the
    face-pixel back-face test on the stored back view."""
    psi_hat = np.asarray(r["psi_hat"])
    face = np.abs(wrap(psi_hat)) <= FACE_TOL
    faces = _groups(face)
    near0 = np.abs(AZIMUTHS) <= FACE_TOL
    ib = int(np.nonzero(np.abs(AZIMUTHS) == 180)[0][0])
    back_ok = abs(wrap(psi_hat[ib] - 180)) <= BACK_TOL
    s = back_face_score(r["views"][3], tb, jb)
    if s > cut and (face & near0).any():
        faces = max(faces, 2)
    if faces == 0:
        out = "faceless"
    elif faces >= 2:
        out = "janus"
    elif not (face & near0).any():
        out = "misplaced"
    elif back_ok:
        out = "success"
    else:
        out = "distorted"
    return out, s
