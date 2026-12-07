"""Figure 1 (teaser): the rabbit with the mirrored second-front teacher at the
reported strength. Rows: the true object, the worst vanilla run (lowest view
PSNR) and the best anchored run (highest view PSNR), at six azimuths."""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs
from scene import IMG

fs.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs")
OBJ, W = "bunny", -11.0
AZS = (0.0, 60.0, 120.0, -180.0, -120.0, -60.0)
LAB = ("0° (front)", "60°", "120°", "180° (back)", "−120°", "−60°")


def runs():
    rows = []
    for f in ("mirror", "mirror2", "mirror3"):
        p = os.path.join(RES, f + ".jsonl")
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p) if l.strip()]
    return [r for r in rows if r["teacher"].get("asset") == OBJ
            and r["teacher"].get("janus_w") == W]


def main():
    import assets
    from run import setup
    cam, _ = setup()
    lib = assets.library(cam.poses, OBJ)
    rs = runs()
    van = min((r for r in rs if r["policy"] == "random"), key=lambda r: r["view_psnr"])
    anc = max((r for r in rs if r["policy"] == "anchor"), key=lambda r: r["view_psnr"])
    im = lambda v: np.clip(np.asarray(v, float).reshape(IMG, IMG, 3), 0, 1)
    rows = [("True object", [im(lib[(a, 0.0)]) for a in AZS]),
            (f"Vanilla\n(seed {van['seed']}, {van['view_psnr']:.1f} dB)",
             [im(v) for v in van["views"]]),
            (f"Anchored planner\n(seed {anc['seed']}, {anc['view_psnr']:.1f} dB)",
             [im(v) for v in anc["views"]])]
    fig, axes = plt.subplots(3, 6, figsize=(fs.TEXTW, 3 * fs.TEXTW / 6.9 + 0.2))
    for i, (name, ims) in enumerate(rows):
        for j, x in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(x, interpolation="bicubic")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color("#BBBBBB")
            if i == 0:
                ax.set_title(LAB[j], fontsize=8, pad=3)
        axes[i, 0].set_ylabel(name, fontsize=8, labelpad=6)
    fig.subplots_adjust(wspace=0.04, hspace=0.05, left=0.1, right=0.995, top=0.93, bottom=0.01)
    fig.savefig(os.path.join(FIG, "teaser.pdf"))
    fig.savefig(os.path.join(FIG, "teaser.png"), dpi=200)
    print("vanilla", van["seed"], van["outcome"], round(van["view_psnr"], 2),
          "anchored", anc["seed"], anc["outcome"], round(anc["view_psnr"], 2))


if __name__ == "__main__":
    main()
